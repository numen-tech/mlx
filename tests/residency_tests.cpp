// Copyright © 2026 Apple Inc.

#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include <mach/vm_page_size.h>

#include "doctest/doctest.h"

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/memory.h"
#include "mlx/mlx.h"

using namespace mlx::core;

namespace {

constexpr size_t MB = 1 << 20;

metal::ResidencySets& residency() {
  return metal::device(Device::gpu).residency_sets();
}

// Restores the wired limit, the cache limit and the set cap on scope exit so
// a failing assertion can't leak global state into the rest of the suite. A
// cache limit of 0 makes free() release (and unwire) immediately instead of
// recycling, so residency accounting is observable synchronously.
struct LimitGuard {
  size_t wired;
  size_t cache;
  size_t max_per_set;
  LimitGuard(size_t new_wired, size_t new_cache)
      : cache(set_cache_limit(new_cache)),
        max_per_set(residency().max_bytes_per_set()) {
    clear_cache();
    synchronize(); // retire command buffers still holding temporaries
    wired = set_wired_limit(new_wired);
  }
  ~LimitGuard() {
    residency().set_max_bytes_per_set(max_per_set);
    set_cache_limit(cache);
    set_wired_limit(wired);
  }
};

// Sum of a small graph, used to drive a command-buffer commit (and with it the
// residency attach path) while sets exist. Synchronizes so the command
// buffer's temporaries are released before the caller checks accounting.
void check_gpu_work() {
  auto x = sum(ones({256, 256}, float32));
  eval(x);
  CHECK_EQ(x.item<float>(), 65536.0f);
  synchronize();
}

} // namespace

TEST_CASE("test residency set wires nothing when the wired limit is zero") {
  if (!residency().enabled()) {
    INFO("skipped: needs a Metal 3 GPU on macOS >= 15");
    return;
  }
  LimitGuard guard(0, 0);

  // The default wired limit is 0, and at 0 nothing may be wired -- not even
  // the allocator's heap.
  CHECK_EQ(residency().wired_size(), 0);

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 4; ++i) {
    bufs.push_back(allocator::allocator().malloc(4 * MB));
    CHECK_EQ(residency().wired_size(), 0);
  }
  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), 0);
}

TEST_CASE("test residency set never wires more than the wired limit") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  // Sample the baseline with a budget in place, so the allocator's heap is
  // already wired and only our own allocations move the total.
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();
  const size_t limit = baseline + 8 * MB;
  set_wired_limit(limit);

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 8; ++i) { // asks for 32 MB against an 8 MB budget
    bufs.push_back(allocator::allocator().malloc(4 * MB));
    CHECK_LE(residency().wired_size(), limit);
  }
  // Over budget overall, but the budget itself is still used.
  CHECK_GE(residency().wired_size(), baseline + 4 * MB);

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  // Everything of ours is unwired again, exactly.
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test raising the wired limit wires already-allocated buffers") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);

  auto buf = allocator::allocator().malloc(8 * MB);
  CHECK_EQ(residency().wired_size(), 0);

  set_wired_limit(64 * MB);
  CHECK_GE(residency().wired_size(), 8 * MB);

  allocator::allocator().free(buf);
}

TEST_CASE("test lowering the wired limit unwires buffers") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(64 * MB, 0);
  const size_t baseline_with_budget = residency().wired_size();

  auto buf = allocator::allocator().malloc(8 * MB);
  CHECK_GE(residency().wired_size(), baseline_with_budget + 8 * MB);

  set_wired_limit(0);
  CHECK_EQ(residency().wired_size(), 0);

  // ...and comes back when the budget is restored.
  set_wired_limit(64 * MB);
  CHECK_GE(residency().wired_size(), baseline_with_budget + 8 * MB);

  allocator::allocator().free(buf);
}

TEST_CASE("test residency accounting is exact across free/realloc cycles") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(64 * MB, 0);

  // Baseline is whatever is wired with nothing of ours allocated (the heap).
  const size_t baseline = residency().wired_size();

  for (int i = 0; i < 32; ++i) {
    auto buf = allocator::allocator().malloc(8 * MB);
    CHECK_GE(residency().wired_size(), baseline + 8 * MB);
    allocator::allocator().free(buf);
    // Exact: erase subtracts the bytes recorded at insert, so repeated
    // cycles must not drift the running total.
    CHECK_EQ(residency().wired_size(), baseline);
  }
}

TEST_CASE("test wired allocations are spread across size-capped sets") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  const size_t max_per_set = 8 * MB;
  residency().set_max_bytes_per_set(max_per_set);
  set_wired_limit(128 * MB);
  const size_t baseline = residency().wired_size();
  const size_t baseline_sets = residency().num_sets();

  // Each buffer is over half the cap, so no two share a set.
  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 8; ++i) {
    bufs.push_back(allocator::allocator().malloc(5 * MB));
  }
  CHECK_EQ(residency().wired_size(), baseline + 8 * 5 * MB);
  CHECK_GT(residency().num_sets(), baseline_sets);
  // No set may exceed the cap while there is room to make more.
  CHECK_GE(residency().num_sets(), 8);

  // Sets created after the queue exists must still be attached before the
  // commit that could reference them.
  check_gpu_work();

  const size_t sets_before = residency().num_sets();
  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), baseline);

  // Emptied sets are reused rather than leaked, so cycling the same
  // allocations must not keep growing the set count.
  for (int cycle = 0; cycle < 4; ++cycle) {
    std::vector<allocator::Buffer> again;
    for (int i = 0; i < 8; ++i) {
      again.push_back(allocator::allocator().malloc(5 * MB));
    }
    CHECK_EQ(residency().num_sets(), sets_before);
    for (auto buf : again) {
      allocator::allocator().free(buf);
    }
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test the set count stays within the command queue limit") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  // A tiny cap against a large budget asks for far more sets than a command
  // queue accepts; the count must saturate instead.
  residency().set_max_bytes_per_set(2 * MB);
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 64; ++i) {
    bufs.push_back(allocator::allocator().malloc(2 * MB));
  }
  CHECK_LE(residency().num_sets(), 32);
  CHECK_EQ(residency().wired_size(), baseline + 64 * 2 * MB);

  // Attaching a saturated set set to a queue must not fail.
  check_gpu_work();

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test an allocation larger than the set cap is still wired") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  residency().set_max_bytes_per_set(4 * MB);
  set_wired_limit(128 * MB);
  const size_t baseline = residency().wired_size();

  auto big = allocator::allocator().malloc(32 * MB);
  CHECK_EQ(residency().wired_size(), baseline + 32 * MB);
  check_gpu_work();

  allocator::allocator().free(big);
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test a set cap of zero keeps everything in one set") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  residency().set_max_bytes_per_set(0);
  set_wired_limit(128 * MB);
  const size_t baseline = residency().wired_size();
  const size_t baseline_sets = residency().num_sets();

  std::vector<allocator::Buffer> bufs;
  for (int i = 0; i < 16; ++i) {
    bufs.push_back(allocator::allocator().malloc(4 * MB));
  }
  CHECK_EQ(residency().num_sets(), baseline_sets);
  CHECK_EQ(residency().wired_size(), baseline + 16 * 4 * MB);

  for (auto buf : bufs) {
    allocator::allocator().free(buf);
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test the wired limit is used up to its boundary") {
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  // Sample the baseline with a budget in place, then leave room for exactly one
  // more 4 MB allocation.
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();
  set_wired_limit(baseline + 4 * MB);

  auto first = allocator::allocator().malloc(4 * MB);
  CHECK_EQ(residency().wired_size(), baseline + 4 * MB);

  // The budget is exactly full: the next allocation is tracked but not wired.
  auto second = allocator::allocator().malloc(4 * MB);
  CHECK_EQ(residency().wired_size(), baseline + 4 * MB);

  // Freeing the wired one does not promote the pending one.
  allocator::allocator().free(first);
  CHECK_EQ(residency().wired_size(), baseline);

  allocator::allocator().free(second);
  CHECK_EQ(residency().wired_size(), baseline);
}

namespace {

// Page-aligned host memory a no-copy Metal buffer can wrap, filled with a
// known pattern; the deleter frees it and counts the call.
struct HostPages {
  size_t bytes;
  float* data;
  explicit HostPages(size_t bytes) : bytes(bytes) {
    data = static_cast<float*>(std::aligned_alloc(vm_page_size, bytes));
    for (size_t i = 0; i < bytes / sizeof(float); ++i) {
      data[i] = static_cast<float>(i % 7);
    }
  }
};

} // namespace

TEST_CASE("test a nonresident array never joins the residency sets") {
  CHECK_EQ(metal::kNonresidentArrayVersion, 1);
  if (!residency().enabled()) {
    return;
  }
  LimitGuard guard(0, 0);
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();
  const size_t active = get_active_memory();

  HostPages pages(16 * MB);
  int deleted = 0;
  {
    auto x = metal::nonresident_array(
        pages.data,
        {static_cast<int>(pages.bytes / sizeof(float))},
        float32,
        [&deleted](void* p) {
          ++deleted;
          std::free(p);
        });
    // No copy: the array reads the caller's pages.
    CHECK_EQ(x.data<float>(), pages.data);
    CHECK_EQ(get_active_memory(), active + 16 * MB);
    CHECK_EQ(residency().wired_size(), baseline);

    // A wired limit raised over it later does not wire it either.
    set_wired_limit(512 * MB);
    CHECK_EQ(residency().wired_size(), baseline);

    // The CPU stream reads it, and so does the GPU when an op binds it.
    auto cpu_rows = take(x, array({0, 1, 2, 3, 4, 5, 6, 7}), 0, Device::cpu);
    eval(cpu_rows);
    CHECK(array_equal(cpu_rows, array({0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 0.f}))
              .item<bool>());
    auto gpu_sum = sum(x, Device::gpu);
    eval(gpu_sum);
    synchronize();
    CHECK_EQ(residency().wired_size(), baseline);
  }
  // The deleter ran once, and release() left the sets' accounting alone.
  CHECK_EQ(deleted, 1);
  CHECK_EQ(get_active_memory(), active);
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test an ordinary no-copy array is wired once the limit covers it") {
  if (!residency().enabled()) {
    return;
  }
  // The control for the case above: the same pages through the plain no-copy
  // constructor are tracked, and wired as soon as the limit has room.
  LimitGuard guard(0, 0);
  set_wired_limit(256 * MB);
  const size_t baseline = residency().wired_size();
  HostPages pages(16 * MB);
  {
    array x(
        pages.data,
        {static_cast<int>(pages.bytes / sizeof(float))},
        float32,
        [](void* p) { std::free(p); });
    CHECK_EQ(x.data<float>(), pages.data);
    CHECK_EQ(residency().wired_size(), baseline + 16 * MB);
  }
  CHECK_EQ(residency().wired_size(), baseline);
}

TEST_CASE("test the refresh thread parks while nothing is wired") {
  if (!residency().enabled()) {
    return;
  }
  constexpr const char* key = "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS";
  struct EnvGuard {
    const char* key;
    std::string old;
    bool had;
    explicit EnvGuard(const char* k) : key(k), had(std::getenv(k) != nullptr) {
      if (had) {
        old = std::getenv(k);
      }
    }
    ~EnvGuard() {
      if (had) {
        setenv(key, old.c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  } env_guard(key);
  setenv(key, "5", 1);

  auto* device = metal::device(Device::gpu).mtl_device();
  metal::ResidencySets sets(device);

  // Bounded, so a thread that never gets there fails the check instead of
  // hanging the suite.
  auto eventually = [](auto&& condition) {
    for (int i = 0; i < 2000 && !condition(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return condition();
  };
  auto parks = [&] {
    if (!eventually([&] { return sets.refresh_parked(); })) {
      return false;
    }
    const size_t before = sets.refreshes();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    return sets.refresh_parked() && sets.refreshes() == before;
  };
  auto renews = [&] {
    const size_t target = sets.refreshes() + 2;
    return eventually([&] { return sets.refreshes() >= target; });
  };

  auto buf = NS::TransferPtr(
      device->newBuffer(4 * MB, MTL::ResourceStorageModeShared));
  sets.insert(buf.get()); // tracked, but the wired limit is 0
  CHECK_EQ(sets.wired_size(), 0);
  CHECK_GE(sets.tracked_size(), 4 * MB);
  CHECK(parks());

  sets.resize(sets.tracked_size()); // covers all of it
  CHECK_GE(sets.wired_size(), 4 * MB);
  CHECK(renews());

  // Empty under a raised limit, and filled again.
  sets.erase(buf.get());
  CHECK_EQ(sets.wired_size(), 0);
  CHECK_EQ(sets.tracked_size(), 0);
  CHECK(parks());
  sets.insert(buf.get());
  CHECK(renews());

  sets.resize(0);
  CHECK_EQ(sets.wired_size(), 0);
  CHECK(parks());

  // The total covers wired and unwired allocations alike.
  const size_t first = sets.tracked_size();
  auto buf2 = NS::TransferPtr(
      device->newBuffer(8 * MB, MTL::ResourceStorageModeShared));
  sets.insert(buf2.get());
  const size_t both = sets.tracked_size();
  CHECK_GE(both, first + 8 * MB);
  sets.resize(first); // room for one of them at most
  CHECK_EQ(sets.tracked_size(), both);
  sets.erase(buf.get());
  CHECK_EQ(sets.tracked_size(), both - first);
  sets.erase(buf2.get());
  CHECK_EQ(sets.tracked_size(), 0);
  CHECK_EQ(sets.wired_size(), 0);

  // With an interval of an hour, only the renewal on leaving the park counts.
  setenv(key, "3600000", 1);
  metal::ResidencySets slow(device);
  CHECK(eventually([&] { return slow.refresh_parked(); }));
  slow.resize(16 * MB);
  slow.insert(buf.get());
  CHECK(eventually([&] { return slow.refreshes() == 1; }));
  slow.erase(buf.get());
}
