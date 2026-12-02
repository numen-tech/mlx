// Copyright © 2023-2026 Apple Inc.

#include <algorithm>
#include <chrono>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/scheduler.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

namespace {

// What BufferCache does, written the plain way: the buffers by size (equal
// sizes in the order they came in) and by age.
struct ReferenceBufferCache {
  size_t page_size;
  std::multimap<size_t, size_t*> by_size;
  std::list<size_t*> by_age; // newest first
  size_t pool_size{0};
  std::vector<size_t*> freed;

  size_t* reuse(size_t size) {
    auto it = by_size.lower_bound(size);
    if (it == by_size.end() ||
        it->first >= std::min(2 * size, size + 2 * page_size)) {
      return nullptr;
    }
    auto buf = it->second;
    pool_size -= it->first;
    by_age.remove(buf);
    by_size.erase(it);
    return buf;
  }

  void recycle(size_t* buf) {
    by_age.push_front(buf);
    pool_size += *buf;
    by_size.emplace(*buf, buf);
  }

  int release(size_t min_bytes) {
    if (min_bytes >= 0.9 * pool_size) {
      return clear();
    }
    int n = 0;
    size_t total = 0;
    while (!by_age.empty() && total < min_bytes) {
      auto buf = by_age.back();
      by_age.pop_back();
      total += *buf;
      freed.push_back(buf);
      n++;
      auto its = by_size.equal_range(*buf);
      by_size.erase(std::find_if(its.first, its.second, [buf](auto& el) {
        return el.second == buf;
      }));
    }
    pool_size -= total;
    return n;
  }

  int clear() {
    int n = 0;
    for (auto& [size, buf] : by_size) {
      freed.push_back(buf);
      n++;
    }
    by_size.clear();
    by_age.clear();
    pool_size = 0;
    return n;
  }
};

} // namespace

TEST_CASE("test buffer cache hands out the same buffers as the plain one") {
  // A "buffer" is its size. Sizes repeat, so that equal keys are common.
  const size_t page = 4096;
  std::vector<size_t> sizes;
  std::mt19937_64 rng(11);
  for (int i = 0; i < 3000; i++) {
    size_t pages = 1 + rng() % 24;
    sizes.push_back((rng() % 3 == 0) ? 64 + rng() % 4000 : pages * page);
  }

  std::vector<size_t*> freed;
  BufferCache<size_t> cache(
      page, [](size_t* buf) { return *buf; }, [&freed](size_t* buf) {
        freed.push_back(buf);
      });
  ReferenceBufferCache ref{page};
  std::vector<size_t*> out; // buffers outside the cache
  for (auto& s : sizes) {
    out.push_back(&s);
  }

  for (int step = 0; step < 200000; step++) {
    auto op = rng() % 100;
    if (op < 48 && !out.empty()) {
      auto i = rng() % out.size();
      auto buf = out[i];
      out[i] = out.back();
      out.pop_back();
      if (rng() % 2) {
        cache.recycle_to_cache(buf);
      } else {
        cache.recycle_to_cache(buf, *buf);
      }
      ref.recycle(buf);
    } else if (op < 96) {
      size_t want = (rng() % 3 == 0) ? 64 + rng() % 4000
                                     : (1 + rng() % 24) * page;
      auto got = cache.reuse_from_cache(want);
      REQUIRE_EQ(got, ref.reuse(want));
      if (got) {
        out.push_back(got);
      }
    } else if (op < 99) {
      size_t bytes = rng() % (64 * page);
      REQUIRE_EQ(cache.release_cached_buffers(bytes), ref.release(bytes));
    } else {
      REQUIRE_EQ(cache.clear(), ref.clear());
    }
    REQUIRE_EQ(cache.cache_size(), ref.pool_size);
    // Released buffers: the same ones (clear() frees in size order in both).
    REQUIRE_EQ(freed.size(), ref.freed.size());
    if (!freed.empty()) {
      REQUIRE(freed == ref.freed);
      for (auto buf : freed) {
        out.push_back(buf);
      }
      freed.clear();
      ref.freed.clear();
    }
  }
}

TEST_CASE("test simple allocations") {
  {
    auto buffer = allocator::allocator().malloc(sizeof(float));
    auto fptr = static_cast<float*>(buffer.raw_ptr());
    *fptr = 0.5f;
    CHECK_EQ(*fptr, 0.5f);
    allocator::allocator().free(buffer);
  }

  {
    auto buffer = allocator::allocator().malloc(128 * sizeof(int));
    int* ptr = static_cast<int*>(buffer.raw_ptr());
    for (int i = 0; i < 128; ++i) {
      ptr[i] = i;
    }
    allocator::allocator().free(buffer);
  }

  {
    auto buffer = allocator::allocator().malloc(0);
    allocator::allocator().free(buffer);
  }
}

TEST_CASE("test large allocations") {
  size_t size = 1 << 30;
  for (int i = 0; i < 100; ++i) {
    auto buffer = allocator::allocator().malloc(size);
    allocator::allocator().free(buffer);
  }
}

TEST_CASE("test cached allocation keeps capacity") {
  auto old_limit = set_cache_limit(1 << 20);
  clear_cache();

  auto large = allocator::allocator().malloc(8192);
  allocator::allocator().free(large);
  auto cached = get_cache_memory();
  CHECK_GE(cached, 8192);

  auto small = allocator::allocator().malloc(6000);
  CHECK_GE(allocator::allocator().size(small), cached);
  allocator::allocator().free(small);
  CHECK_GE(get_cache_memory(), cached);

  clear_cache();
  set_cache_limit(old_limit);
}

TEST_CASE("test array buffer size") {
  auto a = array({1.0f, 2.0f, 3.0f, 4.0f});
  auto view = reshape(a, {2, 2});

  CHECK_THROWS_AS(get_array_buffer_size({view}), std::invalid_argument);

  eval(view);
  auto a_size = a.buffer_size();
  CHECK_EQ(get_array_buffer_size({}), 0);
  CHECK_EQ(get_array_buffer_size({a}), a_size);
  CHECK_EQ(get_array_buffer_size({a, a}), a_size);
  CHECK_EQ(get_array_buffer_size({a, view}), a_size);

  auto b = array({5.0f, 6.0f});
  CHECK_EQ(get_array_buffer_size({a, b}), a_size + b.buffer_size());
  CHECK_EQ(get_array_buffer_size({array({})}), 0);
}

TEST_CASE("test clear cache synchronizes cpu streams") {
  if (is_available(Device{Device::gpu})) {
    return;
  }

  auto old_limit = set_cache_limit(1 << 20);
  clear_cache();

  auto cached = allocator::allocator().malloc(8192);
  allocator::allocator().free(cached);
  CHECK_GE(get_cache_memory(), 8192);

  auto task_started = std::make_shared<std::promise<void>>();
  auto task_started_future = task_started->get_future();
  auto release_task = std::make_shared<std::promise<void>>();
  auto release_task_future = release_task->get_future().share();
  auto task_finished = std::make_shared<std::promise<void>>();
  auto task_finished_future = task_finished->get_future();
  auto clear_finished = std::make_shared<std::promise<void>>();
  auto clear_finished_future = clear_finished->get_future();

  auto stream = new_stream(Device{Device::cpu});
  scheduler::enqueue(
      stream, [task_started, release_task_future, task_finished] {
        task_started->set_value();
        release_task_future.wait();
        task_finished->set_value();
      });

  task_started_future.wait();

  std::thread clear_thread([clear_finished] {
    clear_cache();
    clear_finished->set_value();
  });

  CHECK_EQ(
      clear_finished_future.wait_for(std::chrono::milliseconds(50)),
      std::future_status::timeout);

  release_task->set_value();

  CHECK_EQ(
      task_finished_future.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  CHECK_EQ(
      clear_finished_future.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  clear_thread.join();

  set_cache_limit(old_limit);
}
