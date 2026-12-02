// Copyright © 2026 Apple Inc.

#include <cstdlib>
#include <thread>

#include "doctest/doctest.h"

#include "mlx/backend/metal/metal.h"
#include "mlx/mlx.h"

using namespace mlx::core;

TEST_CASE("test metal counters count dispatches, commits, syncs and waits") {
  // Use the GPU explicitly: DEVICE=cpu makes the CPU the default device.
  Device gpu = Device::gpu;
  auto a = random::normal({64, 64}, float32, 0.0, 1.0, std::nullopt, gpu);
  auto b = random::normal({64, 64}, float32, 0.0, 1.0, std::nullopt, gpu);
  eval(a, b);

  metal::reset();
  auto z = metal::counters();
  CHECK_EQ(z.dispatches, 0);
  CHECK_EQ(z.commits, 0);
  CHECK_EQ(z.syncs, 0);
  CHECK_EQ(z.waits, 0);

  auto c = matmul(a, b, gpu);
  eval(c);
  auto after_eval = metal::counters();
  CHECK_GE(after_eval.dispatches, 1);
  CHECK_GE(after_eval.commits, 1);
  CHECK_EQ(after_eval.syncs, 0);
  // eval() blocks on c's completion event unless the GPU already signaled it
  // before the host checked, so at most one wait.
  CHECK_LE(after_eval.waits, 1);

  // Re-evaluating (or reading) an evaluated array does not wait again.
  eval(c);
  CHECK_EQ(metal::counters().waits, after_eval.waits);

  synchronize(default_stream(gpu));
  auto after_sync = metal::counters();
  CHECK_EQ(after_sync.syncs, 1);
  CHECK_EQ(after_sync.waits, after_eval.waits + 1);
  CHECK_GE(after_sync.commits, after_eval.commits + 1);
  CHECK_EQ(after_sync.dispatches, after_eval.dispatches);

  metal::reset();
  auto r = metal::counters();
  CHECK_EQ(r.dispatches, 0);
  CHECK_EQ(r.commits, 0);
  CHECK_EQ(r.syncs, 0);
  CHECK_EQ(r.waits, 0);
}

TEST_CASE("test metal counters skip CPU-only work") {
  Device cpu = Device::cpu;
  auto a = random::normal({64, 64}, float32, 0.0, 1.0, std::nullopt, cpu);
  auto b = random::normal({64, 64}, float32, 0.0, 1.0, std::nullopt, cpu);
  eval(a, b);

  metal::reset();
  auto c = matmul(a, b, cpu);
  eval(c);
  synchronize(default_stream(cpu));
  auto r = metal::counters();
  CHECK_EQ(r.dispatches, 0);
  CHECK_EQ(r.commits, 0);
  CHECK_EQ(r.syncs, 0);
  CHECK_EQ(r.waits, 0);
}

TEST_CASE("test metal counters skip encoder teardown") {
  // A new thread gets its own GPU stream, so clear_streams() there does not
  // touch the streams of the main thread.
  std::thread t([]() {
    Device gpu = Device::gpu;
    auto a = random::normal({64, 64}, float32, 0.0, 1.0, std::nullopt, gpu);
    eval(a);
    metal::reset();
    clear_streams();
  });
  t.join();

  auto r = metal::counters();
  CHECK_EQ(r.syncs, 0);
  CHECK_EQ(r.waits, 0);
}

TEST_CASE("test metal counters skip eval error recovery") {
  Device gpu = Device::gpu;
  auto a = full({1024}, 3.0f, gpu);
  auto b = multiply(a, array(2.0f), gpu);
  // A Metal compile error makes the kernel throw at eval time.
  auto kernel = fast::metal_kernel(
      "test_metal_counters_bad_kernel",
      {"inp"},
      {"out"},
      "this is not metal code {");
  auto outs = kernel(
      {b},
      {b.shape()},
      {b.dtype()},
      {1, 1, 1},
      {1, 1, 1},
      {},
      std::nullopt,
      false,
      gpu);

  metal::reset();
  CHECK_THROWS(eval(outs[0]));
  CHECK_EQ(metal::counters().syncs, 0);
  CHECK(all(equal(b, array(6.0f), gpu), gpu).item<bool>());
}

TEST_CASE("test the eval level order encodes launches level by level") {
  if (std::getenv("MLX_EVAL_LEVEL_ORDER") != nullptr) {
    // The variable decides alone: there are no two arms to compare.
    return;
  }
  Device gpu = Device::gpu;
  auto x = random::normal({32, 32}, float32, 0.0, 1.0, std::nullopt, gpu);
  eval(x);

  // Two chains of six launches from x. Every launch of b is followed by two
  // nodes that only share its buffer, so b is three times as many graph nodes
  // deep as a, and the breadth-first tape runs b's first launches before a's
  // first and the rest out of step.
  auto run = [&](bool level_order) {
    auto a = x;
    auto b = x;
    for (int i = 0; i < 6; ++i) {
      a = sin(a, gpu);
      b = squeeze(expand_dims(cos(b, gpu), 0, gpu), 0, gpu);
    }
    auto y = add(a, b, gpu);
    synchronize(default_stream(gpu));
    set_eval_level_order(level_order);
    metal::reset();
    eval(y);
    auto barriers = metal::counters().barriers;
    set_eval_level_order(false);
    return std::make_pair(y, barriers);
  };

  auto [y_off, barriers_off] = run(false);
  auto [y_on, barriers_on] = run(true);
  // Seven levels of launches (six of sin and cos side by side, then the add):
  // one barrier between two levels.
  CHECK_EQ(barriers_on, 6);
  CHECK_GT(barriers_off, barriers_on);
  CHECK(array_equal(y_on, y_off).item<bool>());
  CHECK_FALSE(eval_level_order());
}

TEST_CASE("test the eval level order counts the copy of contiguous") {
  if (std::getenv("MLX_EVAL_LEVEL_ORDER") != nullptr) {
    return;
  }
  Device gpu = Device::gpu;
  auto x = random::normal({32, 32}, float32, 0.0, 1.0, std::nullopt, gpu);
  eval(x);

  // Eight launches a chain: a is eight sin, b four times a cos and the copy
  // contiguous() makes of its transpose. c, on the side, is a contiguous()
  // that copies nothing (a transpose that moves an axis of length 1), so it
  // adds no level.
  auto run = [&](bool level_order) {
    auto a = x;
    auto b = x;
    for (int i = 0; i < 4; ++i) {
      a = sin(sin(a, gpu), gpu);
      b = contiguous(transpose(cos(b, gpu), {1, 0}, gpu), false, gpu);
    }
    auto c = contiguous(
        transpose(expand_dims(a, 0, gpu), {1, 0, 2}, gpu), false, gpu);
    auto y = add(squeeze(c, 1, gpu), b, gpu);
    synchronize(default_stream(gpu));
    set_eval_level_order(level_order);
    metal::reset();
    eval(y);
    auto counters = metal::counters();
    set_eval_level_order(false);
    return std::make_tuple(y, counters.barriers, counters.dispatches);
  };

  auto [y_off, barriers_off, dispatches_off] = run(false);
  auto [y_on, barriers_on, dispatches_on] = run(true);
  // 8 sin, 4 cos, 4 copies and the add: c's contiguous() launched nothing.
  CHECK_EQ(dispatches_on, 17);
  CHECK_EQ(dispatches_off, 17);
  // Nine levels of launches: one barrier between two levels.
  CHECK_EQ(barriers_on, 8);
  CHECK_GT(barriers_off, barriers_on);
  CHECK(array_equal(y_on, y_off).item<bool>());
}
