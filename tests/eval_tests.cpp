// Copyright © 2023 Apple Inc.

#include <cstdlib>
#include <random>
#include <unordered_map>

#include "doctest/doctest.h"

#include "mlx/mlx.h"
#include "mlx/transforms_impl.h"

using namespace mlx::core;

TEST_CASE("test eval degree map matches unordered_map") {
  // The operations eval_impl uses, in random order, on ids as array ids are:
  // nonzero, aligned and clustered. Few ids in some rounds, so that erased
  // ids come back, and many in others, so that the table grows.
  std::mt19937_64 rng(7);
  for (int round = 0; round < 60; round++) {
    detail::DegreeMap map;
    std::unordered_map<std::uintptr_t, int> ref;
    CHECK(map.empty());
    CHECK_EQ(map.find(0x1000), nullptr);
    map.erase(0x1000);
    const int span = (round % 3 == 0) ? 20000 : 1 + int(rng() % 200);
    const int ops = (round % 3 == 0) ? 60000 : 2000;
    for (int i = 0; i < ops; i++) {
      std::uintptr_t id = 0x100000000ull + (rng() % span) * 96;
      switch (rng() % 5) {
        case 0:
          map.insert(id, 1 + int(i % 3));
          ref.insert({id, 1 + int(i % 3)});
          break;
        case 1:
          map[id]++;
          ref[id]++;
          break;
        case 2:
          map[id] -= 1;
          ref[id] -= 1;
          break;
        case 3:
          map.erase(id);
          ref.erase(id);
          break;
        default: {
          auto found = map.find(id);
          auto it = ref.find(id);
          REQUIRE_EQ(found != nullptr, it != ref.end());
          if (found) {
            REQUIRE_EQ(*found, it->second);
          }
        }
      }
      REQUIRE_EQ(map.empty(), ref.empty());
    }
    for (auto& [id, count] : ref) {
      auto found = map.find(id);
      REQUIRE(found != nullptr);
      REQUIRE_EQ(*found, count);
      map.erase(id);
    }
    CHECK(map.empty());
  }
}

TEST_CASE("test eval") {
  {
    array x(1.0);
    array y(1);
    array z(true);
    eval({x, y, z});
    CHECK_EQ(x.item<float>(), 1.0);
  }

  {
    array x(1.0);
    array y = ones({2, 2});
    array z(true);
    eval({x, y, z});
    CHECK(array_equal(y, array({1.0, 1.0, 1.0, 1.0}, {2, 2})).item<bool>());
  }
}

TEST_CASE("test eval multiple") {
  auto x = ones({10, 10});
  auto y = ones({10, 10});
  eval({x, y});
  CHECK(array_equal(x, y).item<bool>());

  auto a = x + y;
  auto b = x - y;
  eval({a, b});
  CHECK(array_equal(a, full({10, 10}, 2.0f)).item<bool>());
  CHECK(array_equal(b, full({10, 10}, 0.0f)).item<bool>());

  x = ones({10, 10});
  y = ones({10, 10});
  eval(x, y);
  CHECK(array_equal(x, y).item<bool>());

  a = x + y;
  b = x - y;
  eval(a, b);
  CHECK(array_equal(a, full({10, 10}, 2.0f)).item<bool>());
  CHECK(array_equal(b, full({10, 10}, 0.0f)).item<bool>());
}

TEST_CASE("test eval with tracer when not tracing") {
  // Since we are not tracing it doesn't matter that the array flags are
  // tracers they will always be detached.
  auto x = array(1);
  x.set_tracer(true);
  CHECK(!x.is_tracer());
  eval(x);
  CHECK(!x.has_primitive());
  CHECK(x.is_available());

  x = ones({2, 3});
  x.set_tracer(true);
  eval(x);
  CHECK(!x.has_primitive());
  CHECK(x.is_available());
}

TEST_CASE("test eval graph retention when not tracing") {
  // Since we are not tracing it doesn't matter that the array flags are
  // tracers they will always be detached.
  auto x = array(1);
  x.set_tracer(true);
  auto y = array(2);
  auto z = x + y;
  eval(z);
  CHECK(!z.has_primitive());
  CHECK(z.is_available());
  CHECK_EQ(z.item<int>(), 3);

  z.set_tracer(false);
  CHECK_EQ(z.item<int>(), 3);
  CHECK(!z.has_primitive());
  CHECK(z.is_available());

  z = x + y;
  auto a = z + x;
  auto b = a + y;
  eval(b);
  CHECK(!z.has_primitive());
  CHECK(z.is_available());
  CHECK(!a.has_primitive());
  CHECK(a.is_available());
}

TEST_CASE("test the eval level order evaluates the same values") {
  if (std::getenv("MLX_EVAL_LEVEL_ORDER") != nullptr) {
    return;
  }
  // Random graphs of launching nodes, buffer-sharing nodes and a two-output
  // node, some wider than the breadth-first width limit (the depth-first
  // excursion), evaluated in both orders.
  auto build = [](unsigned seed) {
    std::mt19937 rng(seed);
    auto pick = [&rng](int n) {
      return static_cast<int>(rng() % static_cast<unsigned>(n));
    };
    std::vector<array> pool;
    for (int i = 0; i < 4; ++i) {
      pool.push_back(
          reshape(arange(24.0f) * static_cast<float>(i + 1) * 0.01f, {4, 6}));
    }
    int n = 20 + pick(100);
    for (int i = 0; i < n; ++i) {
      auto a = pool[pick(static_cast<int>(pool.size()))];
      auto b = pool[pick(static_cast<int>(pool.size()))];
      switch (pick(8)) {
        case 0:
          pool.push_back(sin(a));
          break;
        case 1:
          pool.push_back(add(a, b));
          break;
        case 2:
          pool.push_back(reshape(reshape(a, {24}), {4, 6}));
          break;
        case 3:
          pool.push_back(squeeze(expand_dims(a, 0), 0));
          break;
        case 4:
          pool.push_back(transpose(transpose(multiply(a, b))));
          break;
        case 5: {
          auto parts = split(a, 2, 1);
          pool.push_back(concatenate({parts[1], parts[0]}, 1));
          break;
        }
        case 6:
          pool.push_back(stop_gradient(cos(a)));
          break;
        default:
          pool.push_back(slice(concatenate({a, b}, 0), {0, 0}, {4, 6}));
          break;
      }
    }
    // Every array is an input of the output: far wider than the width limit.
    auto out = pool[0];
    for (size_t i = 1; i < pool.size(); ++i) {
      out = add(out, pool[i]);
    }
    return std::vector<array>{out, pool.back(), pool[pool.size() / 2]};
  };

  for (unsigned seed = 0; seed < 40; ++seed) {
    auto off = build(seed);
    set_eval_level_order(false);
    eval(off);
    auto on = build(seed);
    set_eval_level_order(true);
    eval(on);
    set_eval_level_order(false);
    for (size_t i = 0; i < on.size(); ++i) {
      CHECK(array_equal(on[i], off[i]).item<bool>());
    }
  }
}
