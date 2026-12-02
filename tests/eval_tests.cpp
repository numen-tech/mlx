// Copyright © 2023 Apple Inc.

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
