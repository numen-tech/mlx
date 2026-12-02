// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <random>
#include <unordered_set>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/backend/metal/device.h"

using namespace mlx::core;

namespace {

// The set's elements, in its iteration order.
std::vector<const void*> elements(const metal::PointerSet& s) {
  return std::vector<const void*>(s.begin(), s.end());
}

bool same_elements(
    const metal::PointerSet& s,
    const std::unordered_set<const void*>& ref) {
  auto e = elements(s);
  if (e.size() != ref.size() || s.size() != ref.size()) {
    return false;
  }
  // No element twice, and each one in the reference.
  std::unordered_set<const void*> seen(e.begin(), e.end());
  return seen == ref;
}

} // namespace

TEST_CASE("test metal pointer set matches unordered_set") {
  // Pointers as the encoder sees them: a few thousand buffer addresses, 16-byte
  // aligned and clustered, plus null (a zero-size array's buffer).
  std::mt19937_64 rng(42);
  std::vector<const void*> pool = {nullptr};
  for (int i = 0; i < 4096; i++) {
    pool.push_back(
        reinterpret_cast<const void*>(
            uintptr_t(0x100000000ull) + (rng() % (1u << 20)) * 16));
  }

  metal::PointerSet s;
  std::unordered_set<const void*> ref;
  CHECK(s.empty());
  CHECK(!s.contains(pool[1]));
  CHECK(!s.erase(pool[1]));

  // Rounds of different sizes, so the table grows, is cleared and shrinks.
  for (int round = 0; round < 200; round++) {
    int ops = (round % 7 == 0) ? 6000 : 1 + int(rng() % 64);
    int span = (round % 7 == 0) ? int(pool.size()) : 1 + int(rng() % 48);
    for (int i = 0; i < ops; i++) {
      const void* p = pool[rng() % span];
      switch (rng() % 4) {
        case 0:
        case 1:
          CHECK_EQ(s.insert(p), ref.insert(p).second);
          break;
        case 2:
          CHECK_EQ(s.erase(p), ref.erase(p) == 1);
          break;
        default:
          CHECK_EQ(s.contains(p), ref.count(p) == 1);
      }
    }
    REQUIRE(same_elements(s, ref));
    for (auto p : pool) {
      if (s.contains(p) != (ref.count(p) == 1)) {
        FAIL("contains disagrees with the reference");
      }
    }
    if (round % 3 == 0) {
      s.clear();
      ref.clear();
      CHECK(s.empty());
      CHECK(elements(s).empty());
    } else if (round % 3 == 1) {
      auto released = s.release();
      CHECK(s.empty());
      CHECK_EQ(
          std::unordered_set<const void*>(released.begin(), released.end()),
          ref);
      CHECK_EQ(released.size(), ref.size());
      ref.clear();
    }
  }
}

TEST_CASE("test metal pointer set keeps insertion order, unions and swaps") {
  int storage[64];
  metal::PointerSet a, b;
  for (int i = 0; i < 40; i++) {
    CHECK(a.insert(&storage[i]));
    CHECK(!a.insert(&storage[i]));
  }
  auto e = elements(a);
  REQUIRE_EQ(e.size(), 40);
  for (int i = 0; i < 40; i++) {
    CHECK_EQ(e[i], &storage[i]);
  }

  // Erasing puts the last element in the erased one's place.
  CHECK(a.erase(&storage[3]));
  e = elements(a);
  REQUIRE_EQ(e.size(), 39);
  CHECK_EQ(e[3], &storage[39]);
  CHECK(!a.contains(&storage[3]));
  for (int i = 0; i < 40; i++) {
    CHECK_EQ(a.contains(&storage[i]), i != 3);
  }

  // Union: only the new elements are added.
  for (int i = 30; i < 50; i++) {
    b.insert(&storage[i]);
  }
  a.insert(b);
  CHECK_EQ(a.size(), 49);
  for (int i = 0; i < 50; i++) {
    CHECK_EQ(a.contains(&storage[i]), i != 3);
  }

  a.swap(b);
  CHECK_EQ(a.size(), 20);
  CHECK_EQ(b.size(), 49);
  CHECK(a.contains(&storage[45]));
  CHECK(!a.contains(&storage[0]));
  CHECK(b.contains(&storage[0]));
  b.clear();
  CHECK(b.empty());
  CHECK(!b.contains(&storage[0]));
  CHECK(b.insert(&storage[0]));
  CHECK_EQ(b.size(), 1);
}
