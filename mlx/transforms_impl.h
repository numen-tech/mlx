// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "mlx/api.h"

namespace mlx::core::detail {

// eval_impl's degree of each array, keyed by array id (never 0), with the
// std::unordered_map operations it uses, in one flat table: unordered_map
// allocates a node per array of the graph on every eval. A pointer find() or
// operator[] returns is valid until the next insertion.
class DegreeMap {
 public:
  // The count of id, or nullptr.
  int* find(std::uintptr_t id) {
    auto slot = lookup(id);
    return (slot && slot->present) ? &slot->count : nullptr;
  }

  // Adds id with this count unless it is present (unordered_map::insert).
  void insert(std::uintptr_t id, int count) {
    auto& slot = slot_for(id);
    if (!slot.present) {
      slot.present = true;
      slot.count = count;
      size_++;
    }
  }

  // The count of id, added as 0 if absent (unordered_map::operator[]).
  int& operator[](std::uintptr_t id) {
    auto& slot = slot_for(id);
    if (!slot.present) {
      slot.present = true;
      slot.count = 0;
      size_++;
    }
    return slot.count;
  }

  void erase(std::uintptr_t id) {
    if (auto slot = lookup(id); slot && slot->present) {
      // The slot stays in its probe sequence, marked absent.
      slot->present = false;
      size_--;
    }
  }

  bool empty() const {
    return size_ == 0;
  }

 private:
  struct Slot {
    std::uintptr_t id{0};
    int count{0};
    bool present{false};
  };

  static size_t home(std::uintptr_t id, size_t mask) {
    return static_cast<size_t>((id * 0x9E3779B97F4A7C15ull) >> 32) & mask;
  }

  // The slot holding id, present or erased, or nullptr.
  Slot* lookup(std::uintptr_t id) {
    if (slots_.empty()) {
      return nullptr;
    }
    const size_t mask = slots_.size() - 1;
    for (size_t i = home(id, mask); slots_[i].id != 0; i = (i + 1) & mask) {
      if (slots_[i].id == id) {
        return &slots_[i];
      }
    }
    return nullptr;
  }

  // The slot holding id, present or erased, or a new one for it.
  Slot& slot_for(std::uintptr_t id) {
    if ((used_ + 1) * 2 > slots_.size()) {
      grow();
    }
    const size_t mask = slots_.size() - 1;
    size_t i = home(id, mask);
    while (slots_[i].id != 0 && slots_[i].id != id) {
      i = (i + 1) & mask;
    }
    if (slots_[i].id == 0) {
      slots_[i].id = id;
      used_++;
    }
    return slots_[i];
  }

  // Doubles the table (64 slots at first), dropping the erased ids.
  void grow() {
    std::vector<Slot> old(slots_.empty() ? 64 : slots_.size() * 2);
    old.swap(slots_);
    used_ = 0;
    const size_t mask = slots_.size() - 1;
    for (auto& slot : old) {
      if (slot.present) {
        size_t i = home(slot.id, mask);
        while (slots_[i].id != 0) {
          i = (i + 1) & mask;
        }
        slots_[i] = slot;
        used_++;
      }
    }
  }

  std::vector<Slot> slots_;
  // Slots with an id, erased ones included, and present ids.
  size_t used_{0};
  size_t size_{0};
};

MLX_API std::pair<std::vector<array>, std::vector<array>> vmap_trace(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& inputs,
    const std::vector<int>& in_axes);

MLX_API std::vector<array> vmap_replace(
    const std::vector<array>& inputs,
    const std::vector<array>& s_inputs,
    const std::vector<array>& s_outputs,
    const std::vector<int>& in_axes,
    const std::vector<int>& out_axes);

// Create an InTracing object during tracing operations to signify to the rest
// of the codebase that we are during tracing so evals should not throw away
// the graph.
struct InTracing {
  explicit InTracing(bool dynamic = false, bool grad = false) {
    grad_counter += grad;
    trace_stack().push_back({dynamic, grad});
  }
  ~InTracing() {
    grad_counter -= trace_stack().back().second;
    trace_stack().pop_back();
  }

  static bool in_tracing() {
    return !trace_stack().empty();
  }
  static bool in_dynamic_tracing() {
    // compile is always and only the outer-most transform
    return in_tracing() && trace_stack().front().first;
  }

  static bool in_grad_tracing() {
    return grad_counter > 0;
  }

 private:
  static thread_local int grad_counter;
  static std::vector<std::pair<char, char>>& trace_stack();
};

struct InExportTracing {
  InExportTracing() {
    counter()++;
  }
  ~InExportTracing() {
    counter()--;
  }

  static bool in_export_tracing() {
    return counter() > 0;
  }

 private:
  static int& counter();
};

struct RetainGraph {
  RetainGraph() {
    tracing_counter++;
  }
  ~RetainGraph() {
    tracing_counter--;
  }

  static bool retain_graph() {
    return tracing_counter > 0;
  }

 private:
  static thread_local int tracing_counter;
};

/** Return true if we are currently performing a function transformation in
 * order to keep the graph when evaluating tracer arrays. */
inline bool in_tracing() {
  return detail::InTracing::in_tracing();
}

/** Return true if the current trace is being recorded for export. */
inline bool in_export_tracing() {
  return detail::InExportTracing::in_export_tracing();
}

/** Return true if we are in a dynamic (shapeless) trace used for compiling or
 * exporting graphs with dynamic shapes.  */
inline bool in_dynamic_tracing() {
  return detail::InTracing::in_dynamic_tracing();
}

/** Return true if we are in a gradient trace (vjp, jvp, etc).  */
inline bool in_grad_tracing() {
  return detail::InTracing::in_grad_tracing();
}

inline bool retain_graph() {
  return detail::RetainGraph::retain_graph();
}

} // namespace mlx::core::detail
