// Copyright © 2023-2024 Apple Inc.
#include <memory>

#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>
#include <string>

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core::gpu {

void init() {}

void new_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = metal::get_command_encoders();
  auto& d = metal::device(s.device);
  encoders.try_emplace(s.index, d, s.index, d.residency_sets());
}

void new_thread_unsafe_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = metal::get_global_command_encoders();
  auto& d = metal::device(s.device);
  encoders.try_emplace(s.index, d, s.index, d.residency_sets());
}

namespace {

// EXPERIMENT (not for merge): per primitive name, how many evaluations encoded
// 0, 1 or more launches and how many barriers went in while they did.
struct PrimitiveStats {
  struct Row {
    uint64_t evals{0}, zero{0}, one{0}, launches{0}, barriers{0}, max{0};
  };
  std::mutex mtx;
  std::map<std::string, Row> rows;
  void add(const char* name, uint64_t launches, uint64_t barriers) {
    std::lock_guard lk(mtx);
    auto& r = rows[std::string(name).substr(0, 48)];
    r.evals++;
    r.zero += launches == 0;
    r.one += launches == 1;
    r.launches += launches;
    r.barriers += barriers;
    r.max = std::max(r.max, launches);
  }
  ~PrimitiveStats() {
    for (auto& [name, r] : rows) {
      std::cerr << "[mlx:primitive-stats] " << name << " evals=" << r.evals
                << " zero=" << r.zero << " one=" << r.one
                << " launches=" << r.launches << " max=" << r.max
                << " barriers=" << r.barriers << std::endl;
    }
  }
};

PrimitiveStats& primitive_stats() {
  static PrimitiveStats stats;
  return stats;
}

} // namespace

void eval(array& arr) {
  metal::ScopedAutoreleasePool pool;
  auto s = arr.primitive().stream();
  auto& encoder = metal::get_command_encoder(s);
  auto* command_buffer = encoder.get_command_buffer();

  // arr.outputs(), in a vector this thread keeps between calls: its storage
  // is taken out for the call and put back after, so a nested eval on the
  // thread allocates its own.
  static thread_local std::vector<array> outputs_storage;
  std::vector<array> outputs = std::move(outputs_storage);
  outputs.clear();
  {
    auto& siblings = arr.siblings();
    auto idx = arr.sibling_position();
    outputs.reserve(siblings.size() + 1);
    outputs.insert(outputs.end(), siblings.begin(), siblings.begin() + idx);
    outputs.push_back(arr);
    outputs.insert(outputs.end(), siblings.begin() + idx, siblings.end());
  }
  {
    // If the array is a tracer hold a reference
    // to its inputs so they don't get donated
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }

    debug_set_primitive_buffer_label(command_buffer, arr.primitive());
    // EXPERIMENT (MLX_ENCODE_STATS): launches and barriers by primitive.
    static const bool stats = std::getenv("MLX_ENCODE_STATS") != nullptr;
    metal::Counters before{};
    if (stats) {
      before = metal::counters();
    }
    arr.primitive().eval_gpu(arr.inputs(), outputs);
    if (stats) {
      auto after = metal::counters();
      primitive_stats().add(
          arr.primitive().name(),
          after.dispatches - before.dispatches,
          after.barriers - before.barriers);
    }
  }
  outputs.clear();
  outputs_storage = std::move(outputs);
  // Keep the inputs and the siblings alive until the command buffer completes
  // (it holds unretained references): the encoder releases them in the one
  // completion handler commit() adds. Not the output's own buffer, which an
  // input may have donated: holding it would keep it from the next donation.
  const auto& out_data = arr.data_shared_ptr();
  for (auto& in : arr.inputs()) {
    if (in.data_shared_ptr() != out_data) {
      encoder.retain_until_completed(in.data_shared_ptr());
    }
  }
  for (auto& sib : arr.siblings()) {
    if (sib.data_shared_ptr() != out_data) {
      encoder.retain_until_completed(sib.data_shared_ptr());
    }
  }

  if (encoder.needs_commit()) {
    encoder.end_encoding();
    scheduler::notify_new_task(s);
    encoder.commit([s]() { scheduler::notify_task_completion(s); });
  }
}

void finalize(Stream s) {
  auto pool = metal::new_scoped_memory_pool();
  auto& encoder = metal::get_command_encoder(s);
  auto* cb = encoder.get_command_buffer();
  encoder.end_encoding();
  encoder.commit();
}

void synchronize(Stream s, bool explicit_sync) {
  metal::get_command_encoder(s).synchronize(explicit_sync);
}

void clear_streams() {
  metal::get_command_encoders().clear();
  if (is_main_thread()) {
    metal::get_global_command_encoders().clear();
  }
}

} // namespace mlx::core::gpu
