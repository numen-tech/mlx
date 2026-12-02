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

namespace mlx::core {
extern int experiment_eval_level; // EXPERIMENT
}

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
    uint64_t intra{0};
  };
  std::mutex mtx;
  std::map<std::string, Row> rows;
  int last_level{-2};
  void add(const char* name, uint64_t launches, uint64_t barriers) {
    std::lock_guard lk(mtx);
    auto& r = rows[std::string(name).substr(0, 48)];
    // Barriers that are not the one between two launch levels.
    if (launches > 0) {
      bool same = mlx::core::experiment_eval_level == last_level;
      r.intra += same ? barriers : (barriers > 0 ? barriers - 1 : 0);
      last_level = mlx::core::experiment_eval_level;
    }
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
                << " barriers=" << r.barriers << " intra=" << r.intra
                << std::endl;
    }
  }
};

PrimitiveStats& primitive_stats() {
  static PrimitiveStats stats;
  return stats;
}

} // namespace

void eval(array& arr) {
  auto pool = metal::new_scoped_memory_pool();
  auto s = arr.primitive().stream();
  auto& encoder = metal::get_command_encoder(s);
  auto* command_buffer = encoder.get_command_buffer();

  auto outputs = arr.outputs();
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
  std::unordered_set<std::shared_ptr<array::Data>> buffers;
  for (auto& in : arr.inputs()) {
    buffers.insert(in.data_shared_ptr());
  }
  for (auto& s : arr.siblings()) {
    buffers.insert(s.data_shared_ptr());
  }
  // Remove the output if it was donated to by an input
  if (auto it = buffers.find(arr.data_shared_ptr()); it != buffers.end()) {
    buffers.erase(it);
  }

  if (encoder.needs_commit()) {
    encoder.end_encoding();
    scheduler::notify_new_task(s);
    encoder.commit([s, buffers = std::move(buffers)]() {
      scheduler::notify_task_completion(s);
    });
  } else {
    command_buffer->addCompletedHandler(
        [buffers = std::move(buffers)](MTL::CommandBuffer* cbuf) {});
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
