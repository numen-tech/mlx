// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <Metal/Metal.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

#include "mlx/array.h"
#include "mlx/backend/common/metal_kernel.h"
#include "mlx/backend/metal/gpu_family.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/device.h"

namespace mlx::core::metal {

using MTLFCList =
    std::vector<std::tuple<const void*, MTL::DataType, NS::UInteger>>;

class Device;

// A set of pointers in one open-addressing table over a list of its elements:
// an insert allocates no node, clear() keeps the storage, and iteration is in
// insertion order. For the encoder's dependency tracking, which fills and
// clears several sets per operation.
class PointerSet {
 public:
  // Adds p; true if it was not in the set.
  bool insert(const void* p) {
    if ((items_.size() + 1) * 2 > slots_.size()) {
      rehash(slots_.empty() ? kMinSlots : slots_.size() * 2);
    }
    const size_t mask = slots_.size() - 1;
    size_t i = home(p, mask);
    while (slots_[i] != 0) {
      if (items_[slots_[i] - 1] == p) {
        return false;
      }
      i = (i + 1) & mask;
    }
    items_.push_back(p);
    slots_[i] = static_cast<uint32_t>(items_.size());
    return true;
  }

  void insert(const PointerSet& other) {
    for (auto p : other.items_) {
      insert(p);
    }
  }

  bool contains(const void* p) const {
    if (items_.empty()) {
      return false;
    }
    const size_t mask = slots_.size() - 1;
    for (size_t i = home(p, mask); slots_[i] != 0; i = (i + 1) & mask) {
      if (items_[slots_[i] - 1] == p) {
        return true;
      }
    }
    return false;
  }

  // Removes p; true if it was in the set. The last element takes its place in
  // the iteration order.
  bool erase(const void* p) {
    if (items_.empty()) {
      return false;
    }
    const size_t mask = slots_.size() - 1;
    size_t hole = home(p, mask);
    while (slots_[hole] == 0 || items_[slots_[hole] - 1] != p) {
      if (slots_[hole] == 0) {
        return false;
      }
      hole = (hole + 1) & mask;
    }
    const uint32_t index = slots_[hole] - 1;
    // Close the gap in the probe sequence: an entry moves back into the hole
    // unless its home slot lies after the hole.
    for (size_t j = (hole + 1) & mask; slots_[j] != 0; j = (j + 1) & mask) {
      const size_t h = home(items_[slots_[j] - 1], mask);
      if (((j - h) & mask) >= ((j - hole) & mask)) {
        slots_[hole] = slots_[j];
        hole = j;
      }
    }
    slots_[hole] = 0;
    const uint32_t last = static_cast<uint32_t>(items_.size() - 1);
    if (index != last) {
      const void* moved = items_[last];
      items_[index] = moved;
      size_t k = home(moved, mask);
      while (slots_[k] != last + 1) {
        k = (k + 1) & mask;
      }
      slots_[k] = index + 1;
    }
    items_.pop_back();
    return true;
  }

  void clear() {
    if (!items_.empty()) {
      reset_slots();
      items_.clear();
    }
  }

  // The elements, leaving the set empty.
  std::vector<const void*> release() {
    std::vector<const void*> out;
    if (!items_.empty()) {
      reset_slots();
      out.reserve(items_.size());
      out.swap(items_);
    }
    return out;
  }

  void swap(PointerSet& other) {
    slots_.swap(other.slots_);
    items_.swap(other.items_);
  }

  size_t size() const {
    return items_.size();
  }
  bool empty() const {
    return items_.empty();
  }
  auto begin() const {
    return items_.begin();
  }
  auto end() const {
    return items_.end();
  }

 private:
  static constexpr size_t kMinSlots = 16;

  static size_t home(const void* p, size_t mask) {
    return static_cast<size_t>(
               (reinterpret_cast<uintptr_t>(p) * 0x9E3779B97F4A7C15ull) >> 32) &
        mask;
  }

  // Zeroes the table, shrinking one that a past operation grew far beyond
  // what the elements now in it need, so that clear() stays proportional to
  // the recent size.
  void reset_slots() {
    size_t want = kMinSlots;
    while (want < (items_.size() + 1) * 2) {
      want *= 2;
    }
    if (slots_.size() > 4 * want) {
      slots_.resize(want);
    }
    std::fill(slots_.begin(), slots_.end(), 0u);
  }

  void rehash(size_t n) {
    slots_.assign(n, 0u);
    const size_t mask = n - 1;
    for (size_t index = 0; index < items_.size(); index++) {
      size_t i = home(items_[index], mask);
      while (slots_[i] != 0) {
        i = (i + 1) & mask;
      }
      slots_[i] = static_cast<uint32_t>(index + 1);
    }
  }

  // 0 for an empty slot, else 1 + the element's index in items_.
  std::vector<uint32_t> slots_;
  std::vector<const void*> items_;
};

class MLX_API CommandEncoder {
 public:
  CommandEncoder(Device& d, int index, ResidencySets& residency_sets);
  ~CommandEncoder();

  CommandEncoder(const CommandEncoder&) = delete;
  CommandEncoder& operator=(const CommandEncoder&) = delete;

  struct ConcurrentContext {
    ConcurrentContext(CommandEncoder& enc) : enc(enc) {
      enc.concurrent_ = true;
    }
    ~ConcurrentContext() {
      enc.concurrent_ = false;
      enc.prev_outputs_.insert(enc.concurrent_outputs_);
      enc.concurrent_outputs_.clear();
    }

   private:
    CommandEncoder& enc;
  };

  void set_buffer(const MTL::Buffer* buf, int idx, int64_t offset = 0);
  void set_input_array(const array& a, int idx, int64_t offset = 0);
  void set_output_array(array& a, int idx, int64_t offset = 0);
  void register_output_array(const array& a);

  void add_temporary(array arr);
  void add_temporaries(std::vector<array> arrays);

  // Keep a buffer alive until the current command buffer completes; commit()
  // moves the list into that buffer's completion handler. A buffer bound
  // by several operations is listed once per operation, back-to-back repeats
  // excepted (the idea is ml-explore/mlx#4048's).
  void retain_until_completed(const std::shared_ptr<array::Data>& data) {
    if (data && (retained_.empty() || retained_.back() != data)) {
      retained_.push_back(data);
    }
  }

  void dispatch_threadgroups(MTL::Size grid_dims, MTL::Size group_dims);
  void dispatch_threads(MTL::Size grid_dims, MTL::Size group_dims);
  void maybeInsertBarrier();

  void set_compute_pipeline_state(MTL::ComputePipelineState* kernel) {
    get_command_encoder()->setComputePipelineState(kernel);
  }

  template <typename Vec, typename = std::enable_if_t<is_vector_v<Vec>>>
  void set_vector_bytes(const Vec& vec, size_t nelems, int idx) {
    using T = typename Vec::value_type;
    if (nelems > 0) {
      get_command_encoder()->setBytes(vec.data(), nelems * sizeof(T), idx);
    } else {
      T val{};
      get_command_encoder()->setBytes(&val, sizeof(T), idx);
    }
  }
  template <typename Vec, typename = std::enable_if_t<is_vector_v<Vec>>>
  void set_vector_bytes(const Vec& vec, int idx) {
    return set_vector_bytes(vec, vec.size(), idx);
  }

  template <typename T>
  void set_bytes(const T* v, int n, int idx) {
    return get_command_encoder()->setBytes(v, n * sizeof(T), idx);
  }

  template <typename T>
  void set_bytes(const T& v, int idx) {
    return get_command_encoder()->setBytes(&v, sizeof(T), idx);
  }

  void set_threadgroup_memory_length(size_t length, int idx) {
    get_command_encoder()->setThreadgroupMemoryLength(length, idx);
  }

  ConcurrentContext start_concurrent() {
    return ConcurrentContext(*this);
  }

  void barrier();
  void end_encoding(bool wait_in_flight = false);
  void wait_event(Event event, uint64_t value);
  void signal_event(Event event, uint64_t value);
  bool needs_commit() const;
  void commit(std::function<void()> completion = nullptr);
  void synchronize(bool explicit_sync = false);

  MTL::CommandBuffer* get_command_buffer() const {
    return buffer_.get();
  }

 private:
  MTL::ComputeCommandEncoder* get_command_encoder();

  Device& device_;
  bool exiting_{false};

  // Buffer that stores encoded commands.
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::CommandBuffer> buffer_;
  int buffer_ops_{0};
  size_t buffer_sizes_{0};

  // The residency set and how many of its sets this queue has attached.
  ResidencySets& residency_sets_;
  uint64_t sets_attached_{0};

  // The events hooked to current command buffer.
  std::vector<Event> wait_events_;
  std::vector<std::tuple<Event, uint64_t>> signal_events_;

  // Error from previous commited command buffer.
  Error error_;

  // Encoder for issuing GPU commands.
  // The members are used within a single ComputeCommandEncoder and will be
  // reset after calling end_encoding().
  NS::SharedPtr<MTL::ComputeCommandEncoder> encoder_;
  NS::SharedPtr<MTL::Fence> fence_;
  bool needs_barrier_{false};
  bool concurrent_{false};
  std::vector<array> temporaries_;
  // Buffers the current command buffer's completion handler releases.
  std::vector<std::shared_ptr<array::Data>> retained_;
  PointerSet prev_inputs_;
  PointerSet prev_outputs_;
  PointerSet next_inputs_;
  PointerSet next_outputs_;
  PointerSet concurrent_outputs_;
  PointerSet all_inputs_;
  PointerSet all_outputs_;

  // A map of prior command encoder outputs to their corresponding fence.
  std::unordered_map<const void*, NS::SharedPtr<MTL::Fence>> prev_ce_outputs_;
  std::mutex outputs_mtx_;
};

class MLX_API Device {
 public:
  Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device();

  MTL::Device* mtl_device() {
    return device_.get();
  };

  const std::string& get_architecture() const {
    return arch_;
  }
  int get_architecture_gen() const {
    return arch_gen_;
  }
  // True on an Apple6 (A13 / G12) GPU, which cannot build kernels holding a
  // SIMD-group matrix multiply-accumulate (see gpu_family.h), or when
  // MLX_FORCE_GPU_FAMILY=apple6 selects that route on any GPU. Fixed at init.
  bool is_apple6() const {
    return apple6_;
  }
  // Throws UnsupportedGPUFamilyError on an Apple6 GPU. Called by every
  // dispatch that is about to build an MMA kernel; `what` names the operation.
  void require_mma(const std::string& what) const;
  std::tuple<int, int> get_max_ops_mb_per_buffer() const {
    return std::make_tuple(max_ops_per_buffer_, max_mb_per_buffer_);
  }

  MTL::Library* get_library(
      const std::string& name,
      const std::string& path = "");

  MTL::Library* get_library(
      const std::string& name,
      const CompileOptions& compile_options,
      const std::function<std::string(void)>& builder);

  MTL::Library* get_library(
      const std::string& name,
      const std::function<std::string(void)>& builder) {
    return get_library(name, {}, builder);
  }

  void clear_library(const std::string& name);

  // The kernel `name` of the JIT library of the same name, when both are
  // built already, else nullptr: get_library() and get_kernel() without the
  // source builder, for a caller whose builder arguments cost something to
  // make on every call (a template definition string). Never compiles.
  MTL::ComputePipelineState* cached_kernel(const std::string& name);

  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  ResidencySets& residency_sets() {
    return residency_sets_;
  }

 private:
  NS::SharedPtr<MTL::Library> build_library_(
      const std::string& source_string,
      const CompileOptions& compile_options = {});

  NS::SharedPtr<MTL::Function> get_function_(
      const std::string& name,
      MTL::Library* mtl_lib);
  NS::SharedPtr<MTL::Function> get_function_(
      const std::string& name,
      const std::string& specialized_name,
      const MTLFCList& func_consts,
      MTL::Library* mtl_lib);

  NS::SharedPtr<MTL::LinkedFunctions> get_linked_functions_(
      const std::vector<MTL::Function*>& funcs);

  NS::SharedPtr<MTL::ComputePipelineState> get_kernel_(
      const std::string& name,
      const MTL::Function* mtl_function);
  NS::SharedPtr<MTL::ComputePipelineState> get_kernel_(
      const std::string& name,
      const MTL::Function* mtl_function,
      const MTL::LinkedFunctions* linked_functions);

  MTL::ComputePipelineState* get_kernel_(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name,
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  NS::SharedPtr<MTL::Device> device_;
  ResidencySets residency_sets_;

  std::shared_mutex kernel_mtx_;
  std::shared_mutex library_mtx_;
  std::unordered_map<std::string, NS::SharedPtr<MTL::Library>> library_map_;
  NS::SharedPtr<MTL::Library> default_library_;
  std::unordered_map<
      MTL::Library*,
      std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>>>
      library_kernels_;
  std::string arch_;
  int arch_gen_;
  bool apple6_{false};
  bool log_kernel_load_{false};
  int max_ops_per_buffer_;
  int max_mb_per_buffer_;
};

MLX_API Device& device(mlx::core::Device);
MLX_API CommandEncoder& get_command_encoder(Stream s);

std::unordered_map<int, CommandEncoder>& get_command_encoders();
std::unordered_map<int, CommandEncoder>& get_global_command_encoders();
NS::SharedPtr<NS::AutoreleasePool> new_scoped_memory_pool();

// An autorelease pool for the enclosing scope, as new_scoped_memory_pool()
// gives, through the Objective-C runtime's own push and pop (what an
// @autoreleasepool block compiles to) instead of an NSAutoreleasePool object.
// For a scope entered once per operation.
class ScopedAutoreleasePool {
 public:
  ScopedAutoreleasePool();
  ~ScopedAutoreleasePool();
  ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
  ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;

 private:
  void* context_;
};

bool is_nax_available();

// The NAX decision is_nax_available() caches: macOS/iOS 26.2+, not disabled by
// MLX_DISABLE_NAX (numen-tech/gemma4-qat#1085), and MLX_METAL_NAX's answer:
// forced 0 is off, forced 1 is architecture gen >= 17, anything else is
// architecture gen >= 18 (numen-tech/gemma4-qat#312). No value reaches a GPU
// below gen 17 or an OS without NAX. Pure, for tests.
bool nax_gate(
    bool os_supports_nax,
    int architecture_gen,
    bool disabled,
    int forced = -1);

// Bumped when the NAX switches change. A binding reads it to tell which ones a
// core carries.
// 1: MLX_DISABLE_NAX=1 turns every NAX route off (numen-tech/gemma4-qat#1085).
// 2: also MLX_METAL_NAX=0|1 (nax_gate) and the kernel trace below
//    (numen-tech/gemma4-qat#312).
constexpr int kNaxDisableEnvVersion = 2;

// Bumped when the split-K quantized matmul's tensor-unit (NAX) route changes.
// A binding reads it to tell which one a core carries.
// 1: on a GPU with NAX, an affine 2/4/8-bit split-K qmm of group size
//    32/64/128 takes the NAX body of affine_qmm_t_splitk for FP16 input (FP32
//    under MLX_ENABLE_TF32), and MLX_DISABLE_QMM_SPLITK_NAX=1 turns it off
//    (numen-tech/gemma4-qat#315). A GPU without NAX never compiles the body.
// 2: an FP16 split-K qmm of more than 16 rows falls through to the NAX qmm;
//    MLX_DISABLE_QMM_SPLITK_FALLTHROUGH=1 turns it off.
constexpr int kQmmSplitkNaxVersion = 2;

// Bumped when nonresident_array (metal.h) changes. A binding reads it to tell
// whether a core carries it.
// 1: nonresident_array makes a no-copy array whose buffer the allocator keeps
//    out of the residency sets, so raising the wired limit never wires it
//    (numen-tech/gemma4-qat#1228).
constexpr int kNonresidentArrayVersion = 1;

// Bumped when the affine qmv_mma route (quantized.cpp use_qmv_mma) changes. A
// binding reads it to tell whether a core carries it.
// 1: MLX_QMV_MMA=1 (never cached, off by default) routes an affine 4/8-bit
//    transposed quantized matmul of 4-16 rows (3-16 below gen 15) with
//    K % 128 == 0 to ml-explore/mlx#4787's affine_qmv_mma on a GPU without NAX
//    (numen-tech/gemma4-qat#1701).
// 2: set_qmv_mma(true) (metal.h) turns it on as MLX_QMV_MMA=1 does, without
//    touching the environment; qmv_mma_device() says whether the GPU can take
//    it. The environment is read only by a call that passes every shape test.
constexpr int kQmvMmaVersion = 2;

// Bumped when the head-dim-512 prefill route (scaled_dot_product_attention.cpp
// set_sdpa_d512_prefill) changes. A binding reads it to tell whether a core
// carries it.
// 1: set_sdpa_d512_prefill(true) (metal.h, off by default) lets a causal
//    head-dim-512 call with no array mask, no sinks and no logsumexp take the
//    fused d512 paths from 9 query rows instead of 1,024: the blocked path
//    (sdpa_full_self_attention_blocked) on a GPU without NAX, the NAX d512
//    kernel on a NAX GPU (whose query-block floor it also lifts). The blocked
//    path's score buffer is min(256, qL) rows. Off, every call routes as before
//    (numen-tech/gemma4-qat#1972).
// 2: on a NAX GPU too the route takes the blocked path, never the NAX d512
//    kernel, at any row count from 9 (the NAX kernel was slower than unfused
//    at 512-row chunks and moved the logits by up to 0.38; the blocked path
//    matched the measured models' logits bit for bit, and an op-level call
//    within an fp16 ulp or two). The decision is
//    recorded on the primitive when the op is built. Apple6 never takes it.
//    Off, every call routes as upstream does, the NAX d512 kernel included.
constexpr int kSdpaD512PrefillVersion = 2;

// Bumped when the implied-bias (0-d factor) gather kernels change. A binding
// reads it to tell whether a core carries them.
// 1: gather_qmm keeps a 0-d implied-bias factor for a transposed product of
//    one row per matrix on the GPU with unpromoted scales at 1/2/4/8 bits; the
//    affine gather_qmv, gather_qmv_fast, gather_qmm_rhs and
//    gather_qmm_rhs_nax kernels form the bias from it ("_ib" names). Every
//    other gather_qmm call materializes the bias as before
//    (numen-tech/gemma4-qat#1833).
constexpr int kGatherImpliedBiasVersion = 1;

// Bumped when the quantized-matmul row-stride route (quantized.cpp
// use_row_stride) changes. A binding reads it to tell whether a core carries
// it.
// 1: under set_quantized_row_stride(true) (metal.h) or MLX_QMM_ROW_STRIDE=1,
//    an affine 4/8-bit quantized_matmul with an explicit bias reads w, scales
//    and biases whose rows are a row stride apart in place ("_rs" kernels:
//    qmv, qmv_fast, qmv_wide, qmv_wide_rr, qmm_t, qmm_t_nax, qvm, qvm_split_k,
//    qmm_n, qmm_n_nax) instead of copying them. Off by default; every other
//    call, and qmv_quad, qmv_mma, the split-K qmm and Apple6, copy as before
//    (numen-tech/gemma4-qat#1973).
constexpr int kQuantizedRowStrideVersion = 1;

// Call before each host wait on GPU work.
void count_host_wait();

} // namespace mlx::core::metal
