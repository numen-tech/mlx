// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <Metal/Metal.hpp>
#include <functional>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

#include "mlx/array.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/metal/gpu_family.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/device.h"

namespace mlx::core::metal {

using MTLFCList =
    std::vector<std::tuple<const void*, MTL::DataType, NS::UInteger>>;

class Device;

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
      enc.prev_outputs_.insert(
          enc.concurrent_outputs_.begin(), enc.concurrent_outputs_.end());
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
#ifndef NDEBUG
  void verify_graph(
      const char* primitive_name,
      const std::vector<array>& inputs,
      const std::vector<array>& outputs);
#endif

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
  std::unordered_set<MTL::Resource*> prev_inputs_;
  std::unordered_set<MTL::Resource*> prev_outputs_;
  std::unordered_set<MTL::Resource*> next_inputs_;
  std::unordered_set<MTL::Resource*> next_outputs_;
  std::unordered_set<MTL::Resource*> concurrent_outputs_;
  std::unordered_set<const void*> all_inputs_;
  std::unordered_set<const void*> all_outputs_;
#ifndef NDEBUG
  std::vector<void*> registered_data_ptrs_;
#endif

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
  std::tuple<int, int> get_default_max_ops_mb_per_buffer() const {
    return std::make_tuple(max_ops_per_buffer_, max_mb_per_buffer_);
  }

  MTL::Library* get_library(
      const std::string& name,
      const std::string& path = "");

  MTL::Library* get_library(
      const std::string& name,
      const fast::CompileOptions& compile_options,
      const std::function<std::string(void)>& builder);

  MTL::Library* get_library(
      const std::string& name,
      const std::function<std::string(void)>& builder) {
    return get_library(name, {}, builder);
  }

  void clear_library(const std::string& name);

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
      const fast::CompileOptions& compile_options = {});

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

// Number of GPU cores, or 0 when it is not known.
int gpu_core_count();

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
// 3: the kernel is upstream's v0.32.5 one (the same bits at 4 and 8 bits).
//    MLX_QMV_MMA=2, with the flag off, takes upstream's whole v0.32.5 rule in
//    place of the rule above: affine at 2 to 8 bits (not 7) and the fp modes,
//    qmv_mma without NAX and qmv_nax with it (ml-explore/mlx#4712, #4781,
//    #4827, #4860, #4890). The flag and MLX_QMV_MMA=1 route as at version 2
//    (numen-tech/gemma4-qat#1696).
constexpr int kQmvMmaVersion = 3;

// Bumped when the set of upstream routes the fork carries off by default
// changes. Each one sends a call the fork routes today to another kernel,
// which moves the result's low bits; each is read from the environment on
// every call that passes the route's shape tests, never cached. A binding
// reads it to tell which switches a core carries.
// 1: (v0.32.5 sync, numen-tech/gemma4-qat#1696)
//    MLX_QMV_MMA=2: upstream's qmv_mma / qmv_nax rule (kQmvMmaVersion 3).
//    MLX_QMM_NAX_STAGED=1: ml-explore/mlx#4682 and #4781's NAX qmm routes: the
//    staged qmm_t_nax kernel, the NAX split-K kernel with K partitions from
//    the GPU core count (ahead of the fork's split-K NAX body and
//    fall-through), and the NAX qmm for 8 or more rows under the qmv batch
//    limit.
//    MLX_SDPA_SPLIT=1: ml-explore/mlx#4723's sdpa_split kernels for a query of
//    up to 8 tokens whose heads stack to 33 to 128 rows per KV head.
//    Not switched, taken as upstream has them: the fp4 loader of
//    ml-explore/mlx#4709. Not taken: the 8-vector affine qmv_wide tile of
//    ml-explore/mlx#4728 (bitwise equal, slower at 8 rows).
// 2: MLX_SDPA_NAX_FUSED=1: ml-explore/mlx#4893's two fused attention rules on
//    NAX GPUs. Head dim 256 in half precision, with a causal or an array mask
//    and batch x heads of at least 8, takes the d-split kernel from 512 query
//    rows (was 1,024). Head dim 512 with an array mask, from 1,024 rows and
//    1,024 query blocks (batch x heads x rows / 32), takes its fused kernel
//    (was causal only). Off by default: the first changes a Gemma 4 E2B greedy
//    output on the M5 iPad (numen-tech/gemma4-qat#2961). GPU generation 19
//    (the iPhone 18 series) keeps today's routes with it on, until #1102 is
//    explained. Read when the op is built (a compiled graph keeps the decision
//    its trace made).
constexpr int kUpstreamRoutesVersion = 2;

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

// Bumped when the row-tile switch of the NAX sorted gather (quantized.cpp
// gather_qmm_tile64_min_rows) changes. A binding reads it to tell whether a
// core carries it.
// 1: MLX_GATHER_QMM_TILE64_MIN_ROWS=<n>, a whole number from 1 to 65536 read
//    on every call, makes gather_qmm_rhs_nax take its 64-row tile from n rows
//    per expert (M / E) instead of from 64. The bits do not depend on the
//    tile. Unset, nothing changes (numen-tech/gemma4-qat#2434).
constexpr int kGatherQmmTile64MinRowsVersion = 1;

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

// Bumped when the one-pack gather_qmv route (quantized.cpp gather_qmv,
// qmv_gather_p1_enabled) changes. A binding reads it to tell whether a core
// carries the route.
// 1: under set_qmv_gather_p1(true) (metal.h) or MLX_QMV_GATHER_P1=1, an fp
//    gather_qmv whose K misses the fast kernel's alignment and whose output
//    size is a multiple of 8 runs fp_gather_qmv_p1, bit-identical to
//    fp_gather_qmv (numen-tech/gemma4-qat#2311).
constexpr int kQmvGatherP1Version = 1;

// Call before each host wait on GPU work.
void count_host_wait();

} // namespace mlx::core::metal
