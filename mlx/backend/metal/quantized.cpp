// Copyright © 2023-2026 Apple Inc.

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "mlx/backend/common/broadcasting.h"
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/common/quantized.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/binary.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/backend/metal/reduce.h"
#include "mlx/backend/metal/unary.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

template <typename... Args>
auto get_quantized_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    const std::string& func,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  std::string template_def;
  // "affine" -> affine_<func>; "affine_sym" (bias-free) -> affine_sym_<func>;
  // other modes use the fp kernels.
  std::string fname =
      (mode.rfind("affine", 0) == 0) ? (mode + "_" + func) : ("fp_" + func);
  template_def = get_template_definition(
      name, fname, type, group_size, bits, std::forward<Args>(args)...);
  return get_quantized_kernel(d, name, template_def, mode);
}

// The split-K qmm kernel; a `_nax_true` one through its own JIT source
// (get_quantized_splitk_nax_kernel), which only a NAX GPU ever compiles.
template <typename... Args>
auto get_qmm_splitk_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    bool use_nax,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  if (!use_nax) {
    return get_quantized_kernel_wrapped(
        d,
        name,
        "qmm_t_splitk",
        mode,
        type,
        group_size,
        bits,
        std::forward<Args>(args)...);
  }
  auto template_def = get_template_definition(
      name,
      "affine_qmm_t_splitk",
      type,
      group_size,
      bits,
      std::forward<Args>(args)...);
  return get_quantized_splitk_nax_kernel(d, name, template_def);
}

template <typename... Args>
auto get_qmm_nax_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    const std::string& func,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  std::string template_def;
  std::string fname = ((mode == "affine") ? "affine_" : "fp_") + func;
  template_def = get_template_definition(
      name, fname, type, group_size, bits, std::forward<Args>(args)...);
  return get_qmm_nax_kernel(d, name, template_def, mode);
}

// Implied-bias kernels have an "_ib" name suffix and a trailing `implied_bias`
// template arg. Only pass that arg on the implied branch.

inline array
ensure_row_contiguous(const array& x, metal::Device& d, const Stream& s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

inline array ensure_row_contiguous_matrix(
    const array& x,
    metal::Device& d,
    const Stream& s) {
  if (x.flags().row_contiguous) {
    return x;
  }
  if (x.ndim() == 0) {
    // A 0-d array (an implied-bias factor) is trivially contiguous.
    return x;
  }
  if (x.ndim() < 2) {
    if (x.strides()[0] == 1) {
      return x;
    }
  } else {
    auto stride_0 = x.strides()[x.ndim() - 2];
    auto stride_1 = x.strides()[x.ndim() - 1];
    if (stride_0 == x.shape(-1) && stride_1 == 1) {
      return x;
    }
  }
  array x_copy = contiguous_copy_gpu(x, s);
  metal::get_command_encoder(s).add_temporary(x_copy);
  return x_copy;
}

// A route without a row-stride twin reached with uncopied views would read the
// wrong rows: use_row_stride and the dispatch disagree (gemma4-qat#1973).
inline void require_packed_rows(bool row_stride, const char* route) {
  if (row_stride) {
    throw std::logic_error(
        std::string("[QuantizedMatmul] ") + route +
        " has no row-stride kernel.");
  }
}

// The most rows (input vectors) an Apple6 GPU takes in one quantized matmul
// through the vector kernels (gemma4-qat#703). Matmuls the SIMT GEMM takes
// (qgemm_simt_ok, gemma4-qat#991) have no row limit.
constexpr int kApple6MaxRows = 8;

// Split-K NAX (gemma4-qat#315): an affine split-K qmm takes the tensor-unit
// body of affine_qmm_t_splitk (`_nax_true`) on a GPU with NAX, at 2/4/8 bits
// and group size 32/64/128, for FP16 input, or FP32 under MLX_ENABLE_TF32. The
// body runs the threadgroups of at most 16 rows (32 for FP32); wider tiles of
// the same kernel take the SIMD body. bf16 and the other widths keep the SIMD
// kernel (`_nax_false`). MLX_DISABLE_QMM_SPLITK_NAX=1 turns it off, back to
// the SIMD kernel everywhere; it is read on every call (no caching) so one
// process can A/B both routes. Version: kQmmSplitkNaxVersion (device.h).
inline bool qmm_splitk_nax_disabled() {
  const char* v = std::getenv("MLX_DISABLE_QMM_SPLITK_NAX");
  return v != nullptr && std::string(v) == "1";
}

inline bool use_qmm_splitk_nax(int bits, int group_size, Dtype dtype) {
  return (bits == 2 || bits == 4 || bits == 8) &&
      (group_size == 32 || group_size == 64 || group_size == 128) &&
      (dtype == float16 || (dtype == float32 && env::enable_tf32())) &&
      metal::is_nax_available() && !qmm_splitk_nax_disabled();
}

// An FP16 split-K qmm of more than 16 rows with K % 64 == 0 goes to the NAX
// qmm. MLX_DISABLE_QMM_SPLITK_FALLTHROUGH=1 (read on every call) turns it off.
inline bool qmm_splitk_fallthrough_disabled() {
  const char* v = std::getenv("MLX_DISABLE_QMM_SPLITK_FALLTHROUGH");
  return v != nullptr && std::string(v) == "1";
}

inline bool
use_qmm_splitk_fallthrough(bool use_nax, Dtype dtype, int M, int K) {
  return use_nax && dtype == float16 && M > 16 && K % 64 == 0 &&
      !qmm_splitk_fallthrough_disabled();
}

// 64 x 64 affine qmm tiles on a GPU without NAX (ml-explore/mlx#4826), on
// only under MLX_QMM_TILE64=1 (read on every call). The occupancy rule is
// upstream's fp4 tile choice (ml-explore/mlx#4709).
inline bool qmm_tile64_enabled() {
  const char* v = std::getenv("MLX_QMM_TILE64");
  return v != nullptr && std::string(v) == "1";
}

inline bool use_qmm_tile64(
    metal::Device& d,
    const std::string& mode,
    bool transpose,
    bool has_global_scale,
    int bits,
    int B,
    int M,
    int N) {
  if (!transpose || mode != "affine" || has_global_scale || B != 1 ||
      !(bits == 4 || bits == 8) || M < (bits == 4 ? 512 : 2048) ||
      metal::is_nax_available()) {
    return false;
  }
  bool ultra = d.get_architecture().back() == 'd';
  bool pad_free = (ceildiv(M, 32) % 2) == 0;
  bool pad_ok = M > ((d.get_architecture_gen() < 15 && !ultra) ? 256 : 2048);
  size_t tgs_64 = ceildiv(N, 64) * ceildiv(M, 64);
  size_t min_tgs_64 = ultra ? 1024 : 160;
  return (pad_free || pad_ok) && tgs_64 >= min_tgs_64 && qmm_tile64_enabled();
}

// Upstream routes carried off by default (numen-tech/gemma4-qat#1696): each one
// sends a call the fork routes today to another kernel, which moves the
// result's low bits. MLX_QMM_NAX_STAGED=1 takes ml-explore/mlx#4682 and
// #4781's NAX qmm routes: the staged qmm_t_nax geometry (WN = 1), the NAX
// split-K kernel (qmm_t_nax_splitk, its K partitions from the GPU core count)
// ahead of the fork's split-K NAX body and fall-through, and the NAX qmm for 8
// or more rows below the qmv batch limit. Read on every call that passes the
// route's shape tests (no caching). Version: kUpstreamRoutesVersion (device.h).
inline bool qmm_nax_staged_enabled() {
  const char* v = std::getenv("MLX_QMM_NAX_STAGED");
  return v != nullptr && std::strcmp(v, "1") == 0;
}

inline int get_qmv_batch_limit(int D, int O, metal::Device& d) {
  auto arch_size = d.get_architecture().back();
  auto arch_gen = d.get_architecture_gen();
  if (arch_gen >= 17 && arch_size != 'd') {
    if (D <= 2048 && O <= 2048) {
      return 33;
    } else if (D <= 4096 && O <= 4096) {
      return 25;
    } else {
      return 13;
    }
  } else if (arch_gen >= 15 && arch_size != 'd') {
    if (D <= 2048 && O <= 2048) {
      return 13;
    } else if (D <= 4096 && O <= 4096) {
      return 15;
    } else {
      return 13;
    }
  } else if (arch_gen >= 13) {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 14;
        } else if (D <= 4096 && O <= 4096) {
          return 10;
        } else {
          return (arch_gen == 13 && arch_size == 's') ? 7 : 6;
        }
    }
  } else {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 18;
        } else if (D <= 4096 && O <= 4096) {
          return 12;
        } else {
          return 10;
        }
    }
  }
}

// K alignment for qmv_fast_impl; the block must match the kernel. Affine
// 1/4-bit takes half a block (measured), the rest a whole block.
inline int qmv_fast_k_alignment(int bits, const std::string& mode) {
  int block = get_pack_factor(bits, 32) * (bits <= 2 ? 1 : 2) * 32;
  bool affine = mode == "affine" || mode == "affine_sym";
  return (affine && (bits == 1 || bits == 4)) ? block / 2 : block;
}

inline int add_strides_and_shapes(
    CommandEncoder& compute_encoder,
    bool skip,
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int offset) {
  if (skip) {
    return offset;
  }

  // TODO: Collapse batch dimensions

  int x_batch_ndims = x.ndim() - 2;
  int w_batch_ndims = w.ndim() - 2;
  compute_encoder.set_bytes(x_batch_ndims, offset++);
  compute_encoder.set_vector_bytes(x.shape(), offset++);
  compute_encoder.set_vector_bytes(x.strides(), offset++);
  compute_encoder.set_bytes(w_batch_ndims, offset++);
  compute_encoder.set_vector_bytes(w.shape(), offset++);
  compute_encoder.set_vector_bytes(w.strides(), offset++);
  compute_encoder.set_vector_bytes(scales.strides(), offset++);
  if (biases) {
    if (biases->ndim() == 0) {
      // Implied-bias factor: zero strides so the batch offset computed by
      // adjust_matrix_offsets leaves the pointer on the single factor.
      Strides b_strides(std::max(w_batch_ndims, 1), 0);
      compute_encoder.set_vector_bytes(b_strides, offset++);
    } else {
      compute_encoder.set_vector_bytes(biases->strides(), offset++);
    }
  }

  return offset;
}

inline int add_gather_strides_and_shapes(
    CommandEncoder& compute_encoder,
    const array& lhs_indices,
    const array& rhs_indices,
    int offset) {
  auto [shape, strides] = collapse_contiguous_dims(
      lhs_indices.shape(), {lhs_indices.strides(), rhs_indices.strides()});
  int ndims = shape.size();

  compute_encoder.set_bytes(ndims, offset++);
  compute_encoder.set_vector_bytes(shape, offset++);
  compute_encoder.set_vector_bytes(strides[0], offset++);
  compute_encoder.set_vector_bytes(strides[1], offset++);

  return offset;
}

auto get_quantize_kernel_dims(
    MTL::ComputePipelineState* kernel,
    const array& w,
    const array& out,
    int group_size,
    int bits,
    bool dequantize = false) {
  // Treat uint32 as uint8 in kernel
  constexpr int uint8_per_uint32 = 4;
  constexpr int simd_size = 32;
  int packs_per_int = (bits == 3 || bits == 5) ? 8 : bits == 6 ? 4 : 8 / bits;
  int per_thread =
      dequantize ? packs_per_int : std::max(group_size / simd_size, 1);
  size_t nthreads =
      dequantize ? out.size() / packs_per_int : w.size() / per_thread;

  NS::UInteger thread_group_size = kernel->maxTotalThreadsPerThreadgroup();
  if (thread_group_size > nthreads) {
    thread_group_size = nthreads;
  }
  auto group_dims = MTL::Size(thread_group_size, 1, 1);
  bool use_2d = nthreads > UINT_MAX;
  auto grid_shape = w.shape();
  if (dequantize) {
    grid_shape.back() *= uint8_per_uint32;
  } else {
    grid_shape.back() /= per_thread;
  }
  MTL::Size grid_dims = use_2d ? get_2d_grid_dims(grid_shape, w.strides())
                               : MTL::Size(nthreads, 1, 1);
  return std::make_tuple(grid_dims, group_dims);
}

void quantize_impl(
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    QuantizationMode mode,
    int group_size,
    int bits,
    bool dequantize,
    Stream s) {
  auto& w_pre = inputs[0];
  auto& out = outputs[0];
  if (w_pre.size() == 0) {
    return;
  }

  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  bool has_biases = (mode == QuantizationMode::Affine);
  bool has_global_scale = !has_biases && (inputs.size() > (1 + dequantize));

  auto w = ensure_row_contiguous(w_pre, d, s);
  if (dequantize) {
    auto scales = ensure_row_contiguous(inputs[1], d, s);
    if (has_biases) {
      auto biases = ensure_row_contiguous(inputs[2], d, s);
      compute_encoder.set_input_array(biases, 2);
    } else if (has_global_scale) {
      compute_encoder.set_input_array(inputs[2], 2);
    }
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_input_array(scales, 1);
    compute_encoder.set_output_array(out, 3);
  } else {
    auto& scales = outputs[1];
    if (has_biases) {
      auto& biases = outputs[2];
      compute_encoder.set_output_array(biases, 3);
    } else if (has_global_scale) {
      compute_encoder.set_input_array(inputs[1], 3);
    }
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_output_array(out, 1);
    compute_encoder.set_output_array(scales, 2);
  }

  auto type_string = dequantize ? get_type_string(out.dtype())
                                : get_type_string(w_pre.dtype());
  auto mode_string = quantization_mode_to_string(mode);
  bool implied_bias = dequantize && has_biases && is_implied_bias(inputs[2]);
  std::string kname;
  concatenate(
      kname,
      mode_string + (dequantize ? "_dequantize" : "_quantize"),
      "_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      has_global_scale ? "_hgs_1" : "_hgs_0");
  if (implied_bias) {
    kname += "_ib";
  }
  auto kernel = implied_bias ? get_quantized_kernel_wrapped(
                                   d,
                                   kname,
                                   "dequantize",
                                   mode_string,
                                   type_string,
                                   group_size,
                                   bits,
                                   has_global_scale,
                                   true)
                             : get_quantized_kernel_wrapped(
                                   d,
                                   kname,
                                   dequantize ? "dequantize" : "quantize",
                                   mode_string,
                                   type_string,
                                   group_size,
                                   bits,
                                   has_global_scale);

  auto [grid_dims, group_dims] =
      get_quantize_kernel_dims(kernel, w, out, group_size, bits, dequantize);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

auto quantize_input(
    const array& w,
    const std::optional<array>& global_scale,
    QuantizationMode mode,
    int group_size,
    int bits,
    metal::Device& d,
    Stream s) {
  auto wq_shape = w.shape();
  wq_shape.back() = w.shape(-1) * bits / 32;
  auto scales_shape = w.shape();
  scales_shape.back() = w.shape(-1) / group_size;

  std::vector<array> inputs{w};
  if (global_scale) {
    inputs.push_back(*global_scale);
  }
  std::vector<array> outputs{
      array(wq_shape, uint32, nullptr, {}),
      array(scales_shape, uint8, nullptr, {})};
  auto& compute_encoder = metal::get_command_encoder(s);
  for (auto& out : outputs) {
    out.set_data(allocator::malloc(out.nbytes()));
    compute_encoder.add_temporary(out);
  }
  quantize_impl(inputs, outputs, mode, group_size, bits, false, s);
  return std::make_tuple(outputs[0], outputs[1]);
}

void fp_quantize_dequantize(
    const array& in,
    const std::optional<array>& global_scale,
    array& out,
    const std::string& mode,
    int group_size,
    int bits,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);

  auto w = ensure_row_contiguous(in, d, s);
  compute_encoder.set_input_array(w, 0);
  if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 1);
  }
  compute_encoder.set_output_array(out, 2);
  auto type_string = get_type_string(in.dtype());
  std::string kname;
  concatenate(
      kname,
      mode + "_quantize_dequantize_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "quantize_dequantize",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());

  auto [grid_dims, group_dims] =
      get_quantize_kernel_dims(kernel, w, out, group_size, bits);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

array quantize_dequantize_input(
    const array& x_pre,
    const std::optional<array>& global_scale,
    const std::string& mode,
    int group_size,
    int bits,
    metal::Device& d,
    Stream s) {
  bool donate_x = x_pre.is_donatable();
  array x = ensure_row_contiguous(x_pre, d, s);
  // If x is a copy it should be donatable
  donate_x |= x.is_donatable();
  auto xhat =
      donate_x ? x : array(allocator::malloc(x.nbytes()), x.shape(), x.dtype());
  if (!donate_x) {
    metal::get_command_encoder(s).add_temporary(xhat);
  }
  fp_quantize_dequantize(x, global_scale, xhat, mode, group_size, bits, d, s);
  return xhat;
}

} // namespace

void qmv_quad(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int quads_per_simd = 8;
  constexpr int results_per_quadgroup = 8;
  int bn = quads_per_simd * results_per_quadgroup;
  int simdgroup_size = 32;
  MTL::Size group_dims(simdgroup_size, 1, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());

  concatenate(
      kname,
      mode + "_qmv_quad_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_d_",
      K,
      B > 1 ? "_batch_1" : "_batch_0",
      is_implied_bias(biases) ? "_ib" : "");
  auto kernel = is_implied_bias(biases) ? get_quantized_kernel_wrapped(
                                              d,
                                              kname,
                                              "qmv_quad",
                                              mode,
                                              type_string,
                                              group_size,
                                              bits,
                                              K,
                                              B > 1,
                                              true)
                                        : get_quantized_kernel_wrapped(
                                              d,
                                              kname,
                                              "qmv_quad",
                                              mode,
                                              type_string,
                                              group_size,
                                              bits,
                                              K,
                                              B > 1);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  int B = out.size() / M / N;

  int bn = 8;
  int bk = 32;

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  bool fast = (K % qmv_fast_k_alignment(bits, mode) == 0);
  bool partial_rows = fast && (N % bn != 0);
  // A narrower output tile reduces register pressure for large
  // floating-point quantized matrix-vector products on M5 Max GPUs.
  bool use_narrow_qmv = fast && N >= 4096 && d.get_architecture_gen() == 17 &&
      d.get_architecture().back() == 's' && mode == "nvfp4";
  int results_per_simdgroup = use_narrow_qmv ? 2 : 4;
  bn = 2 * results_per_simdgroup;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  concatenate(
      kname,
      mode + (fast ? "_qmv_fast_" : "_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      B > 1 ? "_batch_1" : "_batch_0",
      partial_rows ? "_pr_1" : "_pr_0",
      "_r_",
      results_per_simdgroup,
      is_implied_bias(biases) ? "_ib" : "",
      row_stride ? "_rs" : "");
  auto kernel = is_implied_bias(biases) ? get_quantized_kernel_wrapped(
                                              d,
                                              kname,
                                              (fast ? "qmv_fast" : "qmv"),
                                              mode,
                                              type_string,
                                              group_size,
                                              bits,
                                              global_scale.has_value(),
                                              B > 1,
                                              partial_rows,
                                              results_per_simdgroup,
                                              true)
      : row_stride ? get_quantized_kernel_wrapped(
                         d,
                         kname,
                         (fast ? "qmv_fast" : "qmv"),
                         mode,
                         type_string,
                         group_size,
                         bits,
                         /* has_global_scale = */ false,
                         B > 1,
                         partial_rows,
                         results_per_simdgroup,
                         /* implied_bias = */ false,
                         true)
                   : get_quantized_kernel_wrapped(
                         d,
                         kname,
                         (fast ? "qmv_fast" : "qmv"),
                         mode,
                         type_string,
                         group_size,
                         bits,
                         global_scale.has_value(),
                         B > 1,
                         partial_rows,
                         results_per_simdgroup);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(
      compute_encoder, B <= 1 && !row_stride, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// affine qmv_wide beats qmv only on gen-15+, and not at 1-bit or at 2-bit with
// M < 3 (measured); fp gains on every gen. affine_sym has no qmv_wide kernel.
inline bool
use_qmv_wide(const std::string& mode, int bits, int M, metal::Device& d) {
  if (mode == "affine_sym") {
    return false;
  }
  if (mode != "affine") {
    return true;
  }
  if (bits == 1 || (bits == 2 && M < 3)) {
    return false;
  }
  // Apple6 (A13) has no matrix-matrix route at all (gpu_family.h), so its
  // small-M products always go through the vector kernels: qmv_wide streams
  // each weight group once per tile of input vectors instead of once per row.
  return d.get_architecture_gen() >= 15 || d.is_apple6();
}

// Row-reuse qmv_wide (gemma4-qat#313): affine_qmv_wide_rr splits K over all 32
// lanes in 8-value slices and reuses each lane's x slice across 4 output rows,
// on the same grid as affine_qmv_wide. A sub-choice inside qmv_wide() (after
// use_qmv_wide) for affine 2/4/8-bit with K % 256 == 0 on gens at or above the
// measured per-bits floor. MLX_DISABLE_QMV_WIDE_RR=1 forces affine_qmv_wide;
// it is read on every call (no caching) so one process can A/B both routes.
inline bool qmv_wide_rr_disabled() {
  const char* v = std::getenv("MLX_DISABLE_QMV_WIDE_RR");
  return v != nullptr && std::string(v) == "1";
}

// Minimum architecture gen per bits, indexed 2-bit, 4-bit, 8-bit. 99 = off.
// Measured on an M3 Max (gen 15), gemma4-qat#313 qmv-wide-rr-313.md: 2-bit and
// 8-bit win (rr/wide 0.75-0.85 at M = 4 and 8 on the larger shapes, 0.86-0.93
// at M = 3); 4-bit is off because the lm_head shape (K 1536, N 32768) loses
// 3-4% at M = 4 and 5 (rr/wide 1.037, 1.030 at 9 repeats) while its wins are
// small (12B 4-bit M = 3: 0.88).
constexpr int kQmvWideRRMinGen[3] = {15, 99, 15};

// The rr route always tiles M at <= 5 vectors (see qmv_wide()), so the choice
// does not depend on M.
inline bool use_qmv_wide_rr(
    const std::string& mode,
    int bits,
    int group_size,
    int K,
    metal::Device& d) {
  if (mode != "affine" || !(bits == 2 || bits == 4 || bits == 8) ||
      group_size % 8 != 0 || K % 256 != 0) {
    return false;
  }
  const int bits_index = bits == 2 ? 0 : (bits == 4 ? 1 : 2);
  return d.get_architecture_gen() >= kQmvWideRRMinGen[bits_index] &&
      !qmv_wide_rr_disabled();
}

// The qmv_mma switch: metal::set_qmv_mma (a host's per-load switch,
// numen-tech/gemma4-qat#1701) or MLX_QMV_MMA=1 (never cached). use_qmv_mma
// reads it only for a call that passes every shape test, never at decode's one
// row, and the flag first, so a host that sets it never reads the environment.
// MLX_QMV_MMA=2, with the flag off, takes upstream's whole rule as of v0.32.5
// instead (use_upstream_qmv_mma, numen-tech/gemma4-qat#1696).
// Version: kQmvMmaVersion (device.h).
static std::atomic<bool> qmv_mma_flag{false};

// 0: off. 1: the fork's rule (use_qmv_mma). 2: upstream's rule.
inline int qmv_mma_level() {
  if (qmv_mma_flag.load(std::memory_order_relaxed)) {
    return 1;
  }
  const char* v = std::getenv("MLX_QMV_MMA");
  if (v == nullptr) {
    return 0;
  }
  return std::strcmp(v, "1") == 0 ? 1 : (std::strcmp(v, "2") == 0 ? 2 : 0);
}

inline bool qmv_mma_enabled() {
  return qmv_mma_level() != 0;
}

// The one-pack gather_qmv switch (see set_qmv_gather_p1 in metal.h). The
// environment variable, when set, decides alone.
static std::atomic<bool> qmv_gather_p1_flag{false};

inline bool qmv_gather_p1_enabled() {
  if (const char* v = std::getenv("MLX_QMV_GATHER_P1")) {
    return std::strcmp(v, "1") == 0;
  }
  return qmv_gather_p1_flag.load(std::memory_order_relaxed);
}

// The GPU half of use_qmv_mma: no simdgroup matrices on Apple6, an Ultra keeps
// the vector kernels, and qmv_nax (the NAX half of ml-explore/mlx#4712) is not
// carried.
inline bool qmv_mma_gpu(metal::Device& d) {
  return !d.is_apple6() && d.get_architecture().back() != 'd' &&
      !metal::is_nax_available();
}

// Dispatches qmv_wide (fp modes -> fp_qmv_wide, affine -> affine_qmv_wide):
// vecs_per_tg input vectors streamed and reused per weight group.
void qmv_wide(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  // vecs_per_tg is the per-threadgroup input-vector tile. Each tile re-reads
  // the weights, so use the fewest tiles, then the smallest tile that fills
  // them. ml-explore/mlx#4728's affine tile of 8 is not taken: bitwise equal,
  // and slower at 8 rows on the shapes measured (gemma4-qat#1701).
  int n_tiles = (M + 4) / 5; // ceil(M / 5); tile size caps at 5
  int vecs_per_tg = (M + n_tiles - 1) / n_tiles;
  const bool rr = use_qmv_wide_rr(mode, bits, group_size, K, d);
  // affine_qmv_wide runs M <= 7 as one tile. The row-reuse kernel keeps the
  // <= 5 tiles (M = 6 as 3 + 3, M = 7 as 4 + 3): a single rr tile of 6 or 7
  // vectors measured 1.1-3.0x slower than affine_qmv_wide (gemma4-qat#313).
  // On both routes a row's result does not depend on its tile, so one call is
  // bitwise equal to the same rows split into calls of the tile sizes.
  constexpr int max_affine_single_tile = 7;
  if (mode == "affine" && !rr && M <= max_affine_single_tile) {
    vecs_per_tg = M;
  }

  // k_lanes: lanes reducing K per output row (32/k_lanes rows per simdgroup).
  // The affine subchunk decode has enough ALU per weight load to favor more
  // rows per simdgroup (kl8); the fp modes' vectorized dot is balanced at 16.
  int k_lanes = mode == "affine" ? 8 : 16;
  constexpr int num_simdgroups = 2;
  int B = out.size() / M / N;
  bool batched = B > 1;
  // Output rows per threadgroup: (32 / k_lanes) per simdgroup x num_simdgroups.
  int rows_per_tg = (32 / k_lanes) * num_simdgroups;

  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      (M + vecs_per_tg - 1) / vecs_per_tg,
      (N + rows_per_tg - 1) / rows_per_tg,
      B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  const bool implied = is_implied_bias(biases);
  MTL::ComputePipelineState* kernel;
  if (rr) {
    // affine_qmv_wide_rr: fixed 8 rows per threadgroup (== k_lanes 8), so the
    // grid above applies unchanged; its name carries no _kl_ tag.
    concatenate(
        kname,
        "affine_qmv_wide_rr_",
        type_string,
        "_gs_",
        group_size,
        "_b_",
        bits,
        "_nv_",
        vecs_per_tg,
        batched ? "_batch_1" : "_batch_0",
        implied ? "_ib" : "",
        row_stride ? "_rs" : "");
    kernel = implied ? get_quantized_kernel_wrapped(
                           d,
                           kname,
                           "qmv_wide_rr",
                           mode,
                           type_string,
                           group_size,
                           bits,
                           vecs_per_tg,
                           batched,
                           true)
        : row_stride ? get_quantized_kernel_wrapped(
                           d,
                           kname,
                           "qmv_wide_rr",
                           mode,
                           type_string,
                           group_size,
                           bits,
                           vecs_per_tg,
                           batched,
                           /* implied_bias = */ false,
                           true)
                     : get_quantized_kernel_wrapped(
                           d,
                           kname,
                           "qmv_wide_rr",
                           mode,
                           type_string,
                           group_size,
                           bits,
                           vecs_per_tg,
                           batched);
  } else {
    concatenate(
        kname,
        mode + "_qmv_wide_",
        type_string,
        "_gs_",
        group_size,
        "_b_",
        bits,
        "_nv_",
        vecs_per_tg,
        "_kl_",
        k_lanes,
        batched ? "_batch_1" : "_batch_0",
        implied ? "_ib" : "",
        row_stride ? "_rs" : "");
    kernel = implied ? get_quantized_kernel_wrapped(
                           d,
                           kname,
                           "qmv_wide",
                           mode,
                           type_string,
                           group_size,
                           bits,
                           vecs_per_tg,
                           k_lanes,
                           batched,
                           true)
        : row_stride ? get_quantized_kernel_wrapped(
                           d,
                           kname,
                           "qmv_wide",
                           mode,
                           type_string,
                           group_size,
                           bits,
                           vecs_per_tg,
                           k_lanes,
                           batched,
                           /* implied_bias = */ false,
                           true)
                     : get_quantized_kernel_wrapped(
                           d,
                           kname,
                           "qmv_wide",
                           mode,
                           type_string,
                           group_size,
                           bits,
                           vecs_per_tg,
                           k_lanes,
                           batched);
  }

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(
      compute_encoder, !batched && !row_stride, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// Upstream's qmv_mma / qmv_nax shape rule as of v0.32.5 (ml-explore/mlx#4712,
// #4781, #4787, #4827, #4860, #4890): affine at 2 to 8 bits (not 7) and the fp
// modes, on a GPU with or without NAX. Never on Apple6.
inline bool upstream_qmv_mma_shape(
    const array& x,
    const array& w,
    const array& scales,
    QuantizationMode mode,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d) {
  if (d.is_apple6()) {
    return false;
  }
  bool nax = metal::is_nax_available();
  bool affine = mode == QuantizationMode::Affine;
  // affine_qmv_mma beats qmv from 3 rows on gen 13 and 14 GPUs (4 on their
  // Ultras) and qmv_wide from 4 rows on gen 15 and above. 4-bit
  // affine_qmv_nax from 4 rows; the other paths from 6.
  bool ultra = d.get_architecture().back() == 'd';
  int min_rows = 6;
  if (affine && !nax) {
    min_rows = (ultra || d.get_architecture_gen() >= 15) ? 4 : 3;
  } else if (affine && bits == 4) {
    min_rows = 4;
  }
  if ((M < min_rows) || (K % 128 != 0)) {
    return false;
  }
  // Require aligned vector load.
  if ((x.offset() % (8 * x.itemsize())) || (w.offset() % 16) ||
      (scales.offset() % 2)) {
    return false;
  }
  // Route for large K/N.
  if (affine) {
    if (nax) {
      // qmv_nax reads affine weights with 3 to 8 bits.
      return (bits >= 3 && bits != 7) &&
          (x.dtype() == float16 || x.dtype() == bfloat16) && (N >= 512) &&
          (K >= 1024) && (N % 32 == 0);
    } else { // non-nax
      // qmv_mma reads 2 to 8 bits (not 7).
      if (bits < 2 || bits == 7) {
        return false;
      }
      // On M3 Ultra and newer, as for fp, only for large layers.
      if (ultra && d.get_architecture_gen() >= 15) {
        return (N >= 4096) && (K >= 4096) && (N % 16 == 0);
      }
      // Affine pays off from a smaller N * K than fp, and from 2^20 on gen 15+
      // (M4).
      int nk_log2 = d.get_architecture_gen() >= 15 ? 20 : 21;
      return (N >= 512) && (K >= 512) &&
          (int64_t(N) * K >= (int64_t(1) << nk_log2)) && (N % 16 == 0);
    }
  } else { // fp quantization
    if (nax) {
      // Below 2048, nvfp4 with few rows is faster on qmv_wide, which runs for
      // M < 8 or M * N < 16384.
      bool nvfp4_wide = (mode == QuantizationMode::Nvfp4) &&
          (M < 8 || (M < 12 && M * N < 16384));
      int min_size = nvfp4_wide ? 2048 : 1024;
      return (env::enable_tf32() || x.dtype() != float32) && (N >= min_size) &&
          (K >= min_size) && (N % 32 == 0);
    } else { // non-nax
      if (d.get_architecture().back() == 'd') {
        return (N >= 4096) && (K >= 4096) && (N % 16 == 0);
      }
      return (N >= 512) && (K >= 512) &&
          (int64_t(N) * K >= (int64_t(1) << 22)) && (N % 16 == 0);
    }
  }
}

// Upstream's rule, taken only at qmv_mma_level() 2. The level is read last, so
// only a call the rule would take reads the environment.
inline bool use_upstream_qmv_mma(
    const array& x,
    const array& w,
    const array& scales,
    QuantizationMode mode,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d) {
  return upstream_qmv_mma_shape(x, w, scales, mode, group_size, bits, M, N, K, d) &&
      qmv_mma_level() == 2;
}

void qmv_mma(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  bool nax = metal::is_nax_available();
  bool affine = (mode == "affine");
  int wk = 4;
  int bn = 16;
  int tm = (M > 8) ? 2 : 1;
  if (nax) {
    wk = 8;
    bn = 32;
  } else { // non-nax
    // Affine stays at wk 4 on gen-15+ too (wk 8 was no faster on M4).
    if (!affine && (d.get_architecture_gen() >= 15)) {
      wk = 8;
    }
    // Below gen 15, affine with one row tile is faster at 32 columns (M2 Pro).
    if (affine && (d.get_architecture_gen() < 15) && (tm == 1) &&
        (N % 32 == 0)) {
      bn = 32;
    }
  }

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode,
      nax ? "_qmv_nax_" : "_qmv_mma_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_wk_",
      wk,
      "_bn_",
      bn);
  MTL::ComputePipelineState* kernel;
  if (nax) {
    kernel = get_qmm_nax_kernel_wrapped(
        d, kname, "qmv_nax", mode, type_string, group_size, bits, wk, bn);
  } else if (is_implied_bias(biases)) {
    // The fork's implied-bias twin of affine_qmv_mma (gemma4-qat#1701).
    concatenate(kname, "_tm_", tm, "_ib");
    kernel = get_quantized_kernel_wrapped(
        d,
        kname,
        "qmv_mma",
        mode,
        type_string,
        group_size,
        bits,
        wk,
        bn,
        tm,
        true);
  } else {
    concatenate(kname, "_tm_", tm);
    kernel = get_quantized_kernel_wrapped(
        d, kname, "qmv_mma", mode, type_string, group_size, bits, wk, bn, tm);
  }

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.dispatch_threadgroups(
      MTL::Size(N / bn, 1, 1), MTL::Size(32, wk, 1));
}

void qvm_splitk(
    array x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  auto& compute_encoder = metal::get_command_encoder(s);

  int split_k = K > 8192 ? 32 : 8;
  int split_D = (K + split_k - 1) / split_k;
  int B = out.size() / M / N;

  // When weights are 2D, collapse leading batch dimensions of x and out into M
  // so the kernel and reduction operate on standard 2D matrices.
  if (B == 1 && x.ndim() != 2) {
    x = reshape_in_eval(x, {M, K}, s);
  }
  if (B == 1 && out.ndim() != 2) {
    out = reshape_in_eval(out, {M, N}, s);
  }

  B *= split_k;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims = MTL::Size(bk, num_simdgroups, 1);
  MTL::Size grid_dims = MTL::Size(M, (N + bn - 1) / bn, B);

  auto x_shape = x.shape();
  auto x_strides = x.strides();
  if (x_shape.size() == 1) {
    x_shape.insert(x_shape.begin(), 1);
    x_strides.insert(x_strides.begin(), 0);
  }

  int x_ndim = x_shape.size();
  int x_batch_ndims = x_ndim - 2;
  int w_batch_ndims = w.ndim() - 2;
  auto w_shape = w.shape();
  auto w_strides = w.strides();
  auto s_strides = scales.strides();

  // Add split_k dim with reshapes
  x_shape.insert(x_shape.end() - 2, split_k);
  x_shape.back() /= split_k;
  x_strides.insert(x_strides.end() - 2, split_D);
  x_strides[x_ndim - 1] = split_D;
  x_batch_ndims += 1;

  w_shape.insert(w_shape.end() - 2, split_k);
  w_shape[w.ndim() - 1] /= split_k;
  // One split is split_D rows of w: the packed row width apart, or the row
  // stride of a view read in place (row_stride).
  auto row_step = [row_stride](const array& a) {
    return row_stride ? a.strides()[a.ndim() - 2] : int64_t(a.shape(-1));
  };
  w_strides.insert(w_strides.end() - 2, split_D * row_step(w));
  w_batch_ndims += 1;
  s_strides.insert(s_strides.end() - 2, split_D * row_step(scales));

  int final_block_size = K - (split_k - 1) * split_D;

  auto temp_shape = out.shape();
  if (temp_shape.size() == 1) {
    temp_shape.insert(temp_shape.begin(), 1);
  }
  temp_shape.insert(temp_shape.end() - 2, split_k);
  array intermediate(temp_shape, x.dtype(), nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  compute_encoder.add_temporary(intermediate);

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qvm_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_spk_",
      split_k,
      is_implied_bias(biases) ? "_ib" : "",
      row_stride ? "_rs" : "");

  // Encode and dispatch kernel
  auto kernel = is_implied_bias(biases) ? get_quantized_kernel_wrapped(
                                              d,
                                              kname,
                                              "qvm_splitk",
                                              mode,
                                              type_string,
                                              group_size,
                                              bits,
                                              split_k,
                                              true)
      : row_stride ? get_quantized_kernel_wrapped(
                         d,
                         kname,
                         "qvm_splitk",
                         mode,
                         type_string,
                         group_size,
                         bits,
                         split_k,
                         /* implied_bias = */ false,
                         true)
                   : get_quantized_kernel_wrapped(
                         d,
                         kname,
                         "qvm_splitk",
                         mode,
                         type_string,
                         group_size,
                         bits,
                         split_k);

  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(split_D, c++);
  compute_encoder.set_bytes(N, c++);

  compute_encoder.set_bytes(x_batch_ndims, c++);
  compute_encoder.set_vector_bytes(x_shape, c++);
  compute_encoder.set_vector_bytes(x_strides, c++);
  compute_encoder.set_bytes(w_batch_ndims, c++);
  compute_encoder.set_vector_bytes(w_shape, c++);
  compute_encoder.set_vector_bytes(w_strides, c++);
  compute_encoder.set_vector_bytes(s_strides, c++);
  if (biases) {
    Strides b_strides;
    if (biases->ndim() == 0) {
      // Implied-bias factor: zero strides (same rank as the split scales) so
      // every split-K slice reads the single factor.
      b_strides = Strides(s_strides.size(), 0);
    } else {
      b_strides = biases->strides();
      b_strides.insert(b_strides.end() - 2, split_D * row_step(*biases));
    }
    compute_encoder.set_vector_bytes(b_strides, c++);
  }
  compute_encoder.set_bytes(final_block_size, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  int axis = intermediate.ndim() - 3;
  ReductionPlan plan(
      ReductionOpType::ContiguousStridedReduce,
      {intermediate.shape(axis)},
      {intermediate.strides(axis)});
  strided_reduce_general_dispatch(
      intermediate, out, "sum", plan, {axis}, compute_encoder, d, s);
}

void qvm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  int B = out.size() / M / N;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      B > 1 ? "_batch_1" : "_batch_0",
      is_implied_bias(biases) ? "_ib" : "",
      row_stride ? "_rs" : "");
  auto kernel = is_implied_bias(biases) ? get_quantized_kernel_wrapped(
                                              d,
                                              kname,
                                              "qvm",
                                              mode,
                                              type_string,
                                              group_size,
                                              bits,
                                              global_scale.has_value(),
                                              B > 1,
                                              true)
      : row_stride ? get_quantized_kernel_wrapped(
                         d,
                         kname,
                         "qvm",
                         mode,
                         type_string,
                         group_size,
                         bits,
                         /* has_global_scale = */ false,
                         B > 1,
                         /* implied_bias = */ false,
                         true)
                   : get_quantized_kernel_wrapped(
                         d,
                         kname,
                         "qvm",
                         mode,
                         type_string,
                         group_size,
                         bits,
                         global_scale.has_value(),
                         B > 1);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(
      compute_encoder, B <= 1 && !row_stride, x, w, scales, biases, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

bool use_qmm_t_nax_staged(
    const array& x,
    bool transpose,
    bool aligned_n,
    bool has_global_scale) {
  return transpose && aligned_n && !has_global_scale &&
      (x.dtype() == float16 || x.dtype() == bfloat16) && (x.offset() % 8 == 0);
}

void qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  MTL::Size group_dims(32, wn, wm);
  // Use smaller bm when one block covers all of M. Only qmm_t_nax has a 32-row
  // instantiation.
  int bm = (transpose && M <= 32) ? 32 : 64;
  int bn = 64;
  int bk = 64;

  bool aligned_n = transpose && (N % bn == 0);
  const bool implied_bias = is_implied_bias(biases);
  // Upstream's staged kernel, under its switch (qmm_nax_staged_enabled); it
  // has no implied-bias or row-stride form.
  if (!implied_bias && !row_stride &&
      use_qmm_t_nax_staged(x, transpose, aligned_n, global_scale.has_value()) &&
      qmm_nax_staged_enabled()) {
    wm = 4;
    wn = 1;
    bm = 64;
    // A flat threadgroup runs the 16-row schedule faster than (32, 1, wm).
    group_dims = MTL::Size(32 * wm, 1, 1);
  }

  std::string kname;
  kname.reserve(64);
  bool batched = B > 1;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_qmm_t_nax_" : "_qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      batched ? "_batch_1" : "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_wm_",
      wm,
      "_wn_",
      wn,
      implied_bias ? "_ib" : "",
      row_stride ? "_rs" : "");
  std::string template_def;
  // An implied bias is a bias, so it never comes with a global scale. The
  // trailing template arguments are passed only on the branch that needs them.
  const char* func = transpose ? "qmm_t_nax" : "qmm_n_nax";
  MTL::ComputePipelineState* kernel = implied_bias
      ? get_qmm_nax_kernel_wrapped(
            d,
            kname,
            func,
            mode,
            type_string,
            group_size,
            bits,
            /* has_global_scale = */ false,
            aligned_n,
            batched,
            bm,
            bk,
            bn,
            wm,
            wn,
            true)
      : row_stride ? get_qmm_nax_kernel_wrapped(
                         d,
                         kname,
                         func,
                         mode,
                         type_string,
                         group_size,
                         bits,
                         /* has_global_scale = */ false,
                         aligned_n,
                         batched,
                         bm,
                         bk,
                         bn,
                         wm,
                         wn,
                         /* implied_bias = */ false,
                         true)
                   : get_qmm_nax_kernel_wrapped(
                         d,
                         kname,
                         func,
                         mode,
                         type_string,
                         group_size,
                         bits,
                         global_scale.has_value(),
                         aligned_n,
                         batched,
                         bm,
                         bk,
                         bn,
                         wm,
                         wn);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  } else if (transpose) {
    if (global_scale) {
      compute_encoder.set_input_array(*global_scale, c);
    }
    c++;
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(
      compute_encoder, B <= 1 && !row_stride, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(
      MTL::Size(ceildiv(N, bn), ceildiv(M, bm), B), group_dims);
}

void gather_qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 64;
  int bn = 64;
  // The gather qmm NAX kernels are instantiated with BK = 64 only; any
  // other value here makes the kernel name lookup fail.
  int bk = 64;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned_n = transpose && (N % bn == 0);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_gather_qmm_t_nax_" : "_gather_qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_wm_",
      wm,
      "_wn_",
      wn);
  MTL::ComputePipelineState* kernel = get_qmm_nax_kernel_wrapped(
      d,
      kname,
      transpose ? "gather_qmm_t_nax" : "gather_qmm_n_nax",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned_n,
      false, // batch
      bm,
      bk,
      bn,
      wm,
      wn);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// Must match use_fp4_half_loader in fp_quantized.h.
inline bool use_fp4_half_loader(
    const array& x,
    const std::string& mode,
    const std::optional<array>& global_scale,
    int bits) {
  return (mode != "affine") && !global_scale && (bits == 4) &&
      (x.dtype() == float16 || (x.dtype() == bfloat16 && mode == "nvfp4"));
}

void qmm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  d.require_mma("quantized_matmul (qmm)");
  assert(
      (!global_scale || (transpose && !biases)) &&
      "qmm global scale requires transposed weights without biases");

  bool has_nax_kernel =
      metal::is_nax_available() && (transpose || mode == "affine");
  bool nax_aligned = (K % 64 == 0) && (transpose || N % 64 == 0);
  if (has_nax_kernel && nax_aligned &&
      (env::enable_tf32() || x.dtype() != float32)) {
    return qmm_nax(
        /* const array& x = */ x,
        /* const array& w = */ w,
        /* const array& scales = */ scales,
        /* const std::optional<array>& biases = */ biases,
        /* const std::optional<array>& global_scale = */ global_scale,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string& mode = */ mode,
        /* bool row_stride = */ row_stride);
  }

  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  // 32 x 32 output tiles, or 64 x 64 (use_qmm_tile64); BK stays 32.
  const bool tile64 = use_qmm_tile64(
      d, mode, transpose, global_scale.has_value(), bits, B, M, N);
  require_packed_rows(row_stride && tile64, "qmm with 64 x 64 tiles");
  int bm = tile64 ? 64 : 32;
  int bk = 32;
  int bn = tile64 ? 64 : 32;

  // Tune for larger tile with Fp4HalfLoader.
  if (use_fp4_half_loader(x, mode, global_scale, bits) && transpose) {
    bool ultra = d.get_architecture().back() == 'd';
    bool pad_free = (ceildiv(M, 32) % 2) == 0;
    bool pad_ok = M > ((d.get_architecture_gen() < 15 && !ultra) ? 256 : 2048);
    int tgs_64 = ceildiv(N, 64) * ceildiv(M, 64) * B;
    int min_tgs_64 = ultra ? 1024 : 160;
    if ((pad_free || pad_ok) && (tgs_64 >= min_tgs_64)) {
      bm = 64;
      bn = 64;
    }
  }

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(ceildiv(N, bn), ceildiv(M, bm), B);

  std::string kname;
  kname.reserve(64);
  // aligned_N lets the weight loader skip its N bound, so it holds per tile.
  bool aligned_n = transpose && (N % bn == 0);
  bool batched = B > 1;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_qmm_t_" : "_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      batched ? "_batch_1" : "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      is_implied_bias(biases) ? "_ib" : "",
      row_stride ? "_rs" : "");
  std::string template_def;
  const bool implied_bias = is_implied_bias(biases);
  // The trailing template arguments are passed only on the branch that needs
  // them.
  const char* func = transpose ? "qmm_t" : "qmm_n";
  MTL::ComputePipelineState* kernel = implied_bias
      ? get_quantized_kernel_wrapped(
            d,
            kname,
            func,
            mode,
            type_string,
            group_size,
            bits,
            /* has_global_scale = */ false,
            aligned_n,
            batched,
            bm,
            bk,
            bn,
            true)
      : row_stride ? get_quantized_kernel_wrapped(
                         d,
                         kname,
                         func,
                         mode,
                         type_string,
                         group_size,
                         bits,
                         /* has_global_scale = */ false,
                         aligned_n,
                         batched,
                         bm,
                         bk,
                         bn,
                         /* implied_bias = */ false,
                         true)
                   : get_quantized_kernel_wrapped(
                         d,
                         kname,
                         func,
                         mode,
                         type_string,
                         group_size,
                         bits,
                         global_scale.has_value(),
                         aligned_n,
                         batched,
                         bm,
                         bk,
                         bn);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  } else if (transpose) {
    if (global_scale) {
      compute_encoder.set_input_array(*global_scale, c);
    }
    c++;
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(
      compute_encoder, B <= 1 && !row_stride, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

bool use_qmm_nax_splitk(const array& x, int M, int N, int K, int group_size) {
  // Use split-k for transposed weights with aligned N and K.
  if (!metal::is_nax_available() ||
      (x.dtype() == float32 && !env::enable_tf32() || (N % 64 != 0) ||
       (K % 64 != 0) || (K % group_size != 0))) {
    return false;
  }
  // A two-way K split must fit within 256 threadgroups.
  int bm = (M <= 32) ? 32 : 64;
  int tiles = (N / 64) * ceildiv(M, bm);
  return (tiles * 2 <= 256) && (K % (2 * std::max(64, group_size)) == 0);
}

// K partitions for the NAX split-K launch over 64 x 64 output tiles.
int qmm_nax_k_partitions(int M, int N, int K, int group_size) {
  int tiles = (N / 64) * ceildiv(M, 64);
  int k_align = std::max(64, group_size);
  int max_tgs = 256; // fallback
  if (int cores = metal::gpu_core_count(); cores > 0) {
    // About 6 threadgroups per GPU core, more for long K, at most 256.
    max_tgs = std::min(256, 6 * cores * std::max(K, 2048) / 2048);
  }
  int split_k = 1;
  // Double up to 4 while the grid stays within max_tgs threadgroups and every
  // partition keeps at least 256 columns.
  while ((split_k < 4) && (tiles * split_k * 2 <= max_tgs) &&
         (K % (split_k * 2 * k_align) == 0) && (K / (split_k * 2) >= 256)) {
    split_k *= 2;
  }
  return split_k;
}

void qmm_splitk_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  // The staged kernel needs an 8-byte aligned activation offset.
  auto& compute_encoder = metal::get_command_encoder(s);
  if ((x.dtype() != float32) && (x.offset() % 8 != 0)) {
    array x_copy = contiguous_copy_gpu(x, s);
    compute_encoder.add_temporary(x_copy);
    return qmm_splitk_nax(
        x_copy, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
  }

  int bm = (M <= 32) ? 32 : 64;
  int bn = 64;
  int bk = 64;
  int wm = 2;
  int wn = 2;
  MTL::Size group_dims(32, wn, wm);

  if (use_qmm_t_nax_staged(x, true, true, false)) {
    bm = 64;
    wm = 4;
    wn = 1;
    // A flat threadgroup runs the 16-row schedule faster than (32, 1, wm).
    group_dims = MTL::Size(32 * wm, 1, 1);
  }

  int split_k = qmm_nax_k_partitions(M, N, K, group_size);
  if (split_k == 1) {
    return qmm_nax(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;

  array intermediate({split_k, M, N}, float32, nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  compute_encoder.add_temporary(intermediate);

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qmm_t_nax_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_hgs_0_alN_1_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_wm_",
      wm,
      "_wn_",
      wn);
  auto kernel = get_qmm_nax_kernel_wrapped(
      d,
      kname,
      "qmm_t_nax_splitk",
      mode,
      type_string,
      group_size,
      bits,
      false, // has_global_scale
      true, // aligned_n
      false, // batch
      bm,
      bk,
      bn,
      wm,
      wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c);
  }
  c++;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(k_partition_size, c++);
  compute_encoder.set_bytes(split_k_partition_stride, c++);
  compute_encoder.dispatch_threadgroups(
      MTL::Size(N / bn, ceildiv(M, bm), split_k), group_dims);

  // Sum the partitions and cast to the output type.
  auto accum_kname = "steel_gemm_splitk_accum_" + type_to_name(out) + "_" +
      type_to_name(intermediate);
  auto accum_kernel = get_steel_gemm_splitk_accum_kernel(
      d, accum_kname, intermediate, out, false);
  compute_encoder.set_compute_pipeline_state(accum_kernel);
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_output_array(out, 1);
  compute_encoder.set_bytes(split_k, 2);
  compute_encoder.set_bytes(split_k_partition_stride, 3);
  compute_encoder.set_bytes(N, 4);
  compute_encoder.dispatch_threads(MTL::Size(N, M, 1), get_block_dims(N, M, 1));
}

void qmm_splitk(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  d.require_mma("quantized_matmul (split-K qmm)");
  // Upstream's NAX split-K route, only under its switch; it has no
  // implied-bias form.
  if (!is_implied_bias(biases) && use_qmm_nax_splitk(x, M, N, K, group_size) &&
      qmm_nax_staged_enabled()) {
    return qmm_splitk_nax(
        x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
  }

  bool affine = mode == "affine";
  bool use_nax = affine && use_qmm_splitk_nax(bits, group_size, x.dtype());
  if (use_qmm_splitk_fallthrough(use_nax, x.dtype(), M, K)) {
    return qmm(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
  }
  // Choose split_k to target ~512 threadgroups
  int bm = 32, bn = 32;
  int n_tiles = (N + bn - 1) / bn;
  int m_tiles = (M + bm - 1) / bm;
  int current_tgs = n_tiles * m_tiles;
  int split_k = std::max(1, 512 / current_tgs);

  // Each K partition must be a whole number of BK-wide (32) K-tiles as well as
  // whole quantization groups. The qmm_t_splitk kernels tile K by BK=32 and do
  // not bound the K dimension, so a partition smaller than BK (e.g. nvfp4's
  // group_size=16) would over-read into the next group's weights/scales.
  int k_align = group_size > 32 ? group_size : 32;
  split_k = std::min(split_k, K / k_align);

  // Ensure K divides evenly by split_k * k_align
  while (split_k > 1 && (K % (split_k * k_align) != 0)) {
    split_k--;
  }
  if (split_k <= 1) {
    return qmm(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;

  // Allocate a float32 buffer for the partial sums, so that each partition is
  // rounded to the output type only once, after they're summed, as in
  // steel_matmul_splitk.
  auto& compute_encoder = metal::get_command_encoder(s);
  array intermediate({split_k, M, N}, float32, nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  compute_encoder.add_temporary(intermediate);

  // Grid: (N_tiles, M_tiles, split_k)
  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims(n_tiles, m_tiles, split_k);

  bool aligned = N % 32 == 0;
  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qmm_t_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_hgs_0",
      aligned ? "_alN_1" : "_alN_0",
      "_batch_0_bm_32_bn_32",
      affine ? (use_nax ? "_nax_true" : "_nax_false") : "",
      is_implied_bias(biases) ? "_ib" : "");
  // implied_bias and use_nax are the affine kernel's two trailing template
  // arguments (the fp kernels have neither), passed only where one is set.
  MTL::ComputePipelineState* kernel;
  if (is_implied_bias(biases) || use_nax) {
    kernel = get_qmm_splitk_kernel_wrapped(
        d,
        kname,
        use_nax,
        mode,
        type_string,
        group_size,
        bits,
        false, // has_global_scale
        aligned,
        false, // batched
        bm,
        32, // bk
        bn,
        is_implied_bias(biases),
        use_nax);
  } else {
    kernel = get_qmm_splitk_kernel_wrapped(
        d,
        kname,
        false,
        mode,
        type_string,
        group_size,
        bits,
        false, // has_global_scale
        aligned,
        false, // batched
        bm,
        32, // bk
        bn);
  }

  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(k_partition_size, c++);
  compute_encoder.set_bytes(split_k_partition_stride, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Sum the partitions and cast to the output type
  auto accum_kname = "steel_gemm_splitk_accum_" + type_to_name(out) + "_" +
      type_to_name(intermediate);
  auto accum_kernel = get_steel_gemm_splitk_accum_kernel(
      d, accum_kname, intermediate, out, false);
  compute_encoder.set_compute_pipeline_state(accum_kernel);
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_output_array(out, 1);
  compute_encoder.set_bytes(split_k, 2);
  compute_encoder.set_bytes(split_k_partition_stride, 3);
  compute_encoder.set_bytes(N, 4);
  compute_encoder.dispatch_threads(MTL::Size(N, M, 1), get_block_dims(N, M, 1));
}

void gather_qmm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  d.require_mma("gather_qmm");
  if (metal::is_nax_available() && transpose && (K % 64 == 0) &&
      (env::enable_tf32() || x.dtype() != float32)) {
    return gather_qmm_nax(
        /* const array& x = */ x,
        /* const array& w = */ w,
        /* const array& scales = */ scales,
        /* const std::optional<array>& biases = */ biases,
        /* const std::optional<array>& global_scale = */ global_scale,
        /* const array& lhs_indices = */ lhs_indices,
        /* const array& rhs_indices = */ rhs_indices,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string& mode = */ mode);
  }

  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned_n = transpose && (N % bn == 0);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_gather_qmm_t_" : "_gather_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn);
  MTL::ComputePipelineState* kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      transpose ? "gather_qmm_t" : "gather_qmm_n",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned_n,
      false, // batched
      bm,
      32, // bk
      bn);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int bn = 8;
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  bool fast = N % bn == 0 && K % qmv_fast_k_alignment(bits, mode) == 0;
  // An implied bias is a bias, so it never comes with a global scale.
  const bool implied = is_implied_bias(biases);

  // fp_gather_qmv_p1 in place of fp_gather_qmv (never of the fast kernel,
  // whose two packs per thread sum in another order): the same sums, so the
  // same bits, without the guarded loads of the last block. An fp mode whose
  // output is whole tiles; any K.
  if (!fast && N % bn == 0 && mode.rfind("affine", 0) != 0 &&
      qmv_gather_p1_enabled()) {
    concatenate(
        kname,
        mode,
        "_gather_qmv_p1_",
        type_string,
        "_gs_",
        group_size,
        "_b_",
        bits,
        global_scale ? "_hgs" : "");
    auto kernel = get_quantized_kernel_wrapped(
        d,
        kname,
        "gather_qmv_p1",
        mode,
        type_string,
        group_size,
        bits,
        global_scale.has_value());
    auto& compute_encoder = metal::get_command_encoder(s);
    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_input_array(scales, 1);
    if (global_scale) {
      compute_encoder.set_input_array(*global_scale, 2);
    }
    int c = 3;
    compute_encoder.set_input_array(x, c++);
    compute_encoder.set_input_array(lhs_indices, c++);
    compute_encoder.set_input_array(rhs_indices, c++);
    compute_encoder.set_output_array(out, c++);
    compute_encoder.set_bytes(K, c++);
    compute_encoder.set_bytes(N, c++);
    c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
    add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);
    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    return;
  }

  concatenate(
      kname,
      mode + (fast ? "_gather_qmv_fast_" : "_gather_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      implied ? "_ib" : "");

  auto kernel = implied ? get_quantized_kernel_wrapped(
                              d,
                              kname,
                              (fast ? "gather_qmv_fast" : "gather_qmv"),
                              mode,
                              type_string,
                              group_size,
                              bits,
                              false,
                              true)
                        : get_quantized_kernel_wrapped(
                              d,
                              kname,
                              (fast ? "gather_qmv_fast" : "gather_qmv"),
                              mode,
                              type_string,
                              group_size,
                              bits,
                              global_scale.has_value());

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qvm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "gather_qvm",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c++);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// The rows per expert (M / E) from which the NAX sorted gather takes its
// 64-row tile. A row's product does not depend on the tile that holds it.
inline int gather_qmm_tile64_min_rows() {
  if (const char* v = std::getenv("MLX_GATHER_QMM_TILE64_MIN_ROWS")) {
    char* end = nullptr;
    long n = std::strtol(v, &end, 10);
    if (end != v && *end == '\0' && n >= 1 && n <= 65536) {
      return static_cast<int>(n);
    }
  }
  return 64;
}

void gather_qmm_rhs_nax(
    const array& x_,
    const array& w_,
    const array& scales_,
    const std::optional<array>& biases_,
    const std::optional<array>& global_scale,
    const array& indices_,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string mode) {
  // Start by normalizing the indices
  array indices = ensure_row_contiguous(indices_, d, s);

  // Broadcast x with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of x broadcasted
  // with rhs_indices. We need only broadcast x and copy it as if applying the
  // lhs_indices.
  auto broadcast_with_indices = [&d, &s, &indices](const array& x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, d, s);
    }

    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, d, s);
  };

  // Normalize the input arrays
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, d, s);
  array scales = ensure_row_contiguous(scales_, d, s);
  // An implied-bias factor (0-d) is passed as is: the "_ib" kernel reads it
  // once and never offsets the pointer.
  const bool implied = is_implied_bias(biases_);
  std::optional<array> biases;
  if (biases_) {
    biases = implied ? *biases_ : ensure_row_contiguous(*biases_, d, s);
  }
  std::optional<array> gs;
  if (global_scale) {
    gs = ensure_row_contiguous(*global_scale, d, s);
  }

  // Use smaller bm for many experts and few tokens.
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int bm = (M / E < gather_qmm_tile64_min_rows()) ? 32 : 64;
  int bn = 64, bk = 64;
  int wm = 2, wn = 2;

  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Make the kernel name
  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qmm_rhs_nax_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      transpose ? "_t_1" : "_t_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      implied ? "_ib" : "");

  metal::MTLFCList func_consts = {
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  array offsets = gather_mm_offsets(indices, E, M, d, s);

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gather_qmm_nax_kernel(
      d,
      kname,
      hash_name,
      func_consts,
      x,
      mode,
      group_size,
      bits,
      global_scale.has_value(),
      transpose,
      bm,
      bn,
      bk,
      wm,
      wn,
      implied);
  compute_encoder.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(
      (N + bn - 1) / bn, std::min(M, (M + bm - 1) / bm + E - 1), 1);

  compute_encoder.set_input_array(x, 0);
  compute_encoder.set_input_array(w, 1);
  compute_encoder.set_input_array(scales, 2);
  if (biases) {
    compute_encoder.set_input_array(*biases, 3);
  } else if (gs) {
    compute_encoder.set_input_array(*gs, 3);
  }
  int c = 4;
  compute_encoder.set_input_array(offsets, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(E, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmm_rhs(
    const array& x_,
    const array& w_,
    const array& scales_,
    const std::optional<array>& biases_,
    const std::optional<array>& global_scale,
    const array& indices_,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  d.require_mma("gather_qmm (sorted rhs)");
  if (metal::is_nax_available() &&
      (env::enable_tf32() || x_.dtype() != float32)) {
    return gather_qmm_rhs_nax(
        /* const array& x_ = */ x_,
        /* const array& w_ = */ w_,
        /* const array& scales_ = */ scales_,
        /* const std::optional<array>& biases_ = */ biases_,
        /* const std::optional<array>& global_scale = */ global_scale,
        /* const array& indices_ = */ indices_,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string mode = */ mode);
  }

  // Start by normalizing the indices
  array indices = ensure_row_contiguous(indices_, d, s);

  // Broadcast x with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of x broadcasted
  // with rhs_indices. We need only broadcast x and copy it as if applying the
  // lhs_indices.
  auto broadcast_with_indices = [&d, &s, &indices](const array& x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, d, s);
    }

    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, d, s);
  };

  // Normalize the input arrays
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, d, s);
  array scales = ensure_row_contiguous(scales_, d, s);
  // An implied-bias factor (0-d) is passed as is: the "_ib" kernel reads it
  // once and never offsets the pointer.
  const bool implied = is_implied_bias(biases_);
  std::optional<array> biases;
  if (biases_) {
    biases = implied ? *biases_ : ensure_row_contiguous(*biases_, d, s);
  }
  std::optional<array> gs;
  if (global_scale) {
    gs = ensure_row_contiguous(*global_scale, d, s);
  }

  // TODO: Tune the block sizes
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int bm = 16, bn = 32, bk = 32;
  int wm = 1, wn = 2;

  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Make the kernel name
  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qmm_rhs_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      transpose ? "_t_1" : "_t_0",
      implied ? "_ib" : "");

  metal::MTLFCList func_consts = {
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  array offsets = gather_mm_offsets(indices, E, M, d, s);

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gather_qmm_kernel(
      d,
      kname,
      hash_name,
      func_consts,
      x,
      mode,
      group_size,
      bits,
      global_scale.has_value(),
      transpose,
      bm,
      bn,
      bk,
      wm,
      wn,
      implied);
  compute_encoder.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(
      (N + bn - 1) / bn, std::min(M, (M + bm - 1) / bm + E - 1), 1);

  compute_encoder.set_input_array(x, 0);
  compute_encoder.set_input_array(w, 1);
  compute_encoder.set_input_array(scales, 2);
  if (biases) {
    compute_encoder.set_input_array(*biases, 3);
  } else if (gs) {
    compute_encoder.set_input_array(*gs, 3);
  }
  int c = 4;
  compute_encoder.set_input_array(offsets, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(E, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// SIMT quantized GEMM (affine_qgemm_simt, gemma4-qat#991): the Apple6 route's
// matrix-matrix product without simdgroup matrices. It decodes each weight tile
// once into threadgroup memory per BM rows and runs a register-blocked FMA loop
// over it; qmv_wide decodes the weights once per 4-7 rows and loads x from the
// device per FMA. Apple6 only (the route's vector kernels stay the default
// everywhere else), for affine 2/4/8-bit transposed weights.
// MLX_APPLE6_QGEMM=0 disables it (same binary A/B); MLX_APPLE6_QGEMM_MIN_M
// (default 5) is the smallest M that uses it. Both are read on every call.
constexpr int kQgemmSimtBK = 32;

inline bool qgemm_simt_disabled() {
  const char* v = std::getenv("MLX_APPLE6_QGEMM");
  return v != nullptr && std::string(v) == "0";
}

inline int qgemm_simt_min_m() {
  const char* v = std::getenv("MLX_APPLE6_QGEMM_MIN_M");
  if (v == nullptr) {
    return 5;
  }
  int m = std::atoi(v);
  return m < 2 ? 2 : m;
}

// Whether the shape/format has an affine_qgemm_simt kernel.
inline bool qgemm_simt_ok(
    const std::string& mode,
    bool transpose,
    bool non_batched,
    bool has_biases,
    int bits,
    int group_size,
    int K) {
  return mode == "affine" && transpose && non_batched && has_biases &&
      (bits == 2 || bits == 4 || bits == 8) && group_size % kQgemmSimtBK == 0 &&
      K % kQgemmSimtBK == 0;
}

void qgemm_simt(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s) {
  // Output rows per threadgroup: the smallest tile that holds M, else 32 (the
  // grid then tiles M).
  int bm = M <= 8 ? 8 : (M <= 16 ? 16 : 32);
  int bn = bm == 32 ? 64 : 128;

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  const bool implied = is_implied_bias(biases);
  concatenate(
      kname,
      "affine_qgemm_simt_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_bm_",
      bm,
      implied ? "_ib" : "");
  const int tm = bm == 8 ? 2 : 4;
  auto kernel = implied ? get_quantized_kernel_wrapped(
                              d,
                              kname,
                              "qgemm_simt",
                              "affine",
                              type_string,
                              group_size,
                              bits,
                              bm,
                              bn,
                              kQgemmSimtBK,
                              tm,
                              4,
                              true)
                        : get_quantized_kernel_wrapped(
                              d,
                              kname,
                              "qgemm_simt",
                              "affine",
                              type_string,
                              group_size,
                              bits,
                              bm,
                              bn,
                              kQgemmSimtBK,
                              tm,
                              4);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  compute_encoder.set_input_array(*biases, 2);
  compute_encoder.set_input_array(x, 3);
  compute_encoder.set_output_array(out, 4);
  compute_encoder.set_bytes(K, 5);
  compute_encoder.set_bytes(N, 6);
  compute_encoder.set_bytes(M, 7);

  MTL::Size group_dims(128, 1, 1);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, 1);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void dispatch_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    bool row_stride = false) {
  // It is a qmv with a small inner dimension so route to qmv_quad kernel
  // (1-bit needs K == 128 for a full pack per lane; no affine_sym variant).
  if ((K == 128 || (K == 64 && bits >= 2)) && is_power_of_2(bits) &&
      !global_scale && mode != "affine_sym") {
    require_packed_rows(row_stride, "qmv_quad");
    qmv_quad(x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }

  // Small batch so route to qmv_wide, which reuses each weight group across the
  // M vectors.
  if (M >= 2 && use_qmv_wide(mode, bits, M, d) && !global_scale) {
    qmv_wide(
        x,
        w,
        scales,
        biases,
        out,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode,
        row_stride);
    return;
  }
  qmv(x,
      w,
      scales,
      biases,
      global_scale,
      out,
      group_size,
      bits,
      M,
      N,
      K,
      d,
      s,
      mode,
      row_stride);
}

// ml-explore/mlx#4787's affine qmv_mma (numen-tech/gemma4-qat#1701): taken
// only under its switch (qmv_mma_enabled), on a GPU qmv_mma_gpu allows, for
// 4-16 rows (3-16 below gen 15) with upstream's non-NAX affine shape rule.
// Bias-free affine has no qmv_mma kernel.
inline bool use_qmv_mma(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::string& mode,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d) {
  int min_rows = d.get_architecture_gen() >= 15 ? 4 : 3;
  if (M < min_rows || M > 16 || K % 128 != 0 || mode != "affine" || !biases) {
    return false;
  }
  // Require aligned vector load.
  if ((x.offset() % (8 * x.itemsize())) || (w.offset() % 16) ||
      (scales.offset() % 2)) {
    return false;
  }
  if (!((bits == 4 || bits == 8) && (N >= 512) && (K >= 512) &&
        (int64_t(N) * K >= (int64_t(1) << 21)) && (N % 16 == 0))) {
    return false;
  }
  // Last: the GPU and the switch, so only a call R1 would take reads them.
  return qmv_mma_gpu(d) && qmv_mma_level() == 1;
}

// The row-stride switch (numen-tech/gemma4-qat#1973):
// metal::set_quantized_row_stride (a host's per-load switch) or
// MLX_QMM_ROW_STRIDE=0|1, which decides alone when it is in the environment
// (never cached). Off by default. use_row_stride reads it only for a call whose
// w, scales or biases would otherwise be copied, so a call with packed rows
// never reads the flag or the environment. Version: kQuantizedRowStrideVersion
// (device.h).
static std::atomic<bool> quantized_row_stride_flag{false};

inline bool quantized_row_stride_enabled() {
  if (const char* v = std::getenv("MLX_QMM_ROW_STRIDE")) {
    return std::strcmp(v, "1") == 0;
  }
  return quantized_row_stride_flag.load(std::memory_order_relaxed);
}

// Whether QuantizedMatmul::eval_gpu reads w, scales and biases in place
// through their row strides ("_rs" kernels) instead of copying the ones whose
// rows are not packed: the switch is on, the call is affine with an explicit
// bias at 4 or 8 bits, each of the three is packed or a view with unit column
// stride and rows at least a row apart (a slice of the columns of a wider
// array, such as one of two overlapping views of a compact K=V KV row), and the
// route the call takes has a twin. The route test mirrors the dispatch in
// eval_gpu, dispatch_qmv and qmm; `x` is eval_gpu's (already contiguous) input.
// Twins: qmv, qmv_fast, qmv_wide, qmv_wide_rr, qmm_t (32 x 32 tiles), qmm_t_nax
// (transposed); qvm, qvm_split_k, qmm_n, qmm_n_nax (not transposed). No twin:
// the Apple6 routes, qmv_mma, qmv_quad and the split-K qmm (a transposed
// non-batched product at or above the qmv batch limit).
// A single row broadcast over batch dims has row stride 0 and is copied, as it
// is when packed.
inline bool use_row_stride(
    const std::vector<array>& inputs,
    const array& x,
    const array& out,
    bool transpose,
    QuantizationMode mode,
    int bits,
    metal::Device& d) {
  if (mode != QuantizationMode::Affine || inputs.size() != 4 ||
      !(bits == 4 || bits == 8)) {
    return false;
  }
  const array& w = inputs[1];
  if (w.ndim() < 2 || inputs[2].ndim() != w.ndim() ||
      inputs[3].ndim() != w.ndim()) {
    return false;
  }
  bool strided = false;
  for (int i = 1; i < 4; i++) {
    const array& a = inputs[i];
    auto row = a.strides()[a.ndim() - 2];
    auto col = a.strides()[a.ndim() - 1];
    // ensure_row_contiguous_matrix's test: this one is not copied.
    if (a.flags().row_contiguous || (row == a.shape(-1) && col == 1)) {
      continue;
    }
    if (col != 1 || row < a.shape(-1) ||
        row > std::numeric_limits<int>::max() / 4) {
      return false;
    }
    strided = true;
  }
  if (!strided || !quantized_row_stride_enabled() || d.is_apple6()) {
    return false;
  }

  bool non_batched = w.ndim() == 2 && x.flags().row_contiguous;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);
  int B = out.size() / M / N;
  if (!transpose) {
    // qmm_n (+NAX) from 4 rows, qvm and qvm_split_k below.
    return true;
  }
  if (non_batched && qmv_mma_enabled()) {
    return false;
  }
  if (M >= get_qmv_batch_limit(K, N, d)) {
    // B == 1 is the split-K qmm; batched is qmm_t (+NAX).
    return B > 1;
  }
  // qmv_quad
  return !(K == 128 || K == 64);
}

// Routes a product with transposed quantized weights by its number of rows.
// QQMatmul's router (ml-explore/mlx#4796); QuantizedMatmul::eval_gpu keeps the
// fork's own. Upstream's v0.32.5 routes are behind the same switches in both.
void dispatch_qmm_t(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    bool non_batched,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    QuantizationMode qmode) {
  int vector_limit = get_qmv_batch_limit(K, N, d);
  auto mode = quantization_mode_to_string(qmode);

  // For few rows use qmv_mma when N/K is large enough.
  if (non_batched && (M <= 16) &&
      use_upstream_qmv_mma(x, w, scales, qmode, group_size, bits, M, N, K, d)) {
    qmv_mma(x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }

  // For mid rows use NAX qmm when output is large enough.
  if (non_batched && (M >= 8) && (M < vector_limit) && (M * N >= 16384) &&
      use_qmm_nax_splitk(x, M, N, K, group_size) && qmm_nax_staged_enabled()) {
    qmm_splitk_nax(
        x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }

  // It is a matrix matrix product.
  if (M >= vector_limit) {
    // Use split-K qmm for small M (non-batched only)
    if (out.size() / M / N == 1) {
      qmm_splitk(
          x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
      return;
    }
    qmm(x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Run of the mill qmv
  dispatch_qmv(
      x,
      w,
      scales,
      biases,
      std::nullopt,
      out,
      group_size,
      bits,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  // Return 0s if x is empty
  if (inputs[0].size() == 0) {
    array zero = array(0, out.dtype());
    fill_gpu(zero, out, s);
    metal::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  // Make sure the last two dims of x and w, s, b are contiguous. This should
  // be relaxed for x.
  array x = ensure_row_contiguous_matrix(inputs[0], d, s);
  // Views of w, scales and biases with a row stride are read in place where
  // the route has an "_rs" twin (use_row_stride, gemma4-qat#1973).
  const bool row_stride =
      use_row_stride(inputs, x, out, transpose_, mode_, bits_, d);
  auto packed_rows = [&](const array& a) {
    return row_stride ? a : ensure_row_contiguous_matrix(a, d, s);
  };
  array w = packed_rows(inputs[1]);
  array scales = packed_rows(inputs[2]);
  std::optional<array> biases = std::nullopt;
  if (inputs.size() == 4) {
    biases = packed_rows(inputs[3]);
  }

  // Extract the matmul shapes
  bool non_batched = (w.ndim() == 2) && x.flags().row_contiguous;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;
  auto mode = quantization_mode_to_string(mode_);
  if (mode_ == QuantizationMode::Affine && !biases) {
    // Bias-free (symmetric) affine: scales-only checkpoints; the bias is
    // derived in-kernel. Decode path (1/2-bit qmv, transpose) only for now.
    if (bits_ > 2 || !transpose_ || M >= vector_limit) {
      throw std::runtime_error(
          "[QuantizedMatmul] Bias-free affine currently supports the 1/2-bit "
          "decode path (transpose=true, small M) only.");
    }
    mode = "affine_sym";
  }
  // Apple6 (A13) cannot build the qmm kernels (gpu_family.h): the SIMT GEMM
  // takes what it supports from qgemm_simt_min_m() rows on, the rest of up to
  // kApple6MaxRows rows goes through the vector kernels below whatever the
  // device's usual limit says, and more rows are the typed error.
  if (d.is_apple6()) {
    if (M >= qgemm_simt_min_m() && !qgemm_simt_disabled() &&
        qgemm_simt_ok(
            mode,
            transpose_,
            non_batched,
            biases.has_value(),
            bits_,
            group_size_,
            K)) {
      require_packed_rows(row_stride, "qgemm_simt");
      qgemm_simt(x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s);
      return;
    }
    if (M > kApple6MaxRows) {
      d.require_mma(
          "quantized_matmul with " + std::to_string(M) + " rows (more than " +
          std::to_string(kApple6MaxRows) + ")");
    }
    vector_limit = kApple6MaxRows + 1;
  }
  // Ahead of the qmv batch limit, as upstream routes it (gemma4-qat#1701).
  if (transpose_ && non_batched &&
      use_qmv_mma(x, w, scales, biases, mode, bits_, M, N, K, d)) {
    require_packed_rows(row_stride, "qmv_mma");
    qmv_mma(x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s, mode);
    return;
  }
  // Upstream's v0.32.5 routes, each under its switch (gemma4-qat#1696): the
  // whole qmv_mma / qmv_nax rule, then the NAX qmm for mid rows. qmv_nax and
  // the NAX split-K kernel have no implied-bias form; bias-free affine has no
  // kernel on either.
  if (transpose_ && non_batched && M <= 16 && mode != "affine_sym" &&
      !(is_implied_bias(biases) && metal::is_nax_available()) &&
      use_upstream_qmv_mma(
          x, w, scales, mode_, group_size_, bits_, M, N, K, d)) {
    require_packed_rows(row_stride, "qmv_mma");
    qmv_mma(x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s, mode);
    return;
  }
  if (transpose_ && non_batched && M >= 8 && M < vector_limit &&
      M * N >= 16384 && mode != "affine_sym" && !is_implied_bias(biases) &&
      !row_stride && !d.is_apple6() &&
      use_qmm_nax_splitk(x, M, N, K, group_size_) &&
      qmm_nax_staged_enabled()) {
    qmm_splitk_nax(
        x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s, mode);
    return;
  }
  // It is a matrix matrix product.
  if (M >= vector_limit) {
    // Use split-K qmm for small M with transposed weights (non-batched only)
    int B = out.size() / M / N;
    if (transpose_ && B == 1) {
      require_packed_rows(row_stride, "qmm_splitk");
      qmm_splitk(
          x, w, scales, biases, out, group_size_, bits_, M, N, K, d, s, mode);
      return;
    }
    qmm(x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode,
        row_stride);
    return;
  }

  // Run of the mill qmv
  if (transpose_) {
    dispatch_qmv(
        x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode,
        row_stride);
    return;
  }

  // Run of the mill qvm
  if (K < 1024) {
    qvm(x,
        w,
        scales,
        biases,
        std::nullopt,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode,
        row_stride);
    return;
  }

  // Qvm with large dimension so route to a split K kernel for more parallelism
  qvm_splitk(
      x,
      w,
      scales,
      biases,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode,
      row_stride);
  return;
}

void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  // Return 0s if x is empty
  if (inputs[0].size() == 0) {
    array zero = array(0, out.dtype());
    fill_gpu(zero, out, s);
    metal::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  array x = ensure_row_contiguous_matrix(inputs[0], d, s);
  array w = ensure_row_contiguous_matrix(inputs[1], d, s);
  array scales = ensure_row_contiguous_matrix(inputs[2], d, s);
  // Affine gets biases at index 3, nvfp4 an optional global scale.
  std::optional<array> biases = std::nullopt;
  std::optional<array> global_scale = std::nullopt;
  if (mode_ == QuantizationMode::Affine) {
    biases = ensure_row_contiguous_matrix(inputs[3], d, s);
  } else if (inputs.size() == 6) {
    global_scale = ensure_row_contiguous(inputs[3], d, s);
  }
  const array& lhs_indices = inputs[inputs.size() - 2];
  const array& rhs_indices = inputs[inputs.size() - 1];

  int K = x.shape(-1);
  int M = x.shape(-2);
  int N = out.shape(-1);
  int B = out.size() / M / N;
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;
  auto mode = quantization_mode_to_string(mode_);

  // Only the routes a transposed product of one row per matrix takes have an
  // implied-bias kernel: the sorted rhs kernel and gather_qmv(_fast). The op
  // (ops.cpp gather_qmm) materializes the bias for everything else, so a 0-d
  // bias here with any other shape is a graph replayed with shapes the op
  // never saw (a shapeless compile). No kernel below would read the factor
  // correctly, so form the bias the op would have: scales * f, in their dtype.
  if (is_implied_bias(biases) && !(transpose_ && M == 1)) {
    // The factor as a zero-stride view of the scales' shape: the scales can
    // be strided across matrices (each matrix is contiguous, so they were
    // not copied above), which takes the binary op's general path, and that
    // path reads every operand's strides at the scales' rank.
    array factor(scales.shape(), scales.dtype(), nullptr, {});
    broadcast(*biases, factor);
    array full_biases(scales.shape(), scales.dtype(), nullptr, {});
    binary_op_gpu({scales, factor}, full_biases, "Multiply", s);
    metal::get_command_encoder(s).add_temporary(full_biases);
    biases = std::move(full_biases);
  }

  // We are walking x in order and w is also in order so we can batch up the
  // matmuls and reuse reading x and w.
  //
  // TODO: Tune 16 and 4 here a bit better.
  if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4) {
    gather_qmm_rhs(
        x,
        w,
        scales,
        biases,
        global_scale,
        rhs_indices,
        out,
        transpose_,
        group_size_,
        bits_,
        x.size() / K,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // It is a matrix matrix product
  if (M >= vector_limit) {
    gather_qmm(
        x,
        w,
        scales,
        biases,
        global_scale,
        lhs_indices,
        rhs_indices,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  if (transpose_) {
    gather_qmv(
        x,
        w,
        scales,
        biases,
        global_scale,
        lhs_indices,
        rhs_indices,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  gather_qvm(
      x,
      w,
      scales,
      biases,
      global_scale,
      lhs_indices,
      rhs_indices,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void QQMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  auto mode = quantization_mode_to_string(mode_);

  out.set_data(allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  // - 2 inputs: x, w (non-quantized w)
  // - 3 inputs: x, w, scales_w (quantized w)
  bool w_quantized = (inputs[1].dtype() == uint32);
  int base_size = w_quantized ? 3 : 2;
  // For nvfp4, global scales are optional but must be both present or both
  // absent If present, they add 2 more inputs (global_scale_x, global_scale_w)
  bool has_global_scales =
      mode_ == QuantizationMode::Nvfp4 && inputs.size() == base_size + 2;
  assert(inputs.size() == base_size || has_global_scales);

  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  if (has_global_scales) {
    global_scale_x = inputs[inputs.size() - 2];
    global_scale_w = inputs[inputs.size() - 1];
  }

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(w_pre, global_scale_w, mode_, group_size_, bits_, d, s)
      : std::make_tuple(
            ensure_row_contiguous_matrix(w_pre, d, s),
            ensure_row_contiguous_matrix(inputs[base_size - 1], d, s));

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, mode, group_size_, bits_, d, s);

  bool non_batched = (w_q.ndim() == 2);
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  // Use the quantized_matmul routes, which do not take a global scale. Apple6
  // has no matrix-matrix kernel for them (gpu_family.h): it keeps the vector
  // route every unscaled product took before ml-explore/mlx#4796.
  if (!has_global_scales && !d.is_apple6()) {
    dispatch_qmm_t(
        x,
        w_q,
        scales_w,
        std::nullopt,
        out,
        group_size_,
        bits_,
        non_batched,
        M,
        N,
        K,
        d,
        s,
        mode_);
    return;
  }
  if (has_global_scales && w_quantized && non_batched &&
      (x.dtype() == bfloat16) && (K % 32 == 0) &&
      (M >= get_qmv_batch_limit(K, N, d))) {
    qmm(x,
        w_q,
        scales_w,
        std::nullopt,
        global_scale_w,
        out,
        true,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }
  dispatch_qmv(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void GatherQQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  const array& lhs_indices = ensure_row_contiguous(inputs[2], d, s);
  const array& rhs_indices = ensure_row_contiguous(inputs[3], d, s);
  auto mode = quantization_mode_to_string(mode_);

  out.set_data(allocator::malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  // - 4 inputs: x, w (non-quantized w)
  // - 5 inputs: x, w, scales_w (quantized w)
  bool w_quantized = (inputs[1].dtype() == uint32);
  int base_size = w_quantized ? 5 : 4;
  // For nvfp4, global scales are optional but must be both present or both
  // absent If present, they add 2 more inputs (global_scale_x, global_scale_w)
  bool has_global_scales =
      mode_ == QuantizationMode::Nvfp4 && inputs.size() == base_size + 2;
  assert(inputs.size() == base_size || has_global_scales);

  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  if (has_global_scales) {
    global_scale_x = inputs[inputs.size() - 2];
    global_scale_w = inputs[inputs.size() - 1];
  }

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(w_pre, global_scale_w, mode_, group_size_, bits_, d, s)
      : std::make_tuple(
            ensure_row_contiguous_matrix(w_pre, d, s),
            ensure_row_contiguous_matrix(inputs[base_size - 1], d, s));

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, mode, group_size_, bits_, d, s);

  bool non_batched = w_q.ndim() == 2;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  // temporary, until we add proper scaling for gather qqmm
  if (global_scale_w) {
    int E = w_q.size() / w_q.shape(-1) / w_q.shape(-2);
    array gs_e(Shape{E}, float32, nullptr, {});
    broadcast(*global_scale_w, gs_e);
    global_scale_w = ensure_row_contiguous(gs_e, d, s);
  }

  int B = out.size() / M / N;
  bool use_matrix_kernels = has_global_scales && w_quantized &&
      x.dtype() == bfloat16 && w_q.ndim() == 3 &&
      K % (metal::is_nax_available() ? 64 : 32) == 0;

  if (use_matrix_kernels && M == 1 && B >= 16 && right_sorted_) {
    int E = w_q.size() / w_q.shape(-1) / w_q.shape(-2);
    if (B / E >= 4) {
      gather_qmm_rhs(
          x,
          w_q,
          scales_w,
          std::nullopt,
          global_scale_w,
          rhs_indices,
          out,
          true,
          group_size_,
          bits_,
          x.size() / K,
          N,
          K,
          d,
          s,
          mode);
      return;
    }
  }

  if (use_matrix_kernels && M >= get_qmv_batch_limit(K, N, d)) {
    gather_qmm(
        x,
        w_q,
        scales_w,
        std::nullopt,
        global_scale_w,
        lhs_indices,
        rhs_indices,
        out,
        true,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  gather_qmv(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      lhs_indices,
      rhs_indices,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void fast::Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  for (auto& out : outputs) {
    out.set_data(allocator::malloc(out.nbytes()));
  }
  quantize_impl(
      inputs, outputs, mode_, group_size_, bits_, dequantize_, stream());
}

void fast::ConvertFP8::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& in = inputs[0];
  auto& out = outputs[0];
  unary_op_gpu(inputs, out, name(), stream());
}

namespace metal {

void set_qmv_mma(bool enabled) {
  // Relaxed: the host's own synchronization with the thread that dispatches
  // (its load, then an eval) orders the store before the calls it governs.
  qmv_mma_flag.store(enabled, std::memory_order_relaxed);
}

bool qmv_mma_device() {
  return qmv_mma_gpu(metal::device(mlx::core::Device::gpu));
}

void set_quantized_row_stride(bool enabled) {
  // Relaxed, as set_qmv_mma: the host orders the store before the calls.
  quantized_row_stride_flag.store(enabled, std::memory_order_relaxed);
}

void set_qmv_gather_p1(bool enabled) {
  // Relaxed, as set_qmv_mma: the host orders the store before the calls.
  qmv_gather_p1_flag.store(enabled, std::memory_order_relaxed);
}

} // namespace metal

} // namespace mlx::core
