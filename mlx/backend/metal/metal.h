// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "mlx/api.h"
#include "mlx/array.h"

namespace mlx::core::metal {

/* Check if the Metal backend is available. */
MLX_API bool is_available();

/* Check if MLX kernels can use the GPU neural accelerators (NAX). */
MLX_API bool is_nax_available();

/** Capture a GPU trace, saving it to an absolute file `path` */
MLX_API void start_capture(std::string path = "");
MLX_API void stop_capture();

/** Get information about the GPU and system settings. */
MLX_API const
    std::unordered_map<std::string, std::variant<std::string, size_t>>&
    device_info();

/* Set a custom path to mlx.metallib. Must be called before any MLX operation.
 */
MLX_API void set_metallib_path(const std::string& path);
MLX_API const std::string& get_metallib_path();

// Process-wide Metal work counters. syncs counts mx::synchronize() calls,
// waits counts host waits on GPU work. Read or reset only while no eval runs.
struct Counters {
  uint64_t dispatches;
  uint64_t commits;
  uint64_t syncs;
  uint64_t waits;
  // Memory barriers the command encoders inserted between dispatches (a
  // dispatch that reads or overwrites what an earlier one of the same encoder
  // touched since the last barrier), and compute command encoders begun. The
  // two together count the points where the GPU must finish what came before:
  // the dependency depth of the encoded work.
  uint64_t barriers{0};
  uint64_t encoders{0};
};
MLX_API Counters counters();
MLX_API void reset();

// A no-copy array over `data`, like array(data, shape, dtype, deleter), whose
// Metal buffer never joins the residency sets: no wired limit
// (set_wired_limit) ever wires it, so its pages stay pageable for as long as
// no GPU command binds the buffer. Use it for a mapping only the CPU stream
// reads (numen-tech/gemma4-qat#1228). If Metal refuses the pointer, or there
// is no Metal backend, this is array(data, shape, dtype, deleter).
// Version: kNonresidentArrayVersion (device.h).
MLX_API array nonresident_array(
    void* data,
    Shape shape,
    Dtype dtype,
    const std::function<void(void*)>& deleter);

// Records the name of every kernel looked up, cached or not, from
// kernel_trace_start() to kernel_trace_stop(), in order with repeats. A harness
// that compares two routes uses it to prove which kernel served an op, since a
// fallback gives a plausible answer too. Process-wide: only one trace at a
// time, and eval() the op inside it. Off, it costs one relaxed atomic load per
// kernel lookup. Without a Metal backend the trace is always empty.
MLX_API void kernel_trace_start();
MLX_API std::vector<std::string> kernel_trace_stop();

// The affine qmv_mma route (ml-explore/mlx#4787, numen-tech/gemma4-qat#1701),
// off by default. set_qmv_mma(true) turns it on for the process as
// MLX_QMV_MMA=1 does; the route is on while either is. A host that switches it
// per model load calls this instead of setenv/unsetenv, which may race another
// thread's dispatch reading the variable. qmv_mma_device() is whether this GPU
// can take the route at all (no NAX, not Apple6, not an Ultra); false without a
// Metal backend. Version: kQmvMmaVersion (device.h).
MLX_API void set_qmv_mma(bool enabled);
MLX_API bool qmv_mma_device();

// The head-dim-512 prefill route (numen-tech/gemma4-qat#1972), off by default.
// set_sdpa_d512_prefill(true) sends a causal head-dim-512 attention of 9 or
// more query rows (fp16/bf16, no array mask, sinks or logsumexp) to the
// blocked d512 path on every GPU but Apple6, NAX included (never the NAX d512
// kernel). Upstream takes it from 1,024 rows, and only without NAX. It does
// not materialize the full [heads x rows x keys] score array the unfused path
// builds. A host that switches it per model load calls this; the decision is
// taken when the op is built, and a call built with it on still runs blocked if
// it is switched off before the call is evaluated. Version:
// kSdpaD512PrefillVersion (device.h).
MLX_API void set_sdpa_d512_prefill(bool enabled);
MLX_API bool sdpa_d512_prefill();

// The quantized-matmul row-stride route (numen-tech/gemma4-qat#1973): off by
// default. set_quantized_row_stride(true) turns it on for the process, as
// MLX_QMM_ROW_STRIDE=1 does (the variable, when set, decides alone): an affine
// 4/8-bit quantized_matmul with an explicit bias then reads a w, scales or
// biases whose rows are a row stride apart (a view of some columns of a wider
// array) in place, on the routes that have an "_rs" kernel, instead of copying
// it. A no-op without the Metal backend. Version: kQuantizedRowStrideVersion
// (device.h).
MLX_API void set_quantized_row_stride(bool enabled);

// The one-pack gather_qmv route (numen-tech/gemma4-qat#2311): off by default.
// set_qmv_gather_p1(true) turns it on for the process, as MLX_QMV_GATHER_P1=1
// does (the variable, when set, decides alone). A gather_qmm call on the
// matrix-vector path (transposed, fewer vectors than the qmv batch limit) in
// an fp mode (mxfp4, nvfp4, mxfp8) whose K misses the fast kernel's alignment
// and whose output size is a multiple of 8 then runs fp_gather_qmv_p1 in place
// of fp_gather_qmv: the same sums in the same order, so the same bits, with
// one unguarded pack read per lane and block where fp_gather_qmv reads its
// last block through clamped loads. A no-op without the Metal backend.
// Version: kQmvGatherP1Version (device.h).
MLX_API void set_qmv_gather_p1(bool enabled);

} // namespace mlx::core::metal
