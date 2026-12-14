// Copyright © 2023-2024 Apple Inc.

// clang-format off
// The precompiled library carries the split-K NAX body (quantized.h): the
// host selects its `_nax_true` kernels only on a GPU with NAX.
#define MLX_QMM_SPLITK_NAX_SOURCE 1
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

///////////////////////////////////////////////////////////////////////////////
// affine_gather_qmv, affine_gather_qmv_fast, affine_gather_qvm,
// affine_quantize, affine_dequantize
///////////////////////////////////////////////////////////////////////////////

#define instantiate_simple(name, type, group_size, bits) \
  instantiate_kernel(   \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0", \
      name,             \
      type,             \
      group_size,       \
      bits,             \
      false)

#define instantiate_simple_all(type, group_size, bits)               \
  instantiate_simple(affine_gather_qmv, type, group_size, bits)      \
  instantiate_simple(affine_gather_qmv_fast, type, group_size, bits) \
  instantiate_simple(affine_gather_qvm, type, group_size, bits)      \
  instantiate_simple(affine_quantize, type, group_size, bits)        \
  instantiate_simple(affine_dequantize, type, group_size, bits)

///////////////////////////////////////////////////////////////////////////////
// affine_qmm_t, affine_qmm_t_splitk, affine_gather_qmm_t, affine_qmm_n,
// affine_gather_qmm_n
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmm(name, type, group_size, bits, aligned_n, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_" #batched "_bm_32_bn_32", \
      name,       \
      type,       \
      group_size, \
      bits,       \
      false,      \
      aligned_n,  \
      batched,    \
      32,         \
      32,         \
      32)

#define instantiate_qmm_aligned(name, type, group_size, bits) \
  instantiate_qmm(name, type, group_size, bits, 0, 0)         \
  instantiate_qmm(name, type, group_size, bits, 1, 0)

#define instantiate_qmm_batched(name, type, group_size, bits) \
  instantiate_qmm(name, type, group_size, bits, 0, 0)         \
  instantiate_qmm(name, type, group_size, bits, 0, 1)

#define instantiate_qmm_aligned_batched(name, type, group_size, bits) \
  instantiate_qmm(name, type, group_size, bits, 0, 0)                 \
  instantiate_qmm(name, type, group_size, bits, 0, 1)                 \
  instantiate_qmm(name, type, group_size, bits, 1, 0)                 \
  instantiate_qmm(name, type, group_size, bits, 1, 1)

// Fork: affine_qmm_t_splitk is instantiated with the fork variants below,
// under names that carry its NAX flag (the same specialization cannot be
// instantiated under two names).
#define instantiate_qmm_all(type, group_size, bits) \
  instantiate_qmm_aligned_batched(affine_qmm_t, type, group_size, bits) \
  instantiate_qmm_aligned(affine_gather_qmm_t, type, group_size, bits)  \
  instantiate_qmm_batched(affine_qmm_n, type, group_size, bits)         \
  instantiate_qmm(affine_gather_qmm_n, type, group_size, bits, 0, 0)

///////////////////////////////////////////////////////////////////////////////
// affine_qmv, affine_qmv_fast
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmv(name, type, group_size, bits, batched, partial_rows) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_pr_" #partial_rows "_r_4", \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      batched,        \
      partial_rows,   \
      4)

#define instantiate_qmv_batched(name, type, group_size, bits, partial_rows) \
  instantiate_qmv(name, type, group_size, bits, 0, partial_rows)            \
  instantiate_qmv(name, type, group_size, bits, 1, partial_rows)

#define instantiate_qmv_all(type, group_size, bits)                   \
  instantiate_qmv_batched(affine_qmv, type, group_size, bits, 0)      \
  instantiate_qmv_batched(affine_qmv_fast, type, group_size, bits, 0) \
  instantiate_qmv_batched(affine_qmv_fast, type, group_size, bits, 1)

///////////////////////////////////////////////////////////////////////////////
// affine_qvm
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qvm(name, type, group_size, bits, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      batched)

#define instantiate_qvm_all(type, group_size, bits)       \
  instantiate_qvm(affine_qvm, type, group_size, bits, 0)  \
  instantiate_qvm(affine_qvm, type, group_size, bits, 1)

///////////////////////////////////////////////////////////////////////////////
// affine_qvm_splitk
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qvm_splitk(name, type, group_size, bits, split_k) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_spk_" #split_k, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      split_k)

#define instantiate_qvm_splitk_all(type, group_size, bits)              \
  instantiate_qvm_splitk(affine_qvm_splitk, type, group_size, bits, 8)  \
  instantiate_qvm_splitk(affine_qvm_splitk, type, group_size, bits, 32)

///////////////////////////////////////////////////////////////////////////////
// affine_gather_qmm_rhs
///////////////////////////////////////////////////////////////////////////////

#define instantiate_grouped_qmm(name, type, group_size, bits, transpose) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_t_" #transpose, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      false,          \
      transpose)

#define instantiate_grouped_qmm_all(type, group_size, bits)                 \
  instantiate_grouped_qmm(affine_gather_qmm_rhs, type, group_size, bits, 0) \
  instantiate_grouped_qmm(affine_gather_qmm_rhs, type, group_size, bits, 1)

///////////////////////////////////////////////////////////////////////////////
// affine_qmv_quad
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmv_quad(name, type, group_size, bits, d, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_d_" #d "_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      d,              \
      batched)

#define instantiate_qmv_quad_batched(name, type, group_size, bits, d) \
  instantiate_qmv_quad(name, type, group_size, bits, d, 0)            \
  instantiate_qmv_quad(name, type, group_size, bits, d, 1)

#define instantiate_qmv_quad_all(type, group_size, bits)                    \
  instantiate_qmv_quad_batched(affine_qmv_quad, type, group_size, bits, 64) \
  instantiate_qmv_quad_batched(affine_qmv_quad, type, group_size, bits, 128)

///////////////////////////////////////////////////////////////////////////////
// affine_qmv_wide
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmv_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_kl_" #k_lanes "_batch_" #batched, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      vecs_per_tg,    \
      k_lanes,        \
      batched)

#define instantiate_qmv_wide_batched(name, type, group_size, bits, vecs_per_tg, k_lanes) \
  instantiate_qmv_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, 0)            \
  instantiate_qmv_wide(name, type, group_size, bits, vecs_per_tg, k_lanes, 1)

#define instantiate_qmv_wide_all(type, group_size, bits)                      \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 2, 8) \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 3, 8) \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 4, 8) \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 5, 8) \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 6, 8) \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 7, 8) \
  instantiate_qmv_wide_batched(affine_qmv_wide, type, group_size, bits, 8, 8)

///////////////////////////////////////////////////////////////////////////////
// affine_qmv_mma
///////////////////////////////////////////////////////////////////////////////

#define instantiate_qmv_mma(name, type, group_size, bits, wk, bn, tm) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_wk_" #wk "_bn_" #bn "_tm_" #tm, \
      name,           \
      type,           \
      group_size,     \
      bits,           \
      wk,             \
      bn,             \
      tm)

#define instantiate_qmv_mma_all(type, group_size, bits)               \
  instantiate_qmv_mma(affine_qmv_mma, type, group_size, bits, 4, 16, 1) \
  instantiate_qmv_mma(affine_qmv_mma, type, group_size, bits, 4, 16, 2) \
  instantiate_qmv_mma(affine_qmv_mma, type, group_size, bits, 4, 32, 1)

///////////////////////////////////////////////////////////////////////////////
// Instantiation
///////////////////////////////////////////////////////////////////////////////

#define instantiate_quantized_all(type, group_size, bits) \
  instantiate_qmm_all(type, group_size, bits)             \
  instantiate_qmv_all(type, group_size, bits)             \
  instantiate_qvm_all(type, group_size, bits)             \
  instantiate_qvm_splitk_all(type, group_size, bits)      \
  instantiate_simple_all(type, group_size, bits)          \
  instantiate_grouped_qmm_all(type, group_size, bits)     \
  instantiate_qmv_quad_all(type, group_size, bits)        \
  instantiate_qmv_wide_all(type, group_size, bits)

#define instantiate_quantized_all_bits(type, group_size) \
  instantiate_quantized_all(type, group_size, 1)         \
  instantiate_quantized_all(type, group_size, 2)         \
  instantiate_quantized_all(type, group_size, 3)         \
  instantiate_quantized_all(type, group_size, 4)         \
  instantiate_quantized_all(type, group_size, 5)         \
  instantiate_quantized_all(type, group_size, 6)         \
  instantiate_quantized_all(type, group_size, 8)         \
  instantiate_qmv_mma_all(type, group_size, 2)           \
  instantiate_qmv_mma_all(type, group_size, 3)           \
  instantiate_qmv_mma_all(type, group_size, 4)           \
  instantiate_qmv_mma_all(type, group_size, 5)           \
  instantiate_qmv_mma_all(type, group_size, 6)           \
  instantiate_qmv_mma_all(type, group_size, 8)

#define instantiate_quantized_all_groups(type) \
  instantiate_quantized_all_bits(type, 32)     \
  instantiate_quantized_all_bits(type, 64)     \
  instantiate_quantized_all_bits(type, 128)

instantiate_quantized_all_groups(float)
instantiate_quantized_all_groups(float16_t)
instantiate_quantized_all_groups(bfloat16_t)

///////////////////////////////////////////////////////////////////////////////
// Fork variants (numen-tech/mlx). Each name is upstream's name for the kernel
// plus the fork's suffix, as quantized.cpp builds it. Defaulted template
// arguments are spelled out up to the fork's trailing ones. The 3/5/6-bit
// implied-bias variants exist in JIT builds only.
///////////////////////////////////////////////////////////////////////////////

// "_ib": implied-bias twins, 1/2/4/8-bit.
#define instantiate_ib_simple(name, type, group_size, bits) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_ib", \
      name, type, group_size, bits, false, true)

#define instantiate_ib_qmv(name, type, group_size, bits, batched, partial_rows) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_pr_" #partial_rows "_r_4_ib", \
      name, type, group_size, bits, false, batched, partial_rows, 4, true)

#define instantiate_ib_qvm(type, group_size, bits, batched) \
  instantiate_kernel( \
      "affine_qvm_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_ib", \
      affine_qvm, type, group_size, bits, false, batched, true)

#define instantiate_ib_qmm(name, type, group_size, bits, aligned_n, batched, bm) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_" #batched "_bm_" #bm "_bn_" #bm "_ib", \
      name, type, group_size, bits, false, aligned_n, batched, bm, 32, bm, true)

#define instantiate_ib_quad(type, group_size, bits, d, batched) \
  instantiate_kernel( \
      "affine_qmv_quad_" #type "_gs_" #group_size "_b_" #bits "_d_" #d "_batch_" #batched "_ib", \
      affine_qmv_quad, type, group_size, bits, d, batched, true)

#define instantiate_ib_wide(type, group_size, bits, vecs_per_tg, batched) \
  instantiate_kernel( \
      "affine_qmv_wide_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_kl_8_batch_" #batched "_ib", \
      affine_qmv_wide, type, group_size, bits, vecs_per_tg, 8, batched, true)

#define instantiate_ib_wide_batched(type, group_size, bits, vecs_per_tg) \
  instantiate_ib_wide(type, group_size, bits, vecs_per_tg, 0)            \
  instantiate_ib_wide(type, group_size, bits, vecs_per_tg, 1)

#define instantiate_ib_qvm_splitk(type, group_size, bits, split_k) \
  instantiate_kernel( \
      "affine_qvm_splitk_" #type "_gs_" #group_size "_b_" #bits "_spk_" #split_k "_ib", \
      affine_qvm_splitk, type, group_size, bits, split_k, true)

// The transposed sorted gather a one-row-per-expert MoE layer takes
// (gemma4-qat#1833).
#define instantiate_ib_gather_rhs(type, group_size, bits) \
  instantiate_kernel( \
      "affine_gather_qmm_rhs_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_t_1_ib", \
      affine_gather_qmm_rhs, type, group_size, bits, false, true, 16, 32, 32, 1, 2, true)

#define instantiate_ib_all(type, group_size, bits)                           \
  instantiate_ib_simple(affine_dequantize, type, group_size, bits)           \
  instantiate_ib_simple(affine_gather_qmv_fast, type, group_size, bits)      \
  instantiate_ib_simple(affine_gather_qmv, type, group_size, bits)           \
  instantiate_ib_gather_rhs(type, group_size, bits)                          \
  instantiate_ib_qmv(affine_qmv_fast, type, group_size, bits, 0, 0)          \
  instantiate_ib_qmv(affine_qmv_fast, type, group_size, bits, 0, 1)          \
  instantiate_ib_qmv(affine_qmv_fast, type, group_size, bits, 1, 0)          \
  instantiate_ib_qmv(affine_qmv_fast, type, group_size, bits, 1, 1)          \
  instantiate_ib_qmv(affine_qmv, type, group_size, bits, 0, 0)               \
  instantiate_ib_qmv(affine_qmv, type, group_size, bits, 1, 0)               \
  instantiate_ib_qvm(type, group_size, bits, 0)                              \
  instantiate_ib_qvm(type, group_size, bits, 1)                              \
  instantiate_ib_qmm(affine_qmm_n, type, group_size, bits, 0, 0, 32)         \
  instantiate_ib_qmm(affine_qmm_n, type, group_size, bits, 0, 1, 32)         \
  instantiate_ib_qmm(affine_qmm_t, type, group_size, bits, 0, 0, 32)         \
  instantiate_ib_qmm(affine_qmm_t, type, group_size, bits, 0, 1, 32)         \
  instantiate_ib_qmm(affine_qmm_t, type, group_size, bits, 1, 0, 32)         \
  instantiate_ib_qmm(affine_qmm_t, type, group_size, bits, 1, 1, 32)         \
  instantiate_ib_quad(type, group_size, bits, 64, 0)                         \
  instantiate_ib_quad(type, group_size, bits, 64, 1)                         \
  instantiate_ib_quad(type, group_size, bits, 128, 0)                        \
  instantiate_ib_quad(type, group_size, bits, 128, 1)                        \
  instantiate_ib_wide_batched(type, group_size, bits, 2)                     \
  instantiate_ib_wide_batched(type, group_size, bits, 3)                     \
  instantiate_ib_wide_batched(type, group_size, bits, 4)                     \
  instantiate_ib_wide_batched(type, group_size, bits, 5)                     \
  instantiate_ib_wide_batched(type, group_size, bits, 6)                     \
  instantiate_ib_wide_batched(type, group_size, bits, 7)                     \
  instantiate_ib_qvm_splitk(type, group_size, bits, 8)                       \
  instantiate_ib_qvm_splitk(type, group_size, bits, 32)

// The split-K qmm: every affine name carries its NAX flag. The NAX body
// exists for float / float16 at 2/4/8 bits (numen-tech/gemma4-qat#315).
#define instantiate_splitk_qmm(type, group_size, bits, aligned_n, nax) \
  instantiate_kernel( \
      "affine_qmm_t_splitk_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_0_bm_32_bn_32_nax_" #nax, \
      affine_qmm_t_splitk, type, group_size, bits, false, aligned_n, false, 32, 32, 32, false, nax)

#define instantiate_splitk_qmm_ib(type, group_size, bits, aligned_n, nax) \
  instantiate_kernel( \
      "affine_qmm_t_splitk_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_0_bm_32_bn_32_nax_" #nax "_ib", \
      affine_qmm_t_splitk, type, group_size, bits, false, aligned_n, false, 32, 32, 32, true, nax)

#define instantiate_splitk_qmm_all(type, group_size, bits)       \
  instantiate_splitk_qmm(type, group_size, bits, 0, false)       \
  instantiate_splitk_qmm(type, group_size, bits, 1, false)

#define instantiate_splitk_qmm_ib_all(type, group_size, bits)    \
  instantiate_splitk_qmm_ib(type, group_size, bits, 0, false)    \
  instantiate_splitk_qmm_ib(type, group_size, bits, 1, false)

#define instantiate_splitk_qmm_nax_all(type, group_size, bits)   \
  instantiate_splitk_qmm(type, group_size, bits, 0, true)        \
  instantiate_splitk_qmm(type, group_size, bits, 1, true)        \
  instantiate_splitk_qmm_ib(type, group_size, bits, 0, true)     \
  instantiate_splitk_qmm_ib(type, group_size, bits, 1, true)

// affine_qmv_mma's implied-bias twin (gemma4-qat#1701).
#define instantiate_qmv_mma_ib(type, group_size, bits, wk, bn, tm) \
  instantiate_kernel( \
      "affine_qmv_mma_" #type "_gs_" #group_size "_b_" #bits "_wk_" #wk "_bn_" #bn "_tm_" #tm "_ib", \
      affine_qmv_mma, type, group_size, bits, wk, bn, tm, true)

#define instantiate_qmv_mma_ib_all(type, group_size, bits)   \
  instantiate_qmv_mma_ib(type, group_size, bits, 4, 16, 1)   \
  instantiate_qmv_mma_ib(type, group_size, bits, 4, 16, 2)   \
  instantiate_qmv_mma_ib(type, group_size, bits, 4, 32, 1)

// 64 x 64 output tiles (MLX_QMM_TILE64, gemma4-qat#1695): transposed,
// non-batched, 4/8-bit.
#define instantiate_tile64(type, group_size, bits, aligned_n) \
  instantiate_kernel( \
      "affine_qmm_t_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_0_bm_64_bn_64", \
      affine_qmm_t, type, group_size, bits, false, aligned_n, false, 64, 32, 64) \
  instantiate_ib_qmm(affine_qmm_t, type, group_size, bits, aligned_n, 0, 64)

// "_rs": row-stride twins (quantized.cpp use_row_stride, gemma4-qat#1973),
// 4/8-bit with an explicit bias.
#define instantiate_rs_qmv(name, type, group_size, bits, batched, partial_rows) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_pr_" #partial_rows "_r_4_rs", \
      name, type, group_size, bits, false, batched, partial_rows, 4, false, true)

#define instantiate_rs_qvm(type, group_size, bits, batched) \
  instantiate_kernel( \
      "affine_qvm_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_batch_" #batched "_rs", \
      affine_qvm, type, group_size, bits, false, batched, false, true)

#define instantiate_rs_qmm(name, type, group_size, bits, aligned_n, batched) \
  instantiate_kernel( \
      #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs_0_alN_" #aligned_n "_batch_" #batched "_bm_32_bn_32_rs", \
      name, type, group_size, bits, false, aligned_n, batched, 32, 32, 32, false, true)

#define instantiate_rs_wide(type, group_size, bits, vecs_per_tg, batched) \
  instantiate_kernel( \
      "affine_qmv_wide_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_kl_8_batch_" #batched "_rs", \
      affine_qmv_wide, type, group_size, bits, vecs_per_tg, 8, batched, false, true)

#define instantiate_rs_wide_batched(type, group_size, bits, vecs_per_tg) \
  instantiate_rs_wide(type, group_size, bits, vecs_per_tg, 0)            \
  instantiate_rs_wide(type, group_size, bits, vecs_per_tg, 1)

#define instantiate_rs_wide_rr(type, group_size, bits, vecs_per_tg, batched) \
  instantiate_kernel( \
      "affine_qmv_wide_rr_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_batch_" #batched "_rs", \
      affine_qmv_wide_rr, type, group_size, bits, vecs_per_tg, batched, false, true)

#define instantiate_rs_wide_rr_batched(type, group_size, bits, vecs_per_tg) \
  instantiate_rs_wide_rr(type, group_size, bits, vecs_per_tg, 0)            \
  instantiate_rs_wide_rr(type, group_size, bits, vecs_per_tg, 1)

#define instantiate_rs_qvm_splitk(type, group_size, bits, split_k) \
  instantiate_kernel( \
      "affine_qvm_splitk_" #type "_gs_" #group_size "_b_" #bits "_spk_" #split_k "_rs", \
      affine_qvm_splitk, type, group_size, bits, split_k, false, true)

#define instantiate_rs_all(type, group_size, bits)                           \
  instantiate_rs_qmv(affine_qmv_fast, type, group_size, bits, 0, 0)          \
  instantiate_rs_qmv(affine_qmv_fast, type, group_size, bits, 0, 1)          \
  instantiate_rs_qmv(affine_qmv_fast, type, group_size, bits, 1, 0)          \
  instantiate_rs_qmv(affine_qmv_fast, type, group_size, bits, 1, 1)          \
  instantiate_rs_qmv(affine_qmv, type, group_size, bits, 0, 0)               \
  instantiate_rs_qmv(affine_qmv, type, group_size, bits, 1, 0)               \
  instantiate_rs_qvm(type, group_size, bits, 0)                              \
  instantiate_rs_qvm(type, group_size, bits, 1)                              \
  instantiate_rs_qmm(affine_qmm_n, type, group_size, bits, 0, 0)             \
  instantiate_rs_qmm(affine_qmm_n, type, group_size, bits, 0, 1)             \
  instantiate_rs_qmm(affine_qmm_t, type, group_size, bits, 0, 0)             \
  instantiate_rs_qmm(affine_qmm_t, type, group_size, bits, 0, 1)             \
  instantiate_rs_qmm(affine_qmm_t, type, group_size, bits, 1, 0)             \
  instantiate_rs_qmm(affine_qmm_t, type, group_size, bits, 1, 1)             \
  instantiate_rs_wide_batched(type, group_size, bits, 2)                     \
  instantiate_rs_wide_batched(type, group_size, bits, 3)                     \
  instantiate_rs_wide_batched(type, group_size, bits, 4)                     \
  instantiate_rs_wide_batched(type, group_size, bits, 5)                     \
  instantiate_rs_wide_batched(type, group_size, bits, 6)                     \
  instantiate_rs_wide_batched(type, group_size, bits, 7)                     \
  instantiate_rs_wide_rr_batched(type, group_size, bits, 2)                  \
  instantiate_rs_wide_rr_batched(type, group_size, bits, 3)                  \
  instantiate_rs_wide_rr_batched(type, group_size, bits, 4)                  \
  instantiate_rs_wide_rr_batched(type, group_size, bits, 5)                  \
  instantiate_rs_qvm_splitk(type, group_size, bits, 8)                       \
  instantiate_rs_qvm_splitk(type, group_size, bits, 32)

// Bias-free (symmetric) decode kernels, 1- and 2-bit (gemma4-qat#179).
#define instantiate_sym_all(type, group_size, bits)                          \
  instantiate_qmv_batched(affine_sym_qmv, type, group_size, bits, 0)         \
  instantiate_qmv_batched(affine_sym_qmv_fast, type, group_size, bits, 0)    \
  instantiate_qmv_batched(affine_sym_qmv_fast, type, group_size, bits, 1)

// Row-reuse qmv_wide (gemma4-qat#313): 2/4/8-bit, 2 to 5 vectors a tile.
#define instantiate_wide_rr(type, group_size, bits, vecs_per_tg, batched) \
  instantiate_kernel( \
      "affine_qmv_wide_rr_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_batch_" #batched, \
      affine_qmv_wide_rr, type, group_size, bits, vecs_per_tg, batched) \
  instantiate_kernel( \
      "affine_qmv_wide_rr_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_batch_" #batched "_ib", \
      affine_qmv_wide_rr, type, group_size, bits, vecs_per_tg, batched, true)

#define instantiate_wide_rr_all(type, group_size, bits) \
  instantiate_wide_rr(type, group_size, bits, 2, 0)     \
  instantiate_wide_rr(type, group_size, bits, 2, 1)     \
  instantiate_wide_rr(type, group_size, bits, 3, 0)     \
  instantiate_wide_rr(type, group_size, bits, 3, 1)     \
  instantiate_wide_rr(type, group_size, bits, 4, 0)     \
  instantiate_wide_rr(type, group_size, bits, 4, 1)     \
  instantiate_wide_rr(type, group_size, bits, 5, 0)     \
  instantiate_wide_rr(type, group_size, bits, 5, 1)

// The Apple6 SIMT quantized GEMM (gemma4-qat#991): three tiles by the number
// of rows, 2/4/8-bit.
#define instantiate_qgemm_simt(type, group_size, bits, BM, BN, TM) \
  instantiate_kernel( \
      "affine_qgemm_simt_" #type "_gs_" #group_size "_b_" #bits "_bm_" #BM, \
      affine_qgemm_simt, type, group_size, bits, BM, BN, 32, TM, 4) \
  instantiate_kernel( \
      "affine_qgemm_simt_" #type "_gs_" #group_size "_b_" #bits "_bm_" #BM "_ib", \
      affine_qgemm_simt, type, group_size, bits, BM, BN, 32, TM, 4, true)

#define instantiate_qgemm_simt_all(type, group_size, bits)    \
  instantiate_qgemm_simt(type, group_size, bits, 8, 128, 2)   \
  instantiate_qgemm_simt(type, group_size, bits, 16, 128, 4)  \
  instantiate_qgemm_simt(type, group_size, bits, 32, 64, 4)

#define instantiate_fork_248(type, group_size, bits)      \
  instantiate_wide_rr_all(type, group_size, bits)         \
  instantiate_qgemm_simt_all(type, group_size, bits)      \
  instantiate_qmv_mma_ib_all(type, group_size, bits)

#define instantiate_fork_48(type, group_size, bits)       \
  instantiate_rs_all(type, group_size, bits)              \
  instantiate_tile64(type, group_size, bits, 0)           \
  instantiate_tile64(type, group_size, bits, 1)

#define instantiate_fork_group(type, group_size)          \
  instantiate_ib_all(type, group_size, 1)                 \
  instantiate_ib_all(type, group_size, 2)                 \
  instantiate_ib_all(type, group_size, 4)                 \
  instantiate_ib_all(type, group_size, 8)                 \
  instantiate_splitk_qmm_ib_all(type, group_size, 1)      \
  instantiate_splitk_qmm_ib_all(type, group_size, 2)      \
  instantiate_splitk_qmm_ib_all(type, group_size, 4)      \
  instantiate_splitk_qmm_ib_all(type, group_size, 8)      \
  instantiate_splitk_qmm_all(type, group_size, 1)         \
  instantiate_splitk_qmm_all(type, group_size, 2)         \
  instantiate_splitk_qmm_all(type, group_size, 3)         \
  instantiate_splitk_qmm_all(type, group_size, 4)         \
  instantiate_splitk_qmm_all(type, group_size, 5)         \
  instantiate_splitk_qmm_all(type, group_size, 6)         \
  instantiate_splitk_qmm_all(type, group_size, 8)         \
  instantiate_sym_all(type, group_size, 1)                \
  instantiate_sym_all(type, group_size, 2)                \
  instantiate_fork_248(type, group_size, 2)               \
  instantiate_fork_248(type, group_size, 4)               \
  instantiate_fork_248(type, group_size, 8)               \
  instantiate_fork_48(type, group_size, 4)                \
  instantiate_fork_48(type, group_size, 8)

#define instantiate_fork_nax_group(type, group_size)      \
  instantiate_splitk_qmm_nax_all(type, group_size, 2)     \
  instantiate_splitk_qmm_nax_all(type, group_size, 4)     \
  instantiate_splitk_qmm_nax_all(type, group_size, 8)

#define instantiate_fork(type)        \
  instantiate_fork_group(type, 32)    \
  instantiate_fork_group(type, 64)    \
  instantiate_fork_group(type, 128)

#define instantiate_fork_nax(type)       \
  instantiate_fork_nax_group(type, 32)   \
  instantiate_fork_nax_group(type, 64)   \
  instantiate_fork_nax_group(type, 128)

instantiate_fork(float)
instantiate_fork(float16_t)
instantiate_fork(bfloat16_t)
instantiate_fork_nax(float)
instantiate_fork_nax(float16_t)
// clang-format on
