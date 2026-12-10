// Copyright © 2026 numen-tech

// Attention for long queries without SIMD-group matrices: the Apple6 (A13 /
// G12) route's unmasked full attention (numen-tech/gemma4-qat#2821). Per
// (batch, head) and per chunk of query rows the host launches three kernels:
//
//   sdpa_simt_qk       scores = scale * Q K^T, fp32, into a scratch [L, N]
//   sdpa_simt_softmax  a row softmax of the scratch buffer in place
//   sdpa_simt_pv       out = P V, cast to the output type
//
// The two products are one register-blocked SIMT GEMM in the shape of
// affine_qgemm_simt (quantized.h): 128 threads, a BM x BN output tile, a 4 x 4
// accumulator block per thread, BK columns of each operand staged in
// threadgroup memory per step. sdpa_vector, which the route used for every
// query length before, spends a whole 1024-thread group per query row.
//
// Numerics are sdpa_vector's contract: the query is scaled first, the dot
// products, the softmax and the weighted value sum accumulate in fp32, a row
// whose weights sum to zero gives zeros, and the output is cast once. The order
// of summation differs, so results agree to rounding, not bit for bit.

#include <metal_simdgroup>

using namespace metal;

// y[M, N] = (alpha * a[M, K]) * b, with b [N, K] rows (b_cols = false: y = a
// b^T) or b [K, N] (b_cols = true: y = a b). All three are row-contiguous. M, N
// and K need no alignment: rows and columns past the end are clamped for the
// reads and not written, and the last K slice is padded with zeros. Each
// operand holds fewer than 2^32 elements (the host checks), so the indices fit
// a uint.
template <
    typename TA,
    typename TB,
    typename TY,
    int BM,
    int BN,
    int BK,
    int TM,
    int TN,
    bool b_cols>
[[kernel]] void sdpa_simt_gemm(
    const device TA* a [[buffer(0)]],
    const device TB* b [[buffer(1)]],
    device TY* y [[buffer(2)]],
    const constant int& K_ [[buffer(3)]],
    const constant int& N_ [[buffer(4)]],
    const constant int& M_ [[buffer(5)]],
    const constant float& alpha [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  constexpr uint NT = 128;
  static_assert((BM / TM) * (BN / TN) == NT, "tile does not match 128 threads");
  static_assert(TN == 4 && TM == 4, "register block is 4x4");
  static_assert(NT % BM == 0 && BK % (NT / BM) == 0, "a tile split");
  static_assert(NT % BN == 0 && BK % (NT / BN) == 0, "b tile split");

  // float4 storage keeps both tiles 16-byte aligned for the vector reads.
  threadgroup float4 as4[BK * BM / 4];
  threadgroup float4 bs4[BK * BN / 4];
  threadgroup float* As = (threadgroup float*)as4;
  threadgroup float* Bs = (threadgroup float*)bs4;

  const uint K = uint(K_);
  const uint N = uint(N_);
  const uint M = uint(M_);
  const uint m0 = tid.y * uint(BM);
  const uint n0 = tid.x * uint(BN);

  constexpr uint TNC = uint(BN / TN);
  const uint tn = lid % TNC;
  const uint tm = lid / TNC;

  // a tile: thread (xm, xs) stages row xm, columns [xs * XKP, (xs + 1) * XKP)
  // of the slice, as As[k][m].
  constexpr uint XSEG = NT / uint(BM);
  constexpr uint XKP = uint(BK) / XSEG;
  const uint xm = lid % uint(BM);
  const uint xs = lid / uint(BM);
  const device TA* arow = a + min(m0 + xm, M - 1) * K;

  // b tile: thread (wn, ws) stages output column wn, slice columns
  // [ws * WKP, (ws + 1) * WKP), as Bs[k][n].
  constexpr uint WSEG = NT / uint(BN);
  constexpr uint WKP = uint(BK) / WSEG;
  const uint wn = lid % uint(BN);
  const uint ws = lid / uint(BN);
  const uint bn = min(n0 + wn, N - 1);

  float acc[TM][TN];
#pragma unroll
  for (uint i = 0; i < uint(TM); i++) {
#pragma unroll
    for (uint j = 0; j < uint(TN); j++) {
      acc[i][j] = 0;
    }
  }

  for (uint k0 = 0; k0 < K; k0 += uint(BK)) {
#pragma unroll
    for (uint i = 0; i < XKP; i++) {
      // The index is clamped before the read, so a last slice that runs past K
      // never reads outside the operand; the padding is zeroed after it.
      const uint k = k0 + xs * XKP + i;
      const float av = static_cast<float>(arow[min(k, K - 1)]);
      As[(xs * XKP + i) * uint(BM) + xm] = k < K ? alpha * av : 0.0f;
    }
#pragma unroll
    for (uint i = 0; i < WKP; i++) {
      const uint k = k0 + ws * WKP + i;
      const uint kc = min(k, K - 1);
      float bvl;
      if constexpr (b_cols) {
        bvl = static_cast<float>(b[kc * N + bn]);
      } else {
        bvl = static_cast<float>(b[bn * K + kc]);
      }
      Bs[(ws * WKP + i) * uint(BN) + wn] = k < K ? bvl : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0; kk < uint(BK); kk++) {
      const float4 av =
          *(const threadgroup float4*)(As + kk * uint(BM) + tm * 4);
      const float4 bv =
          *(const threadgroup float4*)(Bs + kk * uint(BN) + tn * 4);
      acc[0][0] = fma(av.x, bv.x, acc[0][0]);
      acc[0][1] = fma(av.x, bv.y, acc[0][1]);
      acc[0][2] = fma(av.x, bv.z, acc[0][2]);
      acc[0][3] = fma(av.x, bv.w, acc[0][3]);
      acc[1][0] = fma(av.y, bv.x, acc[1][0]);
      acc[1][1] = fma(av.y, bv.y, acc[1][1]);
      acc[1][2] = fma(av.y, bv.z, acc[1][2]);
      acc[1][3] = fma(av.y, bv.w, acc[1][3]);
      acc[2][0] = fma(av.z, bv.x, acc[2][0]);
      acc[2][1] = fma(av.z, bv.y, acc[2][1]);
      acc[2][2] = fma(av.z, bv.z, acc[2][2]);
      acc[2][3] = fma(av.z, bv.w, acc[2][3]);
      acc[3][0] = fma(av.w, bv.x, acc[3][0]);
      acc[3][1] = fma(av.w, bv.y, acc[3][1]);
      acc[3][2] = fma(av.w, bv.z, acc[3][2]);
      acc[3][3] = fma(av.w, bv.w, acc[3][3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

#pragma unroll
  for (uint i = 0; i < uint(TM); i++) {
    const uint m = m0 + tm * uint(TM) + i;
    if (m < M) {
#pragma unroll
      for (uint j = 0; j < uint(TN); j++) {
        const uint n = n0 + tn * uint(TN) + j;
        if (n < N) {
          y[m * N + n] = static_cast<TY>(acc[i][j]);
        }
      }
    }
  }
}

// Row softmax of scores[M, N] in place, fp32. One simdgroup per row: lane l
// owns columns l, l + 32, ... A score of -inf weighs zero, and a row with no
// weight at all stays zero (as sdpa_vector leaves its sum).
[[kernel]] void sdpa_simt_softmax(
    device float* scores [[buffer(0)]],
    const constant int& N_ [[buffer(1)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint N = uint(N_);
  device float* row = scores + tid.y * N;
  float mx = -3.4028234e38f;
  for (uint i = simd_lid; i < N; i += 32) {
    mx = max(mx, row[i]);
  }
  mx = simd_max(mx);
  float sum = 0;
  for (uint i = simd_lid; i < N; i += 32) {
    const float e = row[i] > -INFINITY ? fast::exp(row[i] - mx) : 0.0f;
    row[i] = e;
    sum += e;
  }
  sum = simd_sum(sum);
  const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
  for (uint i = simd_lid; i < N; i += 32) {
    row[i] = row[i] * inv;
  }
}
