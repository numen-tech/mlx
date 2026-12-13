// Copyright © 2026 numen-tech

#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/gpu_family.h"
#include "mlx/mlx.h"
#include "mlx/utils.h"

using namespace mlx::core::metal;

// The names below come from classifying every kernel function of mlx.metallib
// by its AIR: a kernel is "MMA" when it calls
// air.simdgroup_matrix_8x8_multiply_accumulate, which the G12 (A13) backend
// compiler cannot lower. is_mma_kernel_name must match all of those (a miss
// lets the kernel reach the compiler, which aborts MTLCompilerService) and may
// match more (NAX kernels, the split-K accumulate).

TEST_CASE("test apple6 MMA kernel names are denied") {
  const std::vector<std::string> mma = {
      "affine_qmm_t_float16_t_gs_128_b_2_hgs_0_alN_1_batch_0_bm_32_bn_32",
      "affine_qmm_t_float16_t_gs_128_b_2_hgs_0_alN_1_batch_0_bm_32_bn_32_ib",
      "affine_qmm_t_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_ib",
      "affine_qmm_n_float16_t_gs_128_b_2_hgs_0_alN_0_batch_0_bm_32_bn_32",
      "affine_qmm_t_splitk_float16_t_gs_128_b_2_hgs_0_alN_1_batch_0_bm_32_bn_32"
      "_nax_false",
      "affine_gather_qmm_t_float16_t_gs_128_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32",
      "affine_gather_qmm_rhs_float16_t_gs_128_b_4_hgs_0_t_1",
      "affine_gather_qmm_n_float16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32",
      "mxfp4_qmm_t_float16_t_gs_32_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64",
      "nvfp4_gather_qmm_t_float16_t_gs_16_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32",
      "affine_qmv_mma_float16_t_gs_64_b_4_wk_4_bn_16_tm_1_ib",
      "mxfp4_qmv_mma_float16_t_gs_32_b_4_wk_8_bn_16_tm_1",
      "affine_qmv_nax_float16_t_gs_64_b_4_wk_8_bn_32",
      "steel_attention_split_float16_bq8_bk32_bd64_wm2_wn2",
      "steel_gemm_fused_nt_float16_float16_bm64_bn64_bk16_wm2_wn2_has_batch_t_"
      "use_out_source_n_do_axpby_n_align_M_t_align_N_t_align_K_t",
      "steel_gemm_splitk_nt_float16_float32_bm32_bn16_bk16_wm2_wn2_MN_taligned_"
      "K_taligned",
      "steel_gemm_block_outmask_bool__opmask_bool__nn_float16_float16_bm32_bn32_"
      "bk16_wm2_wn2_MN_naligned_K_naligned",
      "steel_gather_mm_tn_float16_float16_bm16_bn32_bk16_wm1_wn2",
      "steel_segmented_mm_nn_float16_float16_bm32_bn32_bk16_wm2_wn2",
      "steel_attention_float16_bq32_bk16_bd128_wm4_wn1_maskfloat16",
      "implicit_gemm_conv_2d_float16_bm32_bn32_bk16_wm2_wn2_channel_l_filter_l",
      "implicit_gemm_conv_3d_float16_bm32_bn32_bk16_wm2_wn2",
      "winograd_conv_2d_input_transform_float16_bc32",
      "gated_delta_fused_chunk_float16_t_128_128_16_16_8",
      "gated_delta_fused_nax_float16_t_128_128_16_16_16_16",
      "affine_qmm_t_nax_float16_t_gs_128_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2"
      "_wn_2",
      "steel_gemm_fused_nax_nn_float16_float16",
  };
  for (const auto& name : mma) {
    CAPTURE(name);
    CHECK(is_mma_kernel_name(name));
  }
}

TEST_CASE("test apple6 MMA-free kernel names are allowed") {
  const std::vector<std::string> free = {
      // The quantized vector products the Apple6 route relies on.
      "affine_qmv_fast_float16_t_gs_128_b_2_hgs_0_batch_0_pr_0_r_4",
      "affine_qmv_fast_float16_t_gs_128_b_2_hgs_0_batch_0_pr_0_r_4_ib",
      "affine_qmv_float16_t_gs_128_b_2_hgs_0_batch_0_pr_0_r_4",
      "affine_qmv_wide_float16_t_gs_128_b_2_nv_5_kl_8_batch_0",
      "affine_qmv_wide_float16_t_gs_128_b_2_nv_5_kl_8_batch_0_ib",
      "affine_qmv_wide_rr_float16_t_gs_128_b_2_nv_5_batch_0",
      "affine_qgemm_simt_float16_t_gs_128_b_2_bm_32",
      "affine_qgemm_simt_bfloat16_t_gs_64_b_4_bm_8_ib",
      "affine_qmv_quad_float16_t_gs_128_b_2_d_128_batch_0",
      "affine_sym_qmv_fast_float16_t_gs_128_b_2_hgs_0_batch_0_pr_0_r_4",
      "affine_qvm_float16_t_gs_128_b_4_hgs_0_batch_0",
      "affine_qvm_splitk_float16_t_gs_128_b_4_spk_8",
      "sdpa_split_reduce_float16_t_64",
      "mxfp4_qmv_float16_t_gs_32_b_4_batch_0",
      "affine_dequantize_float16_t_gs_128_b_2",
      "affine_quantize_float16_t_gs_128_b_2",
      // Attention, dense vector products, conv, recurrence, the rest.
      "sdpa_vector_float16_t_256_256_boolmask_qnt_nc_nosinks",
      "sdpa_vector_2pass_1_float16_t_256_256",
      "sdpa_simt_qk_float16_t",
      "sdpa_simt_pv_bfloat16_t",
      "sdpa_simt_softmax",
      "sdpa_blocked_causal_mask_float16",
      "gemv_float16_bm1_bn8_sm1_sn32_tm4_tn4_nc0_axpby0",
      "gemv_wide_float16_nv5_kl32_nc0_axpby0",
      "depthwise_conv_1d_float16",
      "depthwise_conv_2d_float16",
      "seq_gated_delta_float16_t_128_128_16_16_1",
      "n2hadamard_512_float32",
      "rmsfloat16",
      "rope_float16_",
      "block_softmax_float32",
      "gather_frontfloat16_int32_int_2",
      "vn_copyfloat32float16",
      "g2_Selectfloat16",
      "custom_kernel_gated_delta_step",
  };
  for (const auto& name : free) {
    CAPTURE(name);
    CHECK_FALSE(is_mma_kernel_name(name));
  }
}

TEST_CASE("test apple6 typed error carries the prefix") {
  try {
    throw UnsupportedGPUFamilyError("quantized_matmul with 9 rows");
  } catch (const std::runtime_error& e) {
    std::string msg = e.what();
    CHECK(msg.rfind(std::string(kUnsupportedGPUFamilyPrefix), 0) == 0);
    CHECK(msg.find("quantized_matmul with 9 rows") != std::string::npos);
  }
}

TEST_CASE("test apple6 route version is published") {
  // Downstream packages gate their A13 allowlist on this being >= 1, and the
  // wider prefill window (SIMT GEMM, any-length sdpa_vector) on >= 2, and
  // long-query attention being usable (sdpa_simt) on >= 3.
  CHECK(kApple6RouteVersion >= 3);
}

// MLX_DISABLE_NAX (numen-tech/gemma4-qat#1085): the kill switch for a GPU
// generation the NAX kernels are not verified on.
TEST_CASE("test nax gate honours the OS, the generation and MLX_DISABLE_NAX") {
  CHECK(nax_gate(true, 18, false));
  CHECK(nax_gate(true, 19, false));
  CHECK_FALSE(nax_gate(true, 19, true));
  CHECK_FALSE(nax_gate(true, 18, true));
  CHECK_FALSE(nax_gate(true, 17, false));
  CHECK_FALSE(nax_gate(false, 19, false));
}

// MLX_METAL_NAX (numen-tech/gemma4-qat#312): a gen 17 part needs the force, and
// no value reaches an unsupported OS, a GPU below gen 17, or past the kill
// switch.
TEST_CASE("test nax gate honours MLX_METAL_NAX") {
  // Forced on.
  CHECK(nax_gate(true, 17, false, 1));
  CHECK(nax_gate(true, 18, false, 1));
  CHECK(nax_gate(true, 19, false, 1));
  CHECK_FALSE(nax_gate(true, 16, false, 1));
  CHECK_FALSE(nax_gate(true, 15, false, 1));
  CHECK_FALSE(nax_gate(false, 17, false, 1));
  CHECK_FALSE(nax_gate(false, 19, false, 1));
  // The kill switch wins.
  CHECK_FALSE(nax_gate(true, 17, true, 1));
  CHECK_FALSE(nax_gate(true, 19, true, 1));
  // Forced off.
  CHECK_FALSE(nax_gate(true, 19, false, 0));
  CHECK_FALSE(nax_gate(true, 18, false, 0));
  CHECK_FALSE(nax_gate(true, 17, false, 0));
  // Unset keeps the compiled rule.
  CHECK(nax_gate(true, 18, false, -1));
  CHECK_FALSE(nax_gate(true, 17, false, -1));
}

TEST_CASE("test MLX_METAL_NAX reads the whole string") {
  CHECK(mlx::core::env::parse_metal_nax("1") == 1);
  CHECK(mlx::core::env::parse_metal_nax("0") == 0);
  CHECK(mlx::core::env::parse_metal_nax(nullptr) == -1);
  for (auto value :
       {"", "1garbage", "garbage", "2", "-1", "00", "01", "true"}) {
    CAPTURE(value);
    CHECK(mlx::core::env::parse_metal_nax(value) == -1);
  }
}

TEST_CASE("test the switch version says MLX_METAL_NAX is there") {
  // Downstream packages gate their force-on on this being >= 2.
  CHECK(kNaxDisableEnvVersion >= 2);
}

TEST_CASE("test the split-K NAX route version") {
  // Downstream packages assert the 2/4/8-bit split-K NAX route is there, and
  // from 2 the FP16 fall-through to the NAX qmm above 16 rows.
  CHECK(kQmmSplitkNaxVersion >= 2);
}

TEST_CASE("test kernel trace records every lookup while on, and only then") {
  using namespace mlx::core;
  auto dev = mlx::core::Device::gpu;
  auto a = ones({8, 8}, float32, dev);
  auto b = ones({8, 8}, float32, dev);
  eval(a, b);

  // A first lookup and a cached one must both show.
  for (int run = 0; run < 2; ++run) {
    kernel_trace_start();
    auto c = add(a, b, dev);
    eval(c);
    auto names = kernel_trace_stop();
    CAPTURE(run);
    CHECK_FALSE(names.empty());
  }

  // Off: nothing accumulates into the next trace.
  auto d = subtract(a, b, dev);
  eval(d);
  kernel_trace_start();
  auto names = kernel_trace_stop();
  CHECK(names.empty());
}

TEST_CASE(
    "test MLX_QMM_TILE64 picks the 64 x 64 affine qmm on a GPU without NAX") {
  using namespace mlx::core;
  auto dev = mlx::core::Device::gpu;
  auto w = astype(random::normal({1280, 256}), float16, dev);
  auto x = astype(random::normal({512, 256}), float16, dev);
  auto q = quantize(w, 64, 4, "affine", std::nullopt, dev);
  eval(x, q[0], q[1], q[2]);
  // Restores the env and stops the trace on any exit.
  const char* entry = std::getenv("MLX_QMM_TILE64");
  std::optional<std::string> saved =
      entry ? std::optional<std::string>(entry) : std::nullopt;
  struct Restore {
    std::optional<std::string>& saved;
    bool tracing = false;
    ~Restore() {
      if (tracing) {
        kernel_trace_stop();
      }
      if (saved) {
        setenv("MLX_QMM_TILE64", saved->c_str(), 1);
      } else {
        unsetenv("MLX_QMM_TILE64");
      }
    }
  } restore{saved};
  auto names_with = [&](bool on) {
    if (on) {
      setenv("MLX_QMM_TILE64", "1", 1);
    } else {
      unsetenv("MLX_QMM_TILE64");
    }
    kernel_trace_start();
    restore.tracing = true;
    auto y = quantized_matmul(x, q[0], q[1], q[2], true, 64, 4, "affine", dev);
    eval(y);
    restore.tracing = false;
    return kernel_trace_stop();
  };
  auto has_tile64 = [](const std::vector<std::string>& names) {
    for (auto& n : names) {
      if (n.find("_bm_64_bn_64") != std::string::npos) {
        return true;
      }
    }
    return false;
  };
  // 20 x 8 = 160 tiles: under an Ultra part's 1,024.
  auto& d = metal::device(mlx::core::Device::gpu);
  bool ultra = d.get_architecture().back() == 'd';
  CHECK_FALSE(has_tile64(names_with(false)));
  CHECK(
      has_tile64(names_with(true)) ==
      (!is_nax_available() && !d.is_apple6() && !ultra));
}

TEST_CASE(
    "test MLX_GATHER_QMM_TILE64_MIN_ROWS moves the NAX sorted gather's tile") {
  using namespace mlx::core;
  CHECK_EQ(kGatherQmmTile64MinRowsVersion, 1);
  auto dev = mlx::core::Device::gpu;
  // 16 experts, 32 rows each: the sorted kernel, under upstream's 64.
  const int E = 16, R = 32, N = 128, K = 512;
  auto w = astype(random::normal({E, N, K}), float16, dev);
  auto x = astype(random::normal({E * R, 1, K}), float16, dev);
  auto idx = astype(floor_divide(arange(E * R, dev), array(R), dev), uint32);
  auto q = quantize(w, 64, 4, "affine", std::nullopt, dev);
  eval(x, idx, q[0], q[1], q[2]);
  // Restores the env and stops the trace on any exit.
  const char* key = "MLX_GATHER_QMM_TILE64_MIN_ROWS";
  const char* entry = std::getenv(key);
  std::optional<std::string> saved =
      entry ? std::optional<std::string>(entry) : std::nullopt;
  struct Restore {
    const char* key;
    std::optional<std::string>& saved;
    bool tracing = false;
    ~Restore() {
      if (tracing) {
        kernel_trace_stop();
      }
      if (saved) {
        setenv(key, saved->c_str(), 1);
      } else {
        unsetenv(key);
      }
    }
  } restore{key, saved};
  auto run = [&](const char* value) {
    if (value) {
      setenv(key, value, 1);
    } else {
      unsetenv(key);
    }
    kernel_trace_start();
    restore.tracing = true;
    auto y = gather_qmm(
        x,
        q[0],
        q[1],
        q[2],
        std::nullopt,
        idx,
        true,
        64,
        4,
        "affine",
        std::nullopt,
        true,
        dev);
    eval(y);
    restore.tracing = false;
    std::string gather;
    for (auto& n : kernel_trace_stop()) {
      if (n.find("_gather_qmm_rhs_") != std::string::npos) {
        gather = n;
      }
    }
    return std::make_pair(y, gather);
  };
  auto has = [](const std::string& name, const char* part) {
    return name.find(part) != std::string::npos;
  };
  auto [y, name] = run(nullptr);
  REQUIRE_FALSE(name.empty());
  const bool nax = has(name, "_gather_qmm_rhs_nax_");
  CHECK_EQ(nax, is_nax_available());
  // Every value gives the same bits; with NAX the tile follows the count, and
  // a value that is not a count from 1 to 65536 leaves the rule at 64.
  const std::vector<std::pair<const char*, bool>> cases = {
      {"32", true},
      {"1", true},
      {"33", false},
      {"64", false},
      {"0", false},
      {"-32", false},
      {"32x", false},
      {"", false},
      {"65537", false}};
  if (nax) {
    CHECK(has(name, "_bm_32_"));
  }
  for (auto& [value, tile64] : cases) {
    auto [y_v, name_v] = run(value);
    CAPTURE(value);
    CHECK(array_equal(y_v, y).item<bool>());
    if (nax) {
      CHECK(has(name_v, tile64 ? "_bm_64_" : "_bm_32_"));
    } else {
      CHECK_EQ(name_v, name);
    }
  }
}

TEST_CASE("test is_nax_available is off under MLX_DISABLE_NAX") {
  // On a gen < 18 GPU NAX is off either way; on gen >= 18 this run checks that
  // the environment variable reaches the cached decision.
  if (mlx::core::env::disable_nax()) {
    CHECK_FALSE(is_nax_available());
  } else {
    MESSAGE("MLX_DISABLE_NAX not set; run with MLX_DISABLE_NAX=1 to check it");
  }
}
