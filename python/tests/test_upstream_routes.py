# Copyright © 2026 Apple Inc.

# The upstream routes the fork carries off by default (kUpstreamRoutesVersion,
# numen-tech/gemma4-qat#1696): each test proves by the kernel trace that the
# default call keeps the fork's route and that the switch takes upstream's, and
# checks the switched result against a float32 reference.

import os
import subprocess
import sys
import textwrap
import unittest
from contextlib import contextmanager

import mlx.core as mx
import mlx_tests


@contextmanager
def env(name, value):
    old = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old


def traced(fn):
    mx.metal._kernel_trace_start()
    try:
        out = fn()
        mx.eval(out)
    finally:
        names = mx.metal._kernel_trace_stop()
    return out, names


def rel_err(got, expected):
    got = got.astype(mx.float32)
    expected = expected.astype(mx.float32)
    return (mx.abs(got - expected).max() / mx.abs(expected).max()).item()


@unittest.skipIf(not mx.metal.is_available(), "requires Metal")
class TestUpstreamRoutes(mlx_tests.MLXTestCase):
    def setUp(self):
        super().setUp()
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        self.apple6 = os.environ.get("MLX_FORCE_GPU_FAMILY") == "apple6"
        if self.apple6:
            self.skipTest("Apple6 takes none of these routes")
        self.nax = mx.metal.is_nax_available()
        arch = mx.metal.device_info()["architecture"]
        self.ultra = arch.endswith("d")
        digits = "".join(c for c in arch.rsplit("g", 1)[-1] if c.isdigit())
        self.gen = int(digits) if digits else 0

    def _qmm(self, x, wq, scales, biases=None, **kw):
        return lambda: mx.quantized_matmul(x, wq, scales, biases, transpose=True, **kw)

    def test_affine_qmv_mma_levels(self):
        mx.random.seed(0)
        M, N, K = 8, 2048, 2048
        w = mx.random.normal((N, K)) * 0.05
        wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
        w_hat = mx.dequantize(wq, scales, biases, group_size=64, bits=4)
        x = (mx.random.normal((M, K)) * 0.5).astype(mx.float16)
        ref = x.astype(mx.float32) @ w_hat.T
        s16, b16 = scales.astype(mx.float16), biases.astype(mx.float16)
        mx.eval(wq, s16, b16, x, ref)
        call = self._qmm(x, wq, s16, b16, group_size=64, bits=4)

        def took_mma(names):
            return any("_qmv_mma_" in n or "_qmv_nax_" in n for n in names)

        with env("MLX_QMV_MMA", None):
            base, names = traced(call)
            self.assertFalse(took_mma(names), names)
        with env("MLX_QMV_MMA", "garbage"):
            _, names = traced(call)
            self.assertFalse(took_mma(names), names)
        # Level 1 is the fork's rule: off with NAX and on an Ultra.
        with env("MLX_QMV_MMA", "1"):
            out, names = traced(call)
            self.assertEqual(took_mma(names), not self.nax and not self.ultra, names)
            self.assertLess(rel_err(out, ref), 2e-3)
        # Level 2 is upstream's rule: also qmv_nax with NAX (K >= 1024 here);
        # without NAX an Ultra of generation 15 or later needs N and K of 4096.
        big_only = not self.nax and self.ultra and self.gen >= 15
        with env("MLX_QMV_MMA", "2"):
            out, names = traced(call)
            self.assertEqual(took_mma(names), not big_only, names)
            if self.nax:
                self.assertTrue(any("_qmv_nax_" in n for n in names), names)
            self.assertLess(rel_err(out, ref), 2e-3)
            # The implied-bias factor: the "_ib" twin without NAX, and with NAX
            # the fork's route, because qmv_nax has no implied-bias form.
            factor = mx.array(-8.0, dtype=mx.float16)
            ib_call = self._qmm(x, wq, s16, factor, group_size=64, bits=4)
            ib_ref_w = mx.dequantize(
                wq, scales, scales * -8.0, group_size=64, bits=4
            )
            ib_ref = x.astype(mx.float32) @ ib_ref_w.T
            out, names = traced(ib_call)
            if self.nax or big_only:
                self.assertFalse(took_mma(names), names)
            else:
                self.assertTrue(any(n.endswith("_ib") and "_qmv_mma_" in n for n in names), names)
            self.assertLess(rel_err(out, ib_ref), 2e-3)
        # The default came back.
        again, names = traced(call)
        self.assertFalse(took_mma(names), names)
        self.assertTrue(mx.array_equal(base, again).item())

    def test_fp_qmv_mma_only_at_level_two(self):
        mx.random.seed(1)
        M, N, K = 8, 4096, 4096
        w = mx.random.normal((N, K)) * 0.05
        for mode in ("mxfp4", "mxfp8"):
            wq, scales = mx.quantize(w, mode=mode)
            w_hat = mx.dequantize(wq, scales, mode=mode)
            x = (mx.random.normal((M, K)) * 0.5).astype(mx.float16)
            ref = x.astype(mx.float32) @ w_hat.T
            mx.eval(wq, scales, x, ref)
            call = lambda: mx.quantized_matmul(x, wq, scales, transpose=True, mode=mode)

            def took_mma(names):
                return any("_qmv_mma_" in n or "_qmv_nax_" in n for n in names)

            for value in (None, "1"):
                with env("MLX_QMV_MMA", value), self.subTest(mode=mode, value=value):
                    _, names = traced(call)
                    self.assertFalse(took_mma(names), names)
            with env("MLX_QMV_MMA", "2"), self.subTest(mode=mode, value="2"):
                out, names = traced(call)
                self.assertTrue(took_mma(names), names)
                self.assertLess(rel_err(out, ref), 3e-2)

    def test_sdpa_split_switch(self):
        mx.random.seed(2)
        # 5 query tokens x 8 query heads per KV head = 40 stacked rows.
        B, Hq, Hk, qL, kL, D = 1, 16, 2, 5, 256, 64
        q = (mx.random.normal((B, Hq, qL, D)) * 0.3).astype(mx.float16)
        k = (mx.random.normal((B, Hk, kL, D)) * 0.3).astype(mx.float16)
        v = (mx.random.normal((B, Hk, kL, D)) * 0.3).astype(mx.float16)
        scale = D**-0.5
        q32, k32, v32 = (a.astype(mx.float32) for a in (q, k, v))
        kr = mx.repeat(k32, Hq // Hk, axis=1)
        vr = mx.repeat(v32, Hq // Hk, axis=1)
        ref = mx.softmax((q32 * scale) @ kr.swapaxes(-1, -2), axis=-1) @ vr
        mx.eval(q, k, v, ref)
        call = lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

        def took_split(names):
            return any("attention_split" in n or "sdpa_split" in n for n in names)

        with env("MLX_SDPA_SPLIT", None):
            base, names = traced(call)
            self.assertFalse(took_split(names), names)
            self.assertLess(rel_err(base, ref), 2e-2)
        with env("MLX_SDPA_SPLIT", "1"):
            out, names = traced(call)
            self.assertTrue(took_split(names), names)
            self.assertLess(rel_err(out, ref), 2e-2)
        again, names = traced(call)
        self.assertFalse(took_split(names), names)
        self.assertTrue(mx.array_equal(base, again).item())

        # The route is decided when the op is built: an op built under the
        # switch keeps the split kernels after the switch is gone.
        with env("MLX_SDPA_SPLIT", "1"):
            pending = call()
        mx.metal._kernel_trace_start()
        mx.eval(pending)
        names = mx.metal._kernel_trace_stop()
        self.assertTrue(took_split(names), names)
        self.assertTrue(mx.array_equal(pending, out).item())

    def test_sdpa_split_not_taken_by_a_shapeless_replay(self):
        # A shapeless compile traced at 4 query tokens (32 stacked rows, the
        # vector kernels) and replayed at 5 (40 rows, the split kernels' shape)
        # reuses the op that was built: without the switch it stays on the
        # vector kernel (one pass at 256 keys, which takes any row count).
        mx.random.seed(4)
        B, Hq, Hk, kL, D = 1, 16, 2, 256, 64
        k = (mx.random.normal((B, Hk, kL, D)) * 0.3).astype(mx.float16)
        v = (mx.random.normal((B, Hk, kL, D)) * 0.3).astype(mx.float16)
        q5 = (mx.random.normal((B, Hq, 5, D)) * 0.3).astype(mx.float16)
        scale = D**-0.5
        kr = mx.repeat(k.astype(mx.float32), Hq // Hk, axis=1)
        vr = mx.repeat(v.astype(mx.float32), Hq // Hk, axis=1)
        ref = (
            mx.softmax((q5.astype(mx.float32) * scale) @ kr.swapaxes(-1, -2), axis=-1)
            @ vr
        )
        mx.eval(k, v, q5, ref)
        fn = mx.compile(
            lambda q: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale),
            shapeless=True,
        )
        with env("MLX_SDPA_SPLIT", None):
            mx.eval(fn((mx.random.normal((B, Hq, 4, D)) * 0.3).astype(mx.float16)))
            out, names = traced(lambda: fn(q5))
        self.assertFalse(
            any("attention_split" in n or "sdpa_split" in n for n in names), names
        )
        self.assertTrue(any(n.startswith("sdpa_vector") for n in names), names)
        self.assertLess(rel_err(out, ref), 2e-2)

    def test_qmm_nax_staged_switch(self):
        if not self.nax:
            self.skipTest("NAX only")
        mx.random.seed(3)
        N, K = 2048, 2048
        w = mx.random.normal((N, K)) * 0.05
        wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
        w_hat = mx.dequantize(wq, scales, biases, group_size=64, bits=4)
        s16, b16 = scales.astype(mx.float16), biases.astype(mx.float16)
        mx.eval(wq, s16, b16, w_hat)
        # 12 rows: under the qmv batch limit (the mid-row route); 64 and 512:
        # the split-K qmm and the qmm.
        for M in (12, 64, 512):
            x = (mx.random.normal((M, K)) * 0.5).astype(mx.float16)
            ref = x.astype(mx.float32) @ w_hat.T
            mx.eval(x, ref)
            call = self._qmm(x, wq, s16, b16, group_size=64, bits=4)

            def staged(names):
                return any("_qmm_t_nax_" in n and n.endswith("_wn_1") for n in names)

            with env("MLX_QMM_NAX_STAGED", None), self.subTest(M=M, staged=False):
                base, names = traced(call)
                self.assertFalse(staged(names), names)
                self.assertFalse(any("_qmm_t_nax_splitk_" in n for n in names), names)
            with env("MLX_QMM_NAX_STAGED", "1"), self.subTest(M=M, staged=True):
                out, names = traced(call)
                self.assertTrue(staged(names), names)
                self.assertLess(rel_err(out, ref), 2e-3)

        # One 64 x 64 output tile over K = 2048: under the switch the staged
        # split-K kernel itself, 4 partitions on any core count.
        N = 64
        w = mx.random.normal((N, K)) * 0.05
        wq, scales, biases = mx.quantize(w, group_size=64, bits=4)
        w_hat = mx.dequantize(wq, scales, biases, group_size=64, bits=4)
        s16, b16 = scales.astype(mx.float16), biases.astype(mx.float16)
        x = (mx.random.normal((64, K)) * 0.5).astype(mx.float16)
        ref = x.astype(mx.float32) @ w_hat.T
        mx.eval(wq, s16, b16, x, ref)
        call = self._qmm(x, wq, s16, b16, group_size=64, bits=4)

        def split(names):
            return any("_qmm_t_nax_splitk_" in n for n in names)

        with env("MLX_QMM_NAX_STAGED", None):
            _, names = traced(call)
            self.assertFalse(split(names), names)
        with env("MLX_QMM_NAX_STAGED", "1"):
            out, names = traced(call)
            self.assertTrue(split(names), names)
            self.assertLess(rel_err(out, ref), 2e-3)

    def test_gated_delta_chunk_default_follows_each_call(self):
        # The chunk default depends on T. config::get stores the first value it
        # returns, so with a plain read a one-step first call pinned the
        # sequential kernel for the rest of the process (v0.32.5). A new
        # process, so that the one-step call is the first.
        script = textwrap.dedent(
            """
            import mlx.core as mx
            def run(T):
                q = mx.random.normal((1, T, 16, 128)).astype(mx.float16) * 0.2
                v = mx.random.normal((1, T, 16, 128)).astype(mx.float16) * 0.2
                g = mx.full((1, T, 16), 0.99).astype(mx.float16)
                b = mx.full((1, T, 16), 0.5).astype(mx.float16)
                h = mx.zeros((1, 16, 128, 128))
                mx.eval(q, v, g, b, h)
                mx.metal._kernel_trace_start()
                mx.eval(*mx.fast.gated_delta_update(q, q, v, g, b, h))
                return [n for n in mx.metal._kernel_trace_stop() if "gated_delta" in n]
            print(run(1), run(16), run(1), sep="|")
            """
        )
        out = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        one, many, one_again = out.stdout.strip().split("|")
        self.assertIn("seq_gated_delta", one)
        self.assertIn("gated_delta_fused", many)
        self.assertNotIn("seq_gated_delta", many)
        self.assertIn("seq_gated_delta", one_again)

    # ml-explore/mlx#4893's two rules, each in a process of its own: the
    # architecture string is read once. `D` is the head dim, `H` the heads and
    # `MASK` what the call passes. The fused kernel is the d-split one.
    _NAX_FUSED_SCRIPT = textwrap.dedent(
        """
        import mlx.core as mx
        D, H, L, MASK = {D}, {H}, {L}, {MASK!r}
        q = (mx.random.normal((1, H, L, D)) * 0.3).astype(mx.float16)
        k = (mx.random.normal((1, H, L, D)) * 0.3).astype(mx.float16)
        mx.eval(q, k)
        if MASK == "array":
            # Not causal, so a causal substitution would show in the output.
            mask = mx.random.uniform(shape=(L, L)) > 0.3
            mask = mask | mx.eye(L, dtype=mx.bool_)
            mx.eval(mask)
        else:
            mask = MASK
        o = mx.fast.scaled_dot_product_attention(q, k, k, scale=D**-0.5, mask=mask)
        mx.metal._kernel_trace_start()
        mx.eval(o)
        names = mx.metal._kernel_trace_stop()
        fused = any(n.startswith("steel_attention_dsplit_float16_") and f"_bd{{D}}_" in n for n in names)
        print("FUSED" if fused else "UNFUSED")
        """
    )

    def _nax_fused_route(self, arch, value, **shape):
        e = dict(os.environ, MLX_METAL_GPU_ARCH=arch)
        e.pop("MLX_DISABLE_NAX", None)
        e.pop("MLX_METAL_NAX", None)
        e.pop("MLX_SDPA_NAX_FUSED", None)
        if value is not None:
            e["MLX_SDPA_NAX_FUSED"] = value
        out = subprocess.run(
            [sys.executable, "-c", self._NAX_FUSED_SCRIPT.format(**shape)],
            env=e,
            capture_output=True,
            text=True,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        return out.stdout.strip()

    def test_sdpa_nax_fused_switch(self):
        # ml-explore/mlx#4893's rules are off by default and taken by
        # MLX_SDPA_NAX_FUSED=1, except on GPU generation 19 (numen-tech/
        # gemma4-qat#1102, #2961): head dim 256 at 512 rows (causal and array
        # mask; below the 1,024 rows the d-split kernel always took) and head
        # dim 512 at 1,024 rows and 1,024 query blocks with an array mask (a
        # causal call took its kernel before). Only a NAX GPU can run this.
        if not self.nax:
            self.skipTest("NAX only")
        cases = {
            # name: (shape, {(architecture, switch): route})
            "d256-causal": (
                dict(D=256, H=8, L=512, MASK="causal"),
                {
                    ("applegpu_g18p", None): "UNFUSED",
                    ("applegpu_g18p", "0"): "UNFUSED",
                    ("applegpu_g18p", "1"): "FUSED",
                    ("applegpu_g19p", "1"): "UNFUSED",
                    ("applegpu_g20p", None): "UNFUSED",
                    ("applegpu_g20p", "1"): "FUSED",
                },
            ),
            "d256-array-mask": (
                dict(D=256, H=8, L=512, MASK="array"),
                {
                    ("applegpu_g18p", None): "UNFUSED",
                    ("applegpu_g18p", "1"): "FUSED",
                    ("applegpu_g19p", "1"): "UNFUSED",
                },
            ),
            # 1,024 rows were the d-split kernel's before #4893: unchanged.
            "d256-1024-causal": (
                dict(D=256, H=8, L=1024, MASK="causal"),
                {
                    ("applegpu_g18p", None): "FUSED",
                    ("applegpu_g18p", "1"): "FUSED",
                },
            ),
            "d512-array-mask": (
                dict(D=512, H=32, L=1024, MASK="array"),
                {
                    ("applegpu_g18p", None): "UNFUSED",
                    ("applegpu_g18p", "1"): "FUSED",
                    ("applegpu_g19p", "1"): "UNFUSED",
                    ("applegpu_g20p", None): "UNFUSED",
                    ("applegpu_g20p", "1"): "FUSED",
                },
            ),
            # A causal call took the d512 kernel before #4893, and still does
            # on every generation, switch or no switch.
            "d512-causal": (
                dict(D=512, H=32, L=1024, MASK="causal"),
                {
                    ("applegpu_g18p", None): "FUSED",
                    ("applegpu_g18p", "1"): "FUSED",
                    ("applegpu_g19p", None): "FUSED",
                },
            ),
        }
        for name, (shape, routes) in cases.items():
            for (arch, value), want in routes.items():
                with self.subTest(case=name, arch=arch, switch=value):
                    self.assertEqual(self._nax_fused_route(arch, value, **shape), want)

    def test_sdpa_nax_fused_is_decided_when_the_op_is_built(self):
        # An op built with the switch on keeps the fused kernel after the
        # switch is gone, and one built without it stays unfused when the
        # switch comes later: the decision is not read at eval.
        if not self.nax:
            self.skipTest("NAX only")
        if self.gen == 19:
            self.skipTest("generation 19 keeps today's routes")
        mx.random.seed(6)
        q = (mx.random.normal((1, 8, 512, 256)) * 0.3).astype(mx.float16)
        k = (mx.random.normal((1, 8, 512, 256)) * 0.3).astype(mx.float16)
        mx.eval(q, k)

        def build():
            return mx.fast.scaled_dot_product_attention(
                q, k, k, scale=1 / 16, mask="causal"
            )

        def run(op):
            mx.metal._kernel_trace_start()
            mx.eval(op)
            return any(
                n.startswith("steel_attention_dsplit_")
                for n in mx.metal._kernel_trace_stop()
            )

        with env("MLX_SDPA_NAX_FUSED", "1"):
            on = build()
        with env("MLX_SDPA_NAX_FUSED", None):
            off = build()
        with env("MLX_SDPA_NAX_FUSED", "1"):
            self.assertFalse(run(off))
        with env("MLX_SDPA_NAX_FUSED", None):
            self.assertTrue(run(on))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
