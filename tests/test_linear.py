#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Linear layer tests: linear_f32, linear_npu_f32."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import linear_f32, linear_npu_f32, prepare_weights_fp16

from tests.conftest import get_device, check_result, fp16_ref


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

# Existing smoke tests
LINEAR_SMOKE = [(4, 64, 32), (16, 128, 64)]
LINEAR_NPU_SMOKE = [(4, 64, 32), (16, 128, 64)]

# Existing linear_npu sweep
LINEAR_NPU_SWEEP = [
    (1, 32, 16), (4, 64, 32), (16, 128, 64),
    (32, 256, 128), (64, 512, 256),
    (128, 768, 768), (256, 768, 3072), (256, 3072, 768),
    (1024, 768, 768), (1024, 768, 3072), (1024, 3072, 768),
    (4, 64, 11008),
]

# New: linear_npu with relu=True (untested today)
RELU_SHAPES = [(4, 64, 32), (16, 128, 64)]

# New: linear_npu N-tiling (N > 8192)
LINEAR_NPU_N_TILING = [
    (1, 64, 11008),
    (4, 128, 11008),
    (1, 64, 16384),
]

# New: linear_npu large K (CBUF pressure + EW)
LINEAR_NPU_LARGE_K = [
    (4, 2048, 64),
    (4, 4096, 32),
]

# New: linear_f32 vs linear_npu_f32 cross-validation
CROSS_VALIDATE_SHAPES = [
    (4, 64, 32), (16, 128, 64), (1, 256, 128),
]


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def test_linear_smoke(dev):
    """Smoke tests for linear_f32 (CPU bias add)."""
    print("\n=== Linear F32 smoke tests ===")
    ok = True
    for M, K, N in LINEAR_SMOKE:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        bias = np.random.randn(N).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = linear_f32(dev, A, wbuf, bias, N)
        dev.free(wbuf)

        C_ref = fp16_ref(A, W) + bias
        ok &= check_result("linear_f32", C_npu, C_ref, 0.1,
                            f"M={M}, K={K}, N={N}")
    return ok


def test_linear_npu_smoke(dev):
    """Smoke tests for linear_npu_f32 (NPU bias add)."""
    print("\n=== Linear NPU smoke tests ===")
    ok = True
    for M, K, N in LINEAR_NPU_SMOKE:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        bias = np.random.randn(N).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = linear_npu_f32(dev, A, wbuf, bias, N)
        dev.free(wbuf)

        C_ref = fp16_ref(A, W) + bias
        ok &= check_result("linear_npu", C_npu, C_ref, 0.1,
                            f"M={M}, K={K}, N={N}")
    return ok


def _run_linear_npu_sweep(dev, name, shapes, tolerance=0.1, relu=False):
    """Run a linear_npu sweep."""
    print(f"\n=== Linear NPU {name} ===")
    ok = True
    for M, K, N in shapes:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        bias = np.random.randn(N).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = linear_npu_f32(dev, A, wbuf, bias, N, relu=relu)
        dev.free(wbuf)

        C_ref = fp16_ref(A, W) + bias
        if relu:
            # relu is applied by matmul before bias add in linear_npu
            C_ref_relu = np.maximum(fp16_ref(A, W), 0) + bias
            C_ref = C_ref_relu
        ok &= check_result("linear_npu", C_npu, C_ref, tolerance,
                            f"M={M:>4}, K={K:>4}, N={N:>5}")
    return ok


def test_cross_validate(dev):
    """Cross-validate linear_f32 vs linear_npu_f32 — should match within tolerance."""
    print("\n=== Linear cross-validation (f32 vs npu) ===")
    ok = True
    for M, K, N in CROSS_VALIDATE_SHAPES:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        bias = np.random.randn(N).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_f32 = linear_f32(dev, A, wbuf, bias, N)
        C_npu = linear_npu_f32(dev, A, wbuf, bias, N)
        dev.free(wbuf)

        # Compare the two implementations against each other.
        # linear_npu has more FP16 rounding (bias add on NPU in FP16),
        # so tolerance is wider.
        ok &= check_result("cross_val", C_f32, C_npu, 0.2,
                            f"M={M}, K={K}, N={N}")
    return ok


def run_all():
    """Run all linear tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= test_linear_smoke(dev)
    ok &= test_linear_npu_smoke(dev)
    ok &= _run_linear_npu_sweep(dev, "existing sweep", LINEAR_NPU_SWEEP)
    ok &= _run_linear_npu_sweep(dev, "relu sweep", RELU_SHAPES, relu=True)
    ok &= _run_linear_npu_sweep(dev, "N-tiling sweep", LINEAR_NPU_N_TILING)
    ok &= _run_linear_npu_sweep(dev, "large K sweep", LINEAR_NPU_LARGE_K)
    ok &= test_cross_validate(dev)

    print()
    print("linear: ALL PASSED" if ok else "linear: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
