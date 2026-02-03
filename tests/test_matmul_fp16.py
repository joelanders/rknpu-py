#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""FP16 matmul tests: matmul_f32, matmul_fp16, matmul with relu."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import matmul_f32, prepare_weights_fp16

from tests.conftest import get_device, check_result, fp16_ref


# ---------------------------------------------------------------------------
# Smoke test shapes
# ---------------------------------------------------------------------------

SMOKE_SHAPES = [(1, 32, 16), (4, 64, 32), (16, 128, 64)]
RELU_SHAPES = [(4, 64, 32), (16, 128, 64)]

# ---------------------------------------------------------------------------
# Existing sweep shapes (from original test_matmul.py)
# ---------------------------------------------------------------------------

EXISTING_SWEEP = [
    # M=1 edge case
    (1, 32, 16), (1, 64, 32), (1, 128, 16),
    # Small M
    (2, 32, 16), (3, 64, 16), (5, 32, 32), (7, 64, 16),
    # Medium M
    (16, 64, 32), (32, 128, 64), (64, 256, 128), (128, 512, 256),
    (256, 128, 64),
    # K alignment boundaries (32-aligned for FP16)
    (4, 32, 16), (4, 64, 16), (4, 96, 16),
    (8, 33, 16), (8, 63, 16),
    # Larger K
    (4, 512, 16), (4, 1024, 16), (4, 2048, 16),
    # N alignment boundaries (16-aligned for FP16)
    (4, 64, 16), (4, 64, 17), (4, 64, 31), (4, 64, 48),
    # Larger N
    (4, 64, 256), (4, 64, 512), (4, 64, 1024),
    # Mixed
    (16, 256, 128), (32, 512, 64), (7, 96, 48),
]

# ---------------------------------------------------------------------------
# New sweeps — probing alignment boundaries and tiling
# ---------------------------------------------------------------------------

# K alignment boundary sweep (FP16 aligns K to 32)
K_BOUNDARY_SHAPES = [
    (4, K, 32) for K in [31, 32, 33, 63, 64, 65, 95, 96, 97,
                          127, 128, 129, 255, 256, 257]
]

# N alignment boundary sweep (FP16 aligns N to 16)
N_BOUNDARY_SHAPES = [
    (4, 64, N) for N in [15, 16, 17, 31, 32, 33, 47, 48, 49,
                          63, 64, 65, 127, 128, 129, 255, 256, 257]
]

# M sweep including non-multiple-of-4 values (pad_m edge cases)
M_SWEEP_SHAPES = [
    (M, 64, 32) for M in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16,
                           31, 32, 33, 63, 64, 65, 127, 128]
]

# N-tiling sweep: N > 8192 forces n_tiles > 1
N_TILING_SHAPES = [
    (1, 64, 8192),
    (1, 64, 8193),
    (1, 64, 8208),
    (4, 64, 8208),
    (4, 64, 11008),
    (1, 64, 16384),
]

# Large K sweep (CBUF pressure)
LARGE_K_SHAPES = [
    (4, K, 32) for K in [512, 1024, 2048, 3072, 4096]
]

# Combined stress: large K with larger M (CBUF contention)
CBUF_STRESS_SHAPES = [
    (16, 2048, 32),
    (32, 1024, 64),
    (64, 512, 128),
    (128, 256, 256),
]


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def test_matmul_smoke(dev):
    """Smoke tests for basic matmul."""
    print("\n=== Matmul FP16 smoke tests ===")
    ok = True
    for M, K, N in SMOKE_SHAPES:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = matmul_f32(dev, A, wbuf, N)
        dev.free(wbuf)
        C_ref = fp16_ref(A, W)
        ok &= check_result("matmul", C_npu, C_ref, 0.05,
                            f"M={M}, K={K}, N={N}")
    return ok


def test_matmul_relu(dev):
    """Matmul with fused ReLU."""
    print("\n=== Matmul FP16 relu tests ===")
    ok = True
    for M, K, N in RELU_SHAPES:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = matmul_f32(dev, A, wbuf, N, relu=True)
        dev.free(wbuf)
        C_ref = np.maximum(fp16_ref(A, W), 0)
        ok &= check_result("relu", C_npu, C_ref, 0.05,
                            f"M={M}, K={K}, N={N}")
    return ok


def _run_sweep(dev, name, shapes, tolerance=0.05):
    """Run a matmul sweep over given shapes."""
    print(f"\n=== Matmul FP16 {name} ===")
    ok = True
    for shape in shapes:
        M, K, N = shape[:3]
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = matmul_f32(dev, A, wbuf, N)
        dev.free(wbuf)
        C_ref = fp16_ref(A, W)
        ok &= check_result("matmul", C_npu, C_ref, tolerance,
                            f"M={M:>4}, K={K:>4}, N={N:>4}")
    return ok


def run_all():
    """Run all FP16 matmul tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= test_matmul_smoke(dev)
    ok &= test_matmul_relu(dev)
    ok &= _run_sweep(dev, "existing sweep", EXISTING_SWEEP)
    ok &= _run_sweep(dev, "K boundary sweep", K_BOUNDARY_SHAPES)
    ok &= _run_sweep(dev, "N boundary sweep", N_BOUNDARY_SHAPES)
    ok &= _run_sweep(dev, "M sweep", M_SWEEP_SHAPES)
    ok &= _run_sweep(dev, "N-tiling sweep", N_TILING_SHAPES)
    ok &= _run_sweep(dev, "large K sweep", LARGE_K_SHAPES)
    ok &= _run_sweep(dev, "CBUF stress sweep", CBUF_STRESS_SHAPES)

    print()
    print("matmul_fp16: ALL PASSED" if ok else "matmul_fp16: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
