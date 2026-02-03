#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""MatmulContext direct tests (NEW — only tested indirectly through NPURunner)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import MatmulContext, prepare_weights_fp16

from tests.conftest import get_device, check_result, fp16_ref


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

# Basic usage
BASIC_SHAPES = [(4, 64, 32), (1, 128, 64), (16, 256, 128)]

# N-tiling: N > 8192 forces chained submit via MatmulContext
N_TILING_SHAPES = [
    (1, 64, 8208),
    (4, 64, 11008),
    (1, 128, 16384),
]

# M-tiling: M > M_tile forces M-tile loop.
# M_tile depends on K via CBUF capacity. For K=4096, M_tile is small.
M_TILING_SHAPES = [
    (128, 64, 32),      # M_tile ~ 1500 for K=64, no M-tiling
    (128, 2048, 32),    # M_tile ~ 12 for K=2048, forces ~11 M-tiles
    (256, 4096, 32),    # M_tile ~ 4 for K=4096, forces ~64 M-tiles
]

# Combined M+N tiling
MN_TILING_SHAPES = [
    (128, 2048, 11008),
]

# max_M parameter test: (M, K, N, max_M)
MAX_M_SHAPES = [
    (4, 64, 32, 4),     # max_M = M, no waste
    (4, 64, 32, 1),     # max_M < M, should still work (M-tiling kicks in)
    (16, 128, 64, 8),   # max_M < M
]


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_sweep(dev, name, shapes, tolerance=0.05):
    """Run a MatmulContext sweep."""
    print(f"\n=== MatmulContext {name} ===")
    ok = True
    for shape in shapes:
        M, K, N = shape[:3]
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        ctx = MatmulContext(dev, K, N)
        try:
            C_npu = ctx.run(A, M, wbuf)
        finally:
            ctx.free()
            dev.free(wbuf)

        C_ref = fp16_ref(A, W)
        ok &= check_result("ctx.run", C_npu, C_ref, tolerance,
                            f"M={M:>4}, K={K:>4}, N={N:>5}")
    return ok


def test_max_m(dev):
    """Test max_M parameter caps buffer allocation without affecting correctness."""
    print("\n=== MatmulContext max_M tests ===")
    ok = True
    for M, K, N, max_M in MAX_M_SHAPES:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        ctx = MatmulContext(dev, K, N, max_M=max_M)
        try:
            C_npu = ctx.run(A, M, wbuf)
        finally:
            ctx.free()
            dev.free(wbuf)

        C_ref = fp16_ref(A, W)
        ok &= check_result("ctx.run", C_npu, C_ref, 0.05,
                            f"M={M}, K={K}, N={N}, max_M={max_M}")
    return ok


def test_reuse(dev):
    """Test calling ctx.run() multiple times with different inputs."""
    print("\n=== MatmulContext reuse test ===")
    M, K, N = 4, 64, 32
    W = np.random.randn(K, N).astype(np.float32) * 0.1

    wbuf = prepare_weights_fp16(dev, W, K, N)
    ctx = MatmulContext(dev, K, N)
    ok = True
    try:
        for i in range(3):
            A = np.random.randn(M, K).astype(np.float32) * 0.1
            C_npu = ctx.run(A, M, wbuf)
            C_ref = fp16_ref(A, W)
            ok &= check_result("reuse", C_npu, C_ref, 0.05, f"iter={i}")
    finally:
        ctx.free()
        dev.free(wbuf)
    return ok


def run_all():
    """Run all MatmulContext tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_sweep(dev, "basic", BASIC_SHAPES)
    ok &= _run_sweep(dev, "N-tiling", N_TILING_SHAPES)
    ok &= _run_sweep(dev, "M-tiling", M_TILING_SHAPES)
    ok &= _run_sweep(dev, "M+N tiling", MN_TILING_SHAPES)
    ok &= test_max_m(dev)
    ok &= test_reuse(dev)

    print()
    print("matmul_context: ALL PASSED" if ok else "matmul_context: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
