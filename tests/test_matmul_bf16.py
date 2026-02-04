#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""BF16 matmul tests."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import matmul_bf16, prepare_weights_bf16

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# BF16 conversion helpers (numpy lacks native bfloat16)
# ---------------------------------------------------------------------------

def to_bf16(x):
    """Truncate FP32 to BF16 precision (round to nearest even)."""
    x = np.asarray(x, dtype=np.float32)
    raw = x.view(np.uint32)
    # Round to nearest even: add 0x7FFF + bit 16
    rounded = raw + 0x7FFF + ((raw >> 16) & 1)
    return (rounded >> 16).astype(np.uint16)


def bf16_to_f32(x_u16):
    """Expand BF16 (stored as uint16) back to FP32."""
    return (x_u16.astype(np.uint32) << 16).view(np.float32)


def bf16_ref(A_f32, W_f32):
    """CPU reference: BF16-precision matmul."""
    A_bf = bf16_to_f32(to_bf16(A_f32))
    W_bf = bf16_to_f32(to_bf16(W_f32))
    return A_bf @ W_bf


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

BF16_SMOKE = [(4, 64, 32), (1, 32, 16), (16, 128, 64)]

BF16_K_SHAPES = [
    (4, K, 32) for K in [31, 32, 33, 63, 64, 65, 128, 256]
]

BF16_N_SHAPES = [
    (4, 64, N) for N in [15, 16, 17, 31, 32, 48, 64, 128]
]

BF16_M_SHAPES = [
    (M, 64, 32) for M in [1, 2, 3, 4, 5, 8, 16, 32, 64]
]


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_sweep(dev, name, shapes, tolerance=1.0):
    """Run a BF16 matmul sweep."""
    print(f"\n=== Matmul BF16 {name} ===")
    ok = True
    for M, K, N in shapes:
        A_f32 = np.random.randn(M, K).astype(np.float32) * 0.1
        W_f32 = np.random.randn(K, N).astype(np.float32) * 0.1

        A_bf16 = to_bf16(A_f32)
        W_bf16 = to_bf16(W_f32)

        wbuf = prepare_weights_bf16(dev, W_bf16, K, N)
        C_npu = matmul_bf16(dev, A_bf16, M, K, wbuf, N)
        dev.free(wbuf)

        C_ref = bf16_ref(A_f32, W_f32)
        ok &= check_result("matmul_bf16", C_npu, C_ref, tolerance,
                            f"M={M:>4}, K={K:>4}, N={N:>4}")
    return ok


def run_all():
    """Run all BF16 matmul tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_sweep(dev, "smoke", BF16_SMOKE)
    ok &= _run_sweep(dev, "K boundary sweep", BF16_K_SHAPES)
    ok &= _run_sweep(dev, "N boundary sweep", BF16_N_SHAPES)
    ok &= _run_sweep(dev, "M sweep", BF16_M_SHAPES)

    print()
    print("matmul_bf16: ALL PASSED" if ok else "matmul_bf16: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
