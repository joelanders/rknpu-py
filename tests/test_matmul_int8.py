#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""INT8 matmul tests (NEW — no tests existed before)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import matmul_int8, weight_buffer_size_int8, pack_weights_int8

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

# Basic smoke tests
INT8_SMOKE = [(4, 64, 32), (1, 64, 32), (16, 128, 64)]

# K alignment sweep (INT8 aligns K to 64)
INT8_K_SHAPES = [
    (4, K, 32) for K in [63, 64, 65, 127, 128, 129, 255, 256, 257]
]

# N alignment sweep (INT8 aligns N to 32)
INT8_N_SHAPES = [
    (4, 64, N) for N in [31, 32, 33, 63, 64, 65, 127, 128, 129]
]

# M sweep
INT8_M_SHAPES = [
    (M, 64, 32) for M in [1, 2, 3, 4, 5, 8, 16, 32, 64]
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def prepare_weights_int8(dev, W_int8, K, N):
    """Pack INT8 weights into a DMA buffer."""
    buf_size = weight_buffer_size_int8(K, N)
    buf = dev.alloc(buf_size)
    pack_weights_int8(buf, W_int8, K, N)
    dev.sync_to_device(buf)
    return buf


def int8_ref(A, W):
    """CPU reference: INT8 matmul at INT32 precision."""
    return A.astype(np.int32) @ W.astype(np.int32)


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_sweep(dev, name, shapes):
    """Run an INT8 matmul sweep."""
    print(f"\n=== Matmul INT8 {name} ===")
    ok = True
    for M, K, N in shapes:
        # Use small random values to avoid INT32 overflow
        A = np.random.randint(-10, 11, size=(M, K), dtype=np.int8)
        W = np.random.randint(-10, 11, size=(K, N), dtype=np.int8)

        wbuf = prepare_weights_int8(dev, W, K, N)
        C_npu = matmul_int8(dev, A, M, K, wbuf, N)
        dev.free(wbuf)

        C_ref = int8_ref(A, W)
        ok &= check_result("matmul_int8", C_npu.astype(np.float64),
                            C_ref.astype(np.float64), 0.5,
                            f"M={M:>4}, K={K:>4}, N={N:>4}")
    return ok


def run_all():
    """Run all INT8 matmul tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_sweep(dev, "smoke", INT8_SMOKE)
    ok &= _run_sweep(dev, "K alignment sweep", INT8_K_SHAPES)
    ok &= _run_sweep(dev, "N alignment sweep", INT8_N_SHAPES)
    ok &= _run_sweep(dev, "M sweep", INT8_M_SHAPES)

    print()
    print("matmul_int8: ALL PASSED" if ok else "matmul_int8: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
