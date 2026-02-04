#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""INT16 matmul tests."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import matmul_int16, prepare_weights_int16

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------

INT16_SMOKE = [(4, 64, 32), (1, 32, 16), (16, 128, 64)]

INT16_K_SHAPES = [
    (4, K, 32) for K in [31, 32, 33, 63, 64, 65, 128, 256]
]

INT16_N_SHAPES = [
    (4, 64, N) for N in [15, 16, 17, 31, 32, 48, 64, 128]
]

INT16_M_SHAPES = [
    (M, 64, 32) for M in [1, 2, 3, 4, 5, 8, 16, 32, 64]
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def int16_ref(A, W):
    """CPU reference: INT16 matmul at INT32 precision."""
    return A.astype(np.int32) @ W.astype(np.int32)


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_sweep(dev, name, shapes, tolerance=0.5):
    """Run an INT16 matmul sweep."""
    print(f"\n=== Matmul INT16 {name} ===")
    ok = True
    for M, K, N in shapes:
        # Use small random values to avoid INT32 overflow
        A = np.random.randint(-100, 101, size=(M, K), dtype=np.int16)
        W = np.random.randint(-100, 101, size=(K, N), dtype=np.int16)

        wbuf = prepare_weights_int16(dev, W, K, N)
        C_npu = matmul_int16(dev, A, M, K, wbuf, N)
        dev.free(wbuf)

        C_ref = int16_ref(A, W)
        ok &= check_result("matmul_int16", C_npu.astype(np.float64),
                            C_ref.astype(np.float64), tolerance,
                            f"M={M:>4}, K={K:>4}, N={N:>4}")
    return ok


def run_all():
    """Run all INT16 matmul tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_sweep(dev, "smoke", INT16_SMOKE)
    ok &= _run_sweep(dev, "K boundary sweep", INT16_K_SHAPES)
    ok &= _run_sweep(dev, "N boundary sweep", INT16_N_SHAPES)
    ok &= _run_sweep(dev, "M sweep", INT16_M_SHAPES)

    print()
    print("matmul_int16: ALL PASSED" if ok else "matmul_int16: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
