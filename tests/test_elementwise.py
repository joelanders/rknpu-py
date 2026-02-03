#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Elementwise tests: ew_add, ew_mul, ew_add_vec, ew_mul_vec."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import (
    elementwise_add_f32, elementwise_mul_f32,
    elementwise_add_vec_f32, elementwise_mul_vec_f32,
)

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Existing smoke shapes
# ---------------------------------------------------------------------------

EW_ADD_SMOKE = [(256, 768), (128, 64), (32, 32)]
EW_MUL_SMOKE = [(256, 768), (128, 64), (32, 32)]
EW_ADD_VEC_SMOKE = [(4, 32), (16, 768), (64, 128)]
EW_MUL_VEC_SMOKE = [(4, 32), (16, 768), (64, 128)]

# ---------------------------------------------------------------------------
# Existing sweep shapes
# ---------------------------------------------------------------------------

EW_ADD_SWEEP = [
    (8, 1), (8, 8),
    (16, 32), (64, 16), (128, 64), (512, 128), (1024, 64),
    (8, 3), (8, 7), (16, 33),
    (256, 256), (512, 64), (2048, 32),
    (8, 16), (16, 8),
]

EW_MUL_SWEEP = [
    (8, 1), (8, 8),
    (16, 32), (64, 16), (128, 64), (512, 128), (1024, 64),
    (8, 3), (8, 7), (16, 33),
    (256, 256), (512, 64), (2048, 32),
    (8, 16), (16, 8),
]

EW_ADD_VEC_SWEEP = [
    (1, 16), (1, 32), (4, 16), (4, 32),
    (8, 64), (16, 128), (32, 256), (64, 768),
    (4, 3), (8, 7), (16, 33),
    (128, 768), (256, 768), (1024, 768),
    (4, 3072),
]

EW_MUL_VEC_SWEEP = [
    (1, 16), (1, 32), (4, 16), (4, 32),
    (8, 64), (16, 128), (32, 256), (64, 768),
    (4, 3), (8, 7), (16, 33),
    (128, 768), (256, 768), (1024, 768),
    (4, 3072),
]

# ---------------------------------------------------------------------------
# New sweep shapes — probing alignment boundaries
# ---------------------------------------------------------------------------

# EW add: H alignment boundary sweep (H aligned to 8)
EW_H_BOUNDARY = [
    (H, 32) for H in [8, 9, 15, 16, 17, 24, 32, 33, 64,
                        128, 256, 512, 1024, 2048, 4096, 8192]
]

# EW add: C near NPU_MAX_EW_WIDTH boundary (8176, not 8192)
EW_C_BOUNDARY = [
    (8, C) for C in [1, 2, 7, 8, 15, 16, 32, 64, 128, 256,
                      512, 1024, 2048, 4096, 8000, 8176]
]

# EW vec: M sweep (pad_m edge cases)
EW_VEC_M_SWEEP = [
    (M, 64) for M in [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 64]
]

# EW vec: N near alignment boundaries (aligned to 8)
EW_VEC_N_BOUNDARY = [
    (4, N) for N in [7, 8, 9, 15, 16, 17, 31, 32, 33,
                      64, 128, 256, 768, 3072, 4096, 8192]
]


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_ew_add(dev, name, shapes, tolerance=0.01):
    """Run elementwise_add sweep."""
    print(f"\n=== EW add {name} ===")
    ok = True
    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 0.5
        B = np.random.randn(H, C).astype(np.float32) * 0.5
        C_npu = elementwise_add_f32(dev, A, B)
        A16 = A.astype(np.float16).astype(np.float32)
        B16 = B.astype(np.float16).astype(np.float32)
        C_ref = (A16 + B16).astype(np.float16).astype(np.float32)
        ok &= check_result("ew_add", C_npu, C_ref, tolerance,
                            f"H={H:>4}, C={C:>4}")
    return ok


def _run_ew_mul(dev, name, shapes, tolerance=0.01):
    """Run elementwise_mul sweep."""
    print(f"\n=== EW mul {name} ===")
    ok = True
    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 0.5
        B = np.random.randn(H, C).astype(np.float32) * 0.5
        C_npu = elementwise_mul_f32(dev, A, B)
        A16 = A.astype(np.float16).astype(np.float32)
        B16 = B.astype(np.float16).astype(np.float32)
        C_ref = (A16 * B16).astype(np.float16).astype(np.float32)
        ok &= check_result("ew_mul", C_npu, C_ref, tolerance,
                            f"H={H:>4}, C={C:>4}")
    return ok


def _run_ew_add_vec(dev, name, shapes, tolerance=0.01):
    """Run elementwise_add_vec sweep."""
    print(f"\n=== EW add_vec {name} ===")
    ok = True
    for M, N in shapes:
        A = np.random.randn(M, N).astype(np.float32) * 0.5
        b = np.random.randn(N).astype(np.float32) * 0.5
        C_npu = elementwise_add_vec_f32(dev, A, b)
        A16 = A.astype(np.float16)
        b16 = b.astype(np.float16)
        C_ref = (A16 + b16).astype(np.float32)
        ok &= check_result("ew_add_vec", C_npu, C_ref, tolerance,
                            f"M={M:>4}, N={N:>4}")
    return ok


def _run_ew_mul_vec(dev, name, shapes, tolerance=0.01):
    """Run elementwise_mul_vec sweep."""
    print(f"\n=== EW mul_vec {name} ===")
    ok = True
    for M, N in shapes:
        A = np.random.randn(M, N).astype(np.float32) * 0.5
        b = np.random.randn(N).astype(np.float32) * 0.5
        C_npu = elementwise_mul_vec_f32(dev, A, b)
        A16 = A.astype(np.float16)
        b16 = b.astype(np.float16)
        C_ref = (A16 * b16).astype(np.float32)
        ok &= check_result("ew_mul_vec", C_npu, C_ref, tolerance,
                            f"M={M:>4}, N={N:>4}")
    return ok


def run_all():
    """Run all elementwise tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    # Smoke tests
    ok &= _run_ew_add(dev, "smoke", EW_ADD_SMOKE)
    ok &= _run_ew_mul(dev, "smoke", EW_MUL_SMOKE)
    ok &= _run_ew_add_vec(dev, "smoke", EW_ADD_VEC_SMOKE)
    ok &= _run_ew_mul_vec(dev, "smoke", EW_MUL_VEC_SMOKE)

    # Existing sweeps
    ok &= _run_ew_add(dev, "sweep", EW_ADD_SWEEP)
    ok &= _run_ew_mul(dev, "sweep", EW_MUL_SWEEP)
    ok &= _run_ew_add_vec(dev, "sweep", EW_ADD_VEC_SWEEP)
    ok &= _run_ew_mul_vec(dev, "sweep", EW_MUL_VEC_SWEEP)

    # New boundary sweeps
    ok &= _run_ew_add(dev, "H boundary sweep", EW_H_BOUNDARY)
    ok &= _run_ew_add(dev, "C boundary sweep", EW_C_BOUNDARY)
    ok &= _run_ew_add_vec(dev, "M sweep", EW_VEC_M_SWEEP)
    ok &= _run_ew_add_vec(dev, "N boundary sweep", EW_VEC_N_BOUNDARY)

    print()
    print("elementwise: ALL PASSED" if ok else "elementwise: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
