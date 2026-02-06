#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Activation tests — combinatorial parameter sweeps on real NPU hardware.

Operations: scalar_mul, tanh, gelu

Axes swept:
  H  8, 16, 32, 64, 128, 256, 1024
  C  1, 3, 8, 32, 64, 128, 768, 3072
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
import numpy as np
from rknpu.compute import scalar_mul_f32, tanh_f32, gelu_f32

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Shape generators
# ---------------------------------------------------------------------------

H_VALUES = [8, 16, 32, 64, 128, 256, 1024]
C_VALUES = [1, 3, 8, 32, 64, 128, 768, 3072]
SCALARS = [0.0, 0.125, 0.5, 1.0, 2.0, -1.0]


def _gen_h_sweep():
    """Vary H, fix C=32."""
    return [(H, 32) for H in H_VALUES]


def _gen_c_sweep():
    """Vary C, fix H=8."""
    return [(8, C) for C in C_VALUES]


def _gen_h_c_cross():
    """H x C cross-product (smaller sets)."""
    return list(itertools.product([8, 64, 1024], [1, 32, 768]))


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_scalar_mul(dev, name, shapes, tolerance=0.01):
    """Run scalar_mul sweep."""
    print(f"\n=== Scalar mul {name} ({len(shapes)} shapes x {len(SCALARS)} scalars) ===")
    passed = failed = 0

    for (H, C), scalar in itertools.product(shapes, SCALARS):
        A = np.random.randn(H, C).astype(np.float32) * 0.5
        C_npu = scalar_mul_f32(dev, A, scalar)

        A16 = A.astype(np.float16)
        s16 = np.float16(scalar)
        C_ref = (A16 * s16).astype(np.float32)

        if check_result("scalar_mul", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}, s={scalar:>6.3f}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_tanh(dev, name, shapes, tolerance=0.05):
    """Run tanh sweep."""
    print(f"\n=== Tanh {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = tanh_f32(dev, A)

        A16 = A.astype(np.float16).astype(np.float32)
        C_ref = np.tanh(A16)

        if check_result("tanh", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_gelu(dev, name, shapes, tolerance=0.05):
    """Run GELU sweep."""
    print(f"\n=== GELU {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = gelu_f32(dev, A)

        A16 = A.astype(np.float16)
        scaled = (A16 * np.float16(0.851)).astype(np.float32)
        t = np.tanh(scaled)
        C_ref = A16.astype(np.float32) * 0.5 * (1.0 + t)

        if check_result("gelu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def run_all():
    """Run all activation sweeps. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()

    total_p = total_f = 0

    # Scalar multiply: shapes x scalars
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_scalar_mul(dev, name, shapes)
        total_p += p
        total_f += f

    # Tanh
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_tanh(dev, name, shapes)
        total_p += p
        total_f += f

    # GELU
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_gelu(dev, name, shapes)
        total_p += p
        total_f += f

    print(f"\nactivations: {total_p} passed, {total_f} failed")
    ok = total_f == 0
    print("activations: ALL PASSED" if ok else "activations: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
