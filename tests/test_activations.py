#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Activation tests: scalar_mul, tanh, gelu."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import scalar_mul_f32, tanh_f32, gelu_f32

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Scalar multiply shapes
# ---------------------------------------------------------------------------

SCALAR_MUL_SMOKE = [
    # (H, C, scalar)
    (256, 768, 0.125),
    (128, 64, 0.5),
    (32, 32, 2.0),
]

SCALAR_MUL_SWEEP = [
    # Small
    (8, 1, 0.5), (8, 8, 2.0), (8, 16, -1.0),
    # Various H x C
    (16, 32, 0.125), (64, 16, 0.333), (128, 64, 0.25),
    # Non-power-of-2 C
    (8, 3, 0.5), (8, 7, 1.5), (16, 33, 0.1),
    # Larger
    (256, 256, 0.125), (512, 64, 3.0), (1024, 768, 0.125),
    # SmolVLM attention: 1/sqrt(64) = 0.125
    (1024, 768, 0.125),
    # Edge: scalar = 0
    (8, 16, 0.0),
]


# ---------------------------------------------------------------------------
# Tanh shapes
# ---------------------------------------------------------------------------

TANH_SMOKE = [
    # (H, C)
    (256, 768),
    (128, 64),
    (32, 32),
]

TANH_SWEEP = [
    # Small
    (8, 8), (8, 16), (8, 32),
    # Various H x C
    (16, 64), (32, 32), (64, 128),
    # Non-power-of-2 C
    (8, 3), (8, 7), (16, 33),
    # Larger
    (128, 256), (256, 768),
    # SmolVLM sizes
    (1024, 768), (1024, 3072),
]


# ---------------------------------------------------------------------------
# GELU shapes
# ---------------------------------------------------------------------------

GELU_SMOKE = [
    # (H, C)
    (256, 768),
    (128, 64),
    (32, 32),
]

GELU_SWEEP = [
    # Small
    (8, 8), (8, 16), (8, 32),
    # Various H x C
    (16, 64), (32, 32), (64, 128),
    # Non-power-of-2 C
    (8, 3), (8, 7), (16, 33),
    # Larger
    (128, 256), (256, 768),
    # SmolVLM sizes
    (1024, 768), (1024, 3072),
]


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_scalar_mul(dev, name, shapes, tolerance=0.01):
    """Run scalar_mul sweep."""
    print(f"\n=== Scalar mul {name} ===")
    ok = True
    for shape in shapes:
        H, C, scalar = shape
        label = f"H={H:>4}, C={C:>4}, s={scalar:>6.3f}"

        A = np.random.randn(H, C).astype(np.float32) * 0.5
        C_npu = scalar_mul_f32(dev, A, scalar)

        A16 = A.astype(np.float16)
        s16 = np.float16(scalar)
        C_ref = (A16 * s16).astype(np.float32)

        ok &= check_result("scalar_mul", C_npu, C_ref, tolerance, label)
    return ok


def _run_tanh(dev, name, shapes, tolerance=0.05):
    """Run tanh sweep."""
    print(f"\n=== Tanh {name} ===")
    ok = True
    for H, C in shapes:
        label = f"H={H:>4}, C={C:>4}"

        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = tanh_f32(dev, A)

        A16 = A.astype(np.float16).astype(np.float32)
        C_ref = np.tanh(A16)

        ok &= check_result("tanh", C_npu, C_ref, tolerance, label)
    return ok


def _run_gelu(dev, name, shapes, tolerance=0.05):
    """Run GELU sweep."""
    print(f"\n=== GELU {name} ===")
    ok = True
    for H, C in shapes:
        label = f"H={H:>4}, C={C:>4}"

        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = gelu_f32(dev, A)

        # CPU reference matching gelu_f32's precision path
        A16 = A.astype(np.float16)
        scaled = (A16 * np.float16(0.851)).astype(np.float32)
        t = np.tanh(scaled)
        C_ref = A16.astype(np.float32) * 0.5 * (1.0 + t)

        ok &= check_result("gelu", C_npu, C_ref, tolerance, label)
    return ok


def run_all():
    """Run all activation tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_scalar_mul(dev, "smoke", SCALAR_MUL_SMOKE)
    ok &= _run_scalar_mul(dev, "sweep", SCALAR_MUL_SWEEP)
    ok &= _run_tanh(dev, "smoke", TANH_SMOKE)
    ok &= _run_tanh(dev, "sweep", TANH_SWEEP)
    ok &= _run_gelu(dev, "smoke", GELU_SMOKE)
    ok &= _run_gelu(dev, "sweep", GELU_SWEEP)

    print()
    print("activations: ALL PASSED" if ok else "activations: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
