#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Activation tests — combinatorial parameter sweeps on real NPU hardware.

Operations: scalar_mul, tanh, gelu, sigmoid, relu, leaky_relu, elu, softmax

Axes swept:
  H  8, 16, 32, 64, 128, 256, 1024
  C  1, 3, 8, 32, 64, 128, 768, 3072
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
import numpy as np
from rknpu.compute import (
    scalar_mul_f32, tanh_f32, gelu_f32, gelu_npu_f32,
    silu_f32,
    sigmoid_f32, exp_f32, relu_f32, leaky_relu_f32, elu_f32,
    softmax_f32, softmax_npu_f32,
)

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


def _run_gelu_npu(dev, name, shapes, tolerance=0.05):
    """Run all-NPU GELU sweep (sigmoid(1.702x) approximation)."""
    print(f"\n=== GELU NPU {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = gelu_npu_f32(dev, A)

        # Reference: x * sigmoid(1.702x)
        A16 = A.astype(np.float16)
        sig = 1.0 / (1.0 + np.exp(-1.702 * A16.astype(np.float32)))
        C_ref = A16.astype(np.float32) * sig

        if check_result("gelu_npu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_silu(dev, name, shapes, tolerance=0.05):
    """Run SiLU (x * sigmoid(x)) sweep."""
    print(f"\n=== SiLU {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = silu_f32(dev, A)

        # Reference: x * sigmoid(x)
        A16 = A.astype(np.float16)
        sig = 1.0 / (1.0 + np.exp(-A16.astype(np.float32)))
        C_ref = A16.astype(np.float32) * sig

        if check_result("silu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_sigmoid(dev, name, shapes, tolerance=0.05):
    """Run sigmoid sweep."""
    print(f"\n=== Sigmoid {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = sigmoid_f32(dev, A)

        A16 = A.astype(np.float16).astype(np.float32)
        C_ref = 1.0 / (1.0 + np.exp(-A16))

        if check_result("sigmoid", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_relu(name, shapes, tolerance=0.001):
    """Run relu sweep (CPU-only, no dev needed)."""
    print(f"\n=== ReLU {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = relu_f32(A)

        A16 = A.astype(np.float16)
        C_ref = np.maximum(A16, np.float16(0)).astype(np.float32)

        if check_result("relu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


LEAKY_ALPHAS = [0.01, 0.1, 0.3]


def _run_leaky_relu(name, shapes, tolerance=0.001):
    """Run leaky relu sweep (CPU-only)."""
    print(f"\n=== LeakyReLU {name} ({len(shapes)} shapes x {len(LEAKY_ALPHAS)} alphas) ===")
    passed = failed = 0

    for (H, C), alpha in itertools.product(shapes, LEAKY_ALPHAS):
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = leaky_relu_f32(A, alpha=alpha)

        A16 = A.astype(np.float16)
        alpha16 = np.float16(alpha)
        C_ref = np.where(A16 > np.float16(0), A16, A16 * alpha16).astype(np.float32)

        if check_result("leaky_relu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}, a={alpha}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


ELU_ALPHAS = [0.5, 1.0, 2.0]


def _run_elu(name, shapes, tolerance=0.01):
    """Run ELU sweep (CPU-only)."""
    print(f"\n=== ELU {name} ({len(shapes)} shapes x {len(ELU_ALPHAS)} alphas) ===")
    passed = failed = 0

    for (H, C), alpha in itertools.product(shapes, ELU_ALPHAS):
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = elu_f32(A, alpha=alpha)

        A16 = A.astype(np.float16)
        alpha16 = np.float16(alpha)
        C_ref = np.where(
            A16 > np.float16(0),
            A16,
            alpha16 * (np.exp(A16.astype(np.float32)).astype(np.float16) - np.float16(1))
        ).astype(np.float32)

        if check_result("elu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}, a={alpha}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_exp(dev, name, shapes, tolerance=0.05):
    """Run exp sweep (NPU LUT-based, accurate for x <= 0)."""
    print(f"\n=== Exp {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = -np.abs(np.random.randn(H, C).astype(np.float32)) * 3.0  # x <= 0
        C_npu = exp_f32(dev, A)

        A16 = A.astype(np.float16).astype(np.float32)
        C_ref = np.exp(A16).astype(np.float16).astype(np.float32)

        if check_result("exp", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_softmax_npu(dev, name, shapes, tolerance=0.05):
    """Run softmax_npu sweep (hybrid NPU/CPU)."""
    print(f"\n=== Softmax NPU {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = softmax_npu_f32(dev, A, axis=-1)

        # Reference: FP16 precision softmax
        A16 = A.astype(np.float16)
        max_val = np.max(A16, axis=-1, keepdims=True)
        shifted = (A16 - max_val).astype(np.float32)
        exp_vals = np.exp(shifted).astype(np.float16)
        sum_vals = np.sum(exp_vals.astype(np.float32), axis=-1, keepdims=True).astype(np.float16)
        C_ref = (exp_vals.astype(np.float32) / sum_vals.astype(np.float32))

        if check_result("softmax_npu", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


SOFTMAX_AXES = [-1]  # last axis (row-wise softmax)


def _run_softmax(name, shapes, tolerance=0.02):
    """Run softmax sweep (CPU-only)."""
    print(f"\n=== Softmax {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        C_npu = softmax_f32(A, axis=-1)

        # Reference: FP16 precision softmax
        A16 = A.astype(np.float16)
        max_val = np.max(A16, axis=-1, keepdims=True)
        shifted = (A16 - max_val).astype(np.float32)
        exp_vals = np.exp(shifted).astype(np.float16)
        sum_vals = np.sum(exp_vals.astype(np.float32), axis=-1, keepdims=True).astype(np.float16)
        C_ref = (exp_vals.astype(np.float32) / sum_vals.astype(np.float32))

        if check_result("softmax", C_npu, C_ref, tolerance,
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

    # GELU NPU (all-NPU sigmoid(1.702x) path)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_gelu_npu(dev, name, shapes)
        total_p += p
        total_f += f

    # SiLU (NPU: x * sigmoid(x))
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_silu(dev, name, shapes)
        total_p += p
        total_f += f

    # Sigmoid (NPU)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_sigmoid(dev, name, shapes)
        total_p += p
        total_f += f

    # ReLU (CPU)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_relu(name, shapes)
        total_p += p
        total_f += f

    # LeakyReLU (CPU)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_leaky_relu(name, shapes)
        total_p += p
        total_f += f

    # ELU (CPU)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_elu(name, shapes)
        total_p += p
        total_f += f

    # Exp (NPU)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_exp(dev, name, shapes)
        total_p += p
        total_f += f

    # Softmax (CPU)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_softmax(name, shapes)
        total_p += p
        total_f += f

    # Softmax NPU (hybrid)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_softmax_npu(dev, name, shapes)
        total_p += p
        total_f += f

    print(f"\nactivations: {total_p} passed, {total_f} failed")
    ok = total_f == 0
    print("activations: ALL PASSED" if ok else "activations: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
