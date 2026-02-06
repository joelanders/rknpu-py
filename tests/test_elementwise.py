#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Elementwise tests — combinatorial parameter sweeps on real NPU hardware.

Operations: add, sub, mul, div (tensor x tensor),
            add_vec, sub_vec, mul_vec, div_vec (tensor x vector)

Axes swept:
  H/M  alignment boundaries: 1,4,8,16,32,64,128,256,1024,2048,4096,8192
  C/N  1,3,8,16,32,64,128,256,768,3072,8176
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
import numpy as np
from rknpu.compute import (
    elementwise_add_f32, elementwise_mul_f32,
    elementwise_sub_f32, elementwise_div_f32,
    elementwise_add_vec_f32, elementwise_mul_vec_f32,
    elementwise_sub_vec_f32, elementwise_div_vec_f32,
)

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Shape generators
# ---------------------------------------------------------------------------

# EW tensor ops: (H, C) shapes
H_VALUES = [8, 16, 32, 64, 128, 256, 1024, 2048, 4096, 8192]
C_VALUES = [1, 3, 8, 16, 32, 64, 128, 256, 768, 3072, 8176]

# EW vec ops: (M, N) shapes
M_VALUES = [1, 2, 3, 4, 5, 8, 16, 32, 64]
N_VALUES = [8, 16, 32, 64, 128, 256, 768, 3072, 8192]


def _gen_ew_h_sweep():
    """Vary H, fix C=32."""
    return [(H, 32) for H in H_VALUES]


def _gen_ew_c_sweep():
    """Vary C, fix H=8."""
    return [(8, C) for C in C_VALUES]


def _gen_ew_h_c_cross():
    """H x C cross-product (smaller sets)."""
    return list(itertools.product([8, 64, 1024], [1, 32, 768]))


def _gen_vec_m_sweep():
    """Vary M, fix N=64."""
    return [(M, 64) for M in M_VALUES]


def _gen_vec_n_sweep():
    """Vary N, fix M=4."""
    return [(4, N) for N in N_VALUES]


def _gen_vec_m_n_cross():
    """M x N cross-product (smaller sets)."""
    return list(itertools.product([1, 4, 16, 64], [16, 128, 768, 3072]))


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

_EW_REF_OPS = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
}


def _run_ew_tensor(dev, name, op_name, op_fn, shapes, tolerance=0.01):
    """Run elementwise tensor-tensor sweep."""
    print(f"\n=== EW {op_name} {name} ({len(shapes)} shapes) ===")
    passed = failed = 0
    ref_op = _EW_REF_OPS[op_name]

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 0.5
        B = np.random.randn(H, C).astype(np.float32) * 0.5
        if op_name == "div":
            # Avoid division by very small numbers
            B = np.where(np.abs(B) < 0.1, 0.5, B).astype(np.float32)
        C_npu = op_fn(dev, A, B)

        A16 = A.astype(np.float16)
        B16 = B.astype(np.float16)
        C_ref = ref_op(A16, B16).astype(np.float32)

        if check_result(f"ew_{op_name}", C_npu, C_ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_ew_vec(dev, name, op_name, op_fn, shapes, tolerance=0.01):
    """Run elementwise tensor-vector sweep."""
    print(f"\n=== EW {op_name}_vec {name} ({len(shapes)} shapes) ===")
    passed = failed = 0
    ref_op = _EW_REF_OPS[op_name]

    for M, N in shapes:
        A = np.random.randn(M, N).astype(np.float32) * 0.5
        b = np.random.randn(N).astype(np.float32) * 0.5
        if op_name == "div":
            b = np.where(np.abs(b) < 0.1, 0.5, b).astype(np.float32)
        C_npu = op_fn(dev, A, b)

        A16 = A.astype(np.float16)
        b16 = b.astype(np.float16)
        C_ref = ref_op(A16, b16).astype(np.float32)

        if check_result(f"ew_{op_name}_vec", C_npu, C_ref, tolerance,
                        f"M={M:>5}, N={N:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def run_all():
    """Run all elementwise sweeps. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()

    total_p = total_f = 0

    # Tensor-tensor: add, sub, mul, div
    for op_name, op_fn in [("add", elementwise_add_f32),
                           ("sub", elementwise_sub_f32),
                           ("mul", elementwise_mul_f32),
                           ("div", elementwise_div_f32)]:
        for name, shapes in [("H sweep", _gen_ew_h_sweep()),
                              ("C sweep", _gen_ew_c_sweep()),
                              ("H x C cross", _gen_ew_h_c_cross())]:
            p, f = _run_ew_tensor(dev, name, op_name, op_fn, shapes)
            total_p += p
            total_f += f

    # Tensor-vector: add_vec, sub_vec, mul_vec, div_vec
    for op_name, op_fn in [("add", elementwise_add_vec_f32),
                           ("sub", elementwise_sub_vec_f32),
                           ("mul", elementwise_mul_vec_f32),
                           ("div", elementwise_div_vec_f32)]:
        for name, shapes in [("M sweep", _gen_vec_m_sweep()),
                              ("N sweep", _gen_vec_n_sweep()),
                              ("M x N cross", _gen_vec_m_n_cross())]:
            p, f = _run_ew_vec(dev, name, op_name, op_fn, shapes)
            total_p += p
            total_f += f

    print(f"\nelementwise: {total_p} passed, {total_f} failed")
    ok = total_f == 0
    print("elementwise: ALL PASSED" if ok else "elementwise: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
