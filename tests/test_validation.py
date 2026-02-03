#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Input validation / error rejection tests (no device needed)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import (
    matmul_f32, matmul_int8, linear_f32, linear_npu_f32,
    elementwise_add_f32, elementwise_mul_f32,
    elementwise_add_vec_f32, elementwise_mul_vec_f32,
    pool_f32, conv2d_f32,
)
from rknpu.regcmd import fill_matmul_descriptors, PREC_FP16_CFG

from tests.conftest import expect_error


# ---------------------------------------------------------------------------
# Existing validation tests (ported from test_matmul.py)
# ---------------------------------------------------------------------------

def test_existing_validations():
    """Verify invalid dims raise ValueError, not NPU timeout."""
    print("\n=== Validation: existing rejection tests ===")
    ok = True

    # EW: H > 8192 after alignment (H=8193 aligns to 8200 > 8192)
    ok &= expect_error(ValueError, lambda: elementwise_add_f32(
        None,
        np.zeros((8193, 16), dtype=np.float32),
        np.zeros((8193, 16), dtype=np.float32),
    ), "ew_add H=8193 (aligned exceeds 8192)")

    # EW: H > 8192 after alignment
    ok &= expect_error(ValueError, lambda: elementwise_add_f32(
        None,
        np.zeros((8200, 16), dtype=np.float32),
        np.zeros((8200, 16), dtype=np.float32),
    ), "ew_add H=8200 (exceeds 8192)")

    # EW: C > 8176 (EW cube_w hardware limit)
    ok &= expect_error(ValueError, lambda: elementwise_add_f32(
        None,
        np.zeros((8, 9000), dtype=np.float32),
        np.zeros((8, 9000), dtype=np.float32),
    ), "ew_add C=9000 (exceeds 8176)")

    # EW: C=8177 fails on hardware (just past the 8176 limit)
    ok &= expect_error(ValueError, lambda: elementwise_add_f32(
        None,
        np.zeros((8, 8177), dtype=np.float32),
        np.zeros((8, 8177), dtype=np.float32),
    ), "ew_add C=8177 (exceeds 8176)")

    # EW: shape mismatch
    ok &= expect_error(ValueError, lambda: elementwise_add_f32(
        None,
        np.zeros((8, 16), dtype=np.float32),
        np.zeros((8, 32), dtype=np.float32),
    ), "ew_add shape mismatch")

    # Pool: kernel > input (output < 1)
    ok &= expect_error(ValueError, lambda: pool_f32(
        None, np.zeros((4, 4, 32), dtype=np.float32),
        4, 4, 32, 8, 8, 1, 1, 0, 0, method=0,
    ), "pool kernel > input")

    # Pool: zero stride
    ok &= expect_error(ValueError, lambda: pool_f32(
        None, np.zeros((8, 8, 32), dtype=np.float32),
        8, 8, 32, 2, 2, 0, 0, 0, 0, method=0,
    ), "pool zero stride")

    # Matmul: CBUF overflow (large M*K) — test regcmd directly
    ok &= expect_error(ValueError, lambda: fill_matmul_descriptors(
        4096, 4096, 16, 0, 0, 0, False, PREC_FP16_CFG,
    ), "matmul CBUF overflow (M=4096, K=4096)")

    # Matmul: feature_grains overflow (M=1024 -> Mp=1024, fg=1025 > 10-bit max)
    ok &= expect_error(ValueError, lambda: fill_matmul_descriptors(
        1024, 32, 16, 0, 0, 0, False, PREC_FP16_CFG,
    ), "matmul feature_grains overflow (M=1024)")

    # Matmul: A not 2-D
    ok &= expect_error(ValueError, lambda: matmul_f32(
        None,
        np.zeros((4, 8, 16), dtype=np.float32),
        None, 16,
    ), "matmul A not 2-D")

    # Linear: bias length mismatch
    ok &= expect_error(ValueError, lambda: linear_f32(
        None,
        np.zeros((4, 32), dtype=np.float32),
        None,
        np.zeros(64, dtype=np.float32),
        32,
    ), "linear bias length mismatch")

    return ok


# ---------------------------------------------------------------------------
# New validation tests
# ---------------------------------------------------------------------------

def test_matmul_int8_invalid():
    """matmul_int8 with invalid dims."""
    print("\n=== Validation: matmul_int8 invalid dims ===")
    ok = True

    # K=0
    ok &= expect_error(ValueError, lambda: matmul_int8(
        None,
        np.zeros((4, 0), dtype=np.int8),
        4, 0, None, 32,
    ), "matmul_int8 K=0")

    # N=0
    ok &= expect_error(ValueError, lambda: matmul_int8(
        None,
        np.zeros((4, 64), dtype=np.int8),
        4, 64, None, 0,
    ), "matmul_int8 N=0")

    # M=0
    ok &= expect_error(ValueError, lambda: matmul_int8(
        None,
        np.zeros((0, 64), dtype=np.int8),
        0, 64, None, 32,
    ), "matmul_int8 M=0")

    return ok


def test_conv2d_invalid():
    """conv2d with output dim < 1."""
    print("\n=== Validation: conv2d output dim < 1 ===")
    ok = True

    # Kernel bigger than input + padding -> output < 1
    ok &= expect_error(ValueError, lambda: conv2d_f32(
        None,
        np.zeros((4, 4, 32), dtype=np.float32),
        4, 4, 32, None, 16,
        8, 8, 1, 1, 0, 0,
    ), "conv2d kernel > input (output < 1)")

    return ok


def test_ew_add_vec_invalid():
    """elementwise_add_vec with N > NPU_MAX_DPU_DIM."""
    print("\n=== Validation: ew_add_vec N too large ===")
    ok = True

    ok &= expect_error(ValueError, lambda: elementwise_add_vec_f32(
        None,
        np.zeros((4, 9000), dtype=np.float32),
        np.zeros(9000, dtype=np.float32),
    ), "ew_add_vec N=9000 (exceeds max)")

    return ok


def test_ew_mul_vec_invalid():
    """elementwise_mul_vec shape mismatch."""
    print("\n=== Validation: ew_mul_vec shape mismatch ===")
    ok = True

    ok &= expect_error(ValueError, lambda: elementwise_mul_vec_f32(
        None,
        np.zeros((4, 32), dtype=np.float32),
        np.zeros(64, dtype=np.float32),
    ), "ew_mul_vec b length mismatch")

    # A not 2-D
    ok &= expect_error(ValueError, lambda: elementwise_mul_vec_f32(
        None,
        np.zeros((4, 8, 16), dtype=np.float32),
        np.zeros(16, dtype=np.float32),
    ), "ew_mul_vec A not 2-D")

    return ok


def test_linear_npu_invalid():
    """linear_npu with A not 2-D."""
    print("\n=== Validation: linear_npu A not 2-D ===")
    ok = True

    ok &= expect_error(ValueError, lambda: linear_npu_f32(
        None,
        np.zeros((4, 8, 16), dtype=np.float32),
        None,
        np.zeros(16, dtype=np.float32),
        16,
    ), "linear_npu A not 2-D")

    # Bias length mismatch
    ok &= expect_error(ValueError, lambda: linear_npu_f32(
        None,
        np.zeros((4, 32), dtype=np.float32),
        None,
        np.zeros(64, dtype=np.float32),
        32,
    ), "linear_npu bias length mismatch")

    return ok


def test_ew_mul_shape_mismatch():
    """elementwise_mul shape mismatch."""
    print("\n=== Validation: ew_mul shape mismatch ===")
    ok = True

    ok &= expect_error(ValueError, lambda: elementwise_mul_f32(
        None,
        np.zeros((8, 16), dtype=np.float32),
        np.zeros((8, 32), dtype=np.float32),
    ), "ew_mul shape mismatch")

    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all():
    """Run all validation tests. Returns True if all pass."""
    ok = True

    ok &= test_existing_validations()
    ok &= test_matmul_int8_invalid()
    ok &= test_conv2d_invalid()
    ok &= test_ew_add_vec_invalid()
    ok &= test_ew_mul_vec_invalid()
    ok &= test_linear_npu_invalid()
    ok &= test_ew_mul_shape_mismatch()

    print()
    print("validation: ALL PASSED" if ok else "validation: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
