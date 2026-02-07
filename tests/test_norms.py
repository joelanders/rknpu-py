#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Normalization tests — RMSNorm and LayerNorm sweeps.

Axes swept:
  H  1, 4, 8, 32, 128
  C  8, 32, 64, 128, 768, 3072
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
import numpy as np
from rknpu.compute import rms_norm_f32, layer_norm_f32

from tests.conftest import check_result


# ---------------------------------------------------------------------------
# Shape generators
# ---------------------------------------------------------------------------

H_VALUES = [1, 4, 8, 32, 128]
C_VALUES = [8, 32, 64, 128, 768, 3072]


def _gen_h_sweep():
    """Vary H, fix C=64."""
    return [(H, 64) for H in H_VALUES]


def _gen_c_sweep():
    """Vary C, fix H=4."""
    return [(4, C) for C in C_VALUES]


def _gen_h_c_cross():
    """H x C cross-product (smaller sets)."""
    return list(itertools.product([1, 8, 128], [8, 64, 768]))


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_rms_norm(name, shapes, tolerance=1e-5):
    """Run RMSNorm sweep."""
    print(f"\n=== RMSNorm {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        gamma = np.random.randn(C).astype(np.float32) * 0.5 + 1.0

        result = rms_norm_f32(A, gamma, eps=1e-6)

        # Reference
        rms = np.sqrt(np.mean(A * A, axis=-1, keepdims=True) + 1e-6)
        ref = (A / rms) * gamma

        if check_result("rms_norm", result, ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_layer_norm(name, shapes, tolerance=1e-5):
    """Run LayerNorm sweep."""
    print(f"\n=== LayerNorm {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0
        gamma = np.random.randn(C).astype(np.float32) * 0.5 + 1.0
        beta = np.random.randn(C).astype(np.float32) * 0.1

        result = layer_norm_f32(A, gamma, beta, eps=1e-5)

        # Reference
        mean = np.mean(A, axis=-1, keepdims=True)
        var = np.var(A, axis=-1, keepdims=True)
        x_norm = (A - mean) / np.sqrt(var + 1e-5)
        ref = x_norm * gamma + beta

        if check_result("layer_norm", result, ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_layer_norm_no_affine(name, shapes, tolerance=1e-5):
    """Run LayerNorm sweep without gamma/beta."""
    print(f"\n=== LayerNorm (no affine) {name} ({len(shapes)} shapes) ===")
    passed = failed = 0

    for H, C in shapes:
        A = np.random.randn(H, C).astype(np.float32) * 2.0

        result = layer_norm_f32(A, eps=1e-5)

        # Reference
        mean = np.mean(A, axis=-1, keepdims=True)
        var = np.var(A, axis=-1, keepdims=True)
        ref = (A - mean) / np.sqrt(var + 1e-5)

        if check_result("layer_norm_bare", result, ref, tolerance,
                        f"H={H:>5}, C={C:>5}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def run_all():
    """Run all norm sweeps. Returns True if all pass."""
    np.random.seed(42)

    total_p = total_f = 0

    # RMSNorm
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_rms_norm(name, shapes)
        total_p += p
        total_f += f

    # LayerNorm (with gamma + beta)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_layer_norm(name, shapes)
        total_p += p
        total_f += f

    # LayerNorm (no affine)
    for name, shapes in [("H sweep", _gen_h_sweep()),
                          ("C sweep", _gen_c_sweep()),
                          ("H x C cross", _gen_h_c_cross())]:
        p, f = _run_layer_norm_no_affine(name, shapes)
        total_p += p
        total_f += f

    print(f"\nnorms: {total_p} passed, {total_f} failed")
    ok = total_f == 0
    print("norms: ALL PASSED" if ok else "norms: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
