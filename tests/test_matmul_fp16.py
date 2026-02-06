#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""FP16 matmul tests — combinatorial parameter sweeps on real NPU hardware.

Axes swept:
  M   pad_m boundaries: 1,2,3,4,5,7,8,15,16,31,32,64,128
  K   alignment + CBUF: 31,32,33,64,128,256,512,1024,2048
  N   alignment + tiling: 15,16,17,32,64,128,256,1024,8192,8208
  relu  True, False
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
import numpy as np
from rknpu.compute import matmul_f32, prepare_weights_fp16

from tests.conftest import get_device, check_result, fp16_ref


# ---------------------------------------------------------------------------
# Shape generators
# ---------------------------------------------------------------------------

def _gen_m_sweep():
    """Vary M at pad_m boundaries (K=64, N=32 fixed)."""
    return [(M, 64, 32, False)
            for M in [1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 64, 128]]


def _gen_k_boundary():
    """Vary K at alignment boundaries (M=4, N=32 fixed)."""
    return [(4, K, 32, False)
            for K in [31, 32, 33, 63, 64, 65, 128, 256, 512, 1024, 2048]]


def _gen_n_boundary():
    """Vary N at alignment + multi-core boundaries (M=4, K=64 fixed)."""
    return [(4, 64, N, False)
            for N in [15, 16, 17, 31, 32, 33, 64, 128, 256, 1024]]


def _gen_m_k_cross():
    """Cross-product: M x K (probes CBUF bank allocation)."""
    shapes = []
    for M, K in itertools.product(
        [1, 4, 16, 64],
        [32, 128, 512, 2048],
    ):
        shapes.append((M, K, 32, False))
    return shapes


def _gen_n_tiling():
    """N > 8192: forces multi-submit N-tiling."""
    return [(M, 64, N, False)
            for M, N in [(1, 8192), (1, 8208), (4, 8208), (4, 11008), (1, 16384)]]


def _gen_cbuf_stress():
    """Large K x large M: CBUF contention."""
    return [
        (16, 2048, 32, False),
        (32, 1024, 64, False),
        (64, 512, 128, False),
        (128, 256, 256, False),
        (8, 4096, 16, False),
        (4, 4096, 64, False),
    ]


def _gen_relu_cross():
    """ReLU x various shapes."""
    shapes = []
    for relu in [False, True]:
        for M, K, N in [(4, 64, 32), (16, 128, 64), (64, 256, 128)]:
            shapes.append((M, K, N, relu))
    return shapes


def _gen_large_n_cross():
    """Large N x various M (multi-core dispatch stress)."""
    shapes = []
    for M, N in itertools.product([1, 4, 16], [256, 512, 1024]):
        shapes.append((M, 64, N, False))
    return shapes


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

def _run_matmul_group(dev, name, shapes, tolerance=0.05):
    """Run a group of matmul shapes. Returns (passed, failed, skipped)."""
    print(f"\n=== Matmul FP16 {name} ({len(shapes)} shapes) ===")
    passed = failed = skipped = 0

    for shape in shapes:
        M, K, N, relu = shape
        label = f"M={M:>5}, K={K:>5}, N={N:>5}"
        if relu:
            label += " relu"

        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = matmul_f32(dev, A, wbuf, N, relu=relu)
        dev.free(wbuf)

        C_ref = fp16_ref(A, W)
        if relu:
            np.maximum(C_ref, 0, out=C_ref)

        if check_result("matmul", C_npu, C_ref, tolerance, label):
            passed += 1
        else:
            failed += 1

    return passed, failed, skipped


def run_all():
    """Run all FP16 matmul sweeps. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()

    groups = [
        ("M sweep", _gen_m_sweep()),
        ("K boundary", _gen_k_boundary()),
        ("N boundary", _gen_n_boundary()),
        ("M x K cross", _gen_m_k_cross()),
        ("N-tiling", _gen_n_tiling()),
        ("CBUF stress", _gen_cbuf_stress()),
        ("relu cross", _gen_relu_cross()),
        ("large N cross", _gen_large_n_cross()),
    ]

    total_p = total_f = total_s = 0
    for name, shapes in groups:
        p, f, s = _run_matmul_group(dev, name, shapes)
        total_p += p
        total_f += f
        total_s += s

    print(f"\nmatmul_fp16: {total_p} passed, {total_f} failed, {total_s} skipped")
    ok = total_f == 0
    print("matmul_fp16: ALL PASSED" if ok else "matmul_fp16: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
