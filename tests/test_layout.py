#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Layout index function tests (NEW — pure math, no device needed)."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.layout import feature_index, weight_index_fp16, weight_index_int8
from rknpu.compute import align_up


# ---------------------------------------------------------------------------
# feature_index tests
# ---------------------------------------------------------------------------

def test_feature_index_roundtrip():
    """Scatter then gather with feature_index reproduces original data."""
    print("\n=== Layout: feature_index roundtrip ===")
    ok = True

    test_cases = [
        # (C, H, W, C2) — typical matmul/EW layouts
        (32, 4, 1, 8),       # FP16 matmul input: [K=32, M=4, 1, 8]
        (64, 1, 1, 4),       # FP32 matmul output: [N=64, M=1, 1, 4]
        (128, 16, 1, 8),     # Larger FP16
        (32, 8, 8, 8),       # Conv/pool: [C=32, H=8, W=8, 8]
        (64, 4, 4, 16),      # INT8 feature layout
        (8, 1, 32, 8),       # EW transposed: [H=8, 1, C=32, 8]
        (16, 4, 1, 4),       # FP32 small
    ]

    for C, H, W, C2 in test_cases:
        label = f"C={C}, H={H}, W={W}, C2={C2}"

        # Create random data of shape (C, H, W) in logical space
        # Use only valid channels up to C
        data = np.random.randn(C, H, W).astype(np.float32)

        # Scatter into flat buffer
        buf_size = C * H * W  # minimum flat size
        buf = np.zeros(buf_size, dtype=np.float32)

        c_vals = np.arange(C).reshape(C, 1, 1) + 1
        h_vals = np.arange(H).reshape(1, H, 1) + 1
        w_vals = np.arange(W).reshape(1, 1, W) + 1

        idx = feature_index(C, H, W, C2, c_vals, h_vals, w_vals)
        buf[idx.ravel()] = data.ravel()

        # Gather back
        recovered = buf[idx.ravel()].reshape(C, H, W)
        match = np.array_equal(recovered, data)
        print(f"  roundtrip {label} ... {'PASS' if match else 'FAIL'}")
        ok &= match

    return ok


def test_feature_index_bijectivity():
    """All valid (c,h,w) tuples map to unique indices (no collisions)."""
    print("\n=== Layout: feature_index bijectivity ===")
    ok = True

    test_cases = [
        (32, 4, 1, 8),
        (64, 8, 1, 4),
        (32, 8, 8, 8),
        (16, 4, 4, 16),
    ]

    for C, H, W, C2 in test_cases:
        label = f"C={C}, H={H}, W={W}, C2={C2}"

        c_vals = np.arange(C).reshape(C, 1, 1) + 1
        h_vals = np.arange(H).reshape(1, H, 1) + 1
        w_vals = np.arange(W).reshape(1, 1, W) + 1

        idx = feature_index(C, H, W, C2, c_vals, h_vals, w_vals)
        flat = idx.ravel()

        n_unique = len(np.unique(flat))
        n_total = len(flat)
        bijective = n_unique == n_total
        print(f"  bijective {label} ... {n_unique}/{n_total} "
              f"{'PASS' if bijective else 'FAIL'}")
        ok &= bijective

    return ok


def test_feature_index_1based():
    """Verify 1-based indexing: (c=1, h=1, w=1) maps to index 0."""
    print("\n=== Layout: feature_index 1-based convention ===")
    ok = True

    for C2 in [4, 8, 16]:
        idx = feature_index(C2, 1, 1, C2, 1, 1, 1)
        passed = int(idx) == 0
        print(f"  (1,1,1) C2={C2} -> idx={int(idx)} ... "
              f"{'PASS' if passed else 'FAIL'}")
        ok &= passed

    return ok


# ---------------------------------------------------------------------------
# weight_index_fp16 tests
# ---------------------------------------------------------------------------

def test_weight_fp16_bijectivity():
    """For given (K_aligned, N_aligned), all (k,n) pairs map to unique indices."""
    print("\n=== Layout: weight_index_fp16 bijectivity ===")
    ok = True

    test_cases = [
        (32, 16),    # 1 tile
        (64, 32),    # 2x2 tiles
        (128, 64),   # 4x4 tiles
        (32, 48),    # 1x3 tiles
        (96, 16),    # 3x1 tiles
    ]

    for K_aligned, N_aligned in test_cases:
        label = f"K={K_aligned}, N={N_aligned}"

        n_vals = np.arange(N_aligned).reshape(N_aligned, 1) + 1
        k_vals = np.arange(K_aligned).reshape(1, K_aligned) + 1

        idx = weight_index_fp16(K_aligned, n_vals, k_vals)
        flat = idx.ravel()

        n_unique = len(np.unique(flat))
        n_total = len(flat)
        bijective = n_unique == n_total
        # Also check all indices are in valid range
        in_range = np.all(flat >= 0) and np.all(flat < K_aligned * N_aligned)
        passed = bijective and in_range
        print(f"  bijective {label} ... {n_unique}/{n_total} "
              f"range_ok={in_range} {'PASS' if passed else 'FAIL'}")
        ok &= passed

    return ok


def test_weight_fp16_roundtrip():
    """Scatter then gather with weight_index_fp16 reproduces original data."""
    print("\n=== Layout: weight_index_fp16 roundtrip ===")
    ok = True

    test_cases = [(32, 16), (64, 32), (128, 64), (32, 48)]

    for K, N in test_cases:
        K_aligned = align_up(K, 32)
        N_aligned = align_up(N, 16)
        label = f"K={K}({K_aligned}), N={N}({N_aligned})"

        W = np.random.randn(K, N).astype(np.float16)
        buf = np.zeros(K_aligned * N_aligned, dtype=np.float16)

        # Scatter
        n_vals = np.arange(N).reshape(N, 1) + 1
        k_vals = np.arange(K).reshape(1, K) + 1
        dst_idx = weight_index_fp16(K_aligned, n_vals, k_vals)
        src_idx = (k_vals - 1) * N + (n_vals - 1)
        buf[dst_idx.ravel()] = W.ravel()[src_idx.ravel()]

        # Gather
        recovered = buf[dst_idx.ravel()].reshape(N, K)
        W_transposed = W.T  # [N, K]
        match = np.array_equal(recovered, W_transposed)
        print(f"  roundtrip {label} ... {'PASS' if match else 'FAIL'}")
        ok &= match

    return ok


# ---------------------------------------------------------------------------
# weight_index_int8 tests
# ---------------------------------------------------------------------------

def test_weight_int8_bijectivity():
    """For given (K_aligned, N_aligned), all (k,n) pairs map to unique indices."""
    print("\n=== Layout: weight_index_int8 bijectivity ===")
    ok = True

    test_cases = [
        (32, 32),    # 1 tile
        (64, 64),    # 2x2 tiles
        (128, 64),   # 4x2 tiles
        (32, 96),    # 1x3 tiles
    ]

    for K_aligned, N_aligned in test_cases:
        label = f"K={K_aligned}, N={N_aligned}"

        n_vals = np.arange(N_aligned).reshape(N_aligned, 1) + 1
        k_vals = np.arange(K_aligned).reshape(1, K_aligned) + 1

        idx = weight_index_int8(K_aligned, n_vals, k_vals)
        flat = idx.ravel()

        n_unique = len(np.unique(flat))
        n_total = len(flat)
        bijective = n_unique == n_total
        in_range = np.all(flat >= 0) and np.all(flat < K_aligned * N_aligned)
        passed = bijective and in_range
        print(f"  bijective {label} ... {n_unique}/{n_total} "
              f"range_ok={in_range} {'PASS' if passed else 'FAIL'}")
        ok &= passed

    return ok


def test_weight_int8_roundtrip():
    """Scatter then gather with weight_index_int8 reproduces original data."""
    print("\n=== Layout: weight_index_int8 roundtrip ===")
    ok = True

    test_cases = [(64, 32), (128, 64), (64, 96)]

    for K, N in test_cases:
        K_aligned = align_up(K, 64)
        N_aligned = align_up(N, 32)
        label = f"K={K}({K_aligned}), N={N}({N_aligned})"

        W = np.random.randint(-128, 127, size=(K, N), dtype=np.int8)
        buf = np.zeros(K_aligned * N_aligned, dtype=np.int8)

        n_vals = np.arange(N).reshape(N, 1) + 1
        k_vals = np.arange(K).reshape(1, K) + 1
        dst_idx = weight_index_int8(K_aligned, n_vals, k_vals)
        src_idx = (k_vals - 1) * N + (n_vals - 1)
        buf[dst_idx.ravel()] = W.ravel()[src_idx.ravel()]

        recovered = buf[dst_idx.ravel()].reshape(N, K)
        W_transposed = W.T
        match = np.array_equal(recovered, W_transposed)
        print(f"  roundtrip {label} ... {'PASS' if match else 'FAIL'}")
        ok &= match

    return ok


def test_alignment_padding():
    """Verify alignment padding doesn't overwrite data regions."""
    print("\n=== Layout: alignment padding safety ===")
    ok = True

    # FP16 weights: K not aligned, N not aligned
    for K, N in [(33, 17), (65, 31), (100, 50)]:
        K_aligned = align_up(K, 32)
        N_aligned = align_up(N, 16)
        label = f"fp16 K={K}->{K_aligned}, N={N}->{N_aligned}"


        # Write to all valid positions
        n_vals = np.arange(N).reshape(N, 1) + 1
        k_vals = np.arange(K).reshape(1, K) + 1
        idx = weight_index_fp16(K_aligned, n_vals, k_vals)

        # Check no index falls outside buffer
        in_range = np.all(idx >= 0) and np.all(idx < K_aligned * N_aligned)
        # Check all indices are unique
        flat = idx.ravel()
        unique = len(np.unique(flat)) == len(flat)
        passed = in_range and unique
        print(f"  {label} ... range_ok={in_range} unique={unique} "
              f"{'PASS' if passed else 'FAIL'}")
        ok &= passed

    # INT8 weights
    for K, N in [(65, 33), (100, 50)]:
        K_aligned = align_up(K, 64)
        N_aligned = align_up(N, 32)
        label = f"int8 K={K}->{K_aligned}, N={N}->{N_aligned}"

        n_vals = np.arange(N).reshape(N, 1) + 1
        k_vals = np.arange(K).reshape(1, K) + 1
        idx = weight_index_int8(K_aligned, n_vals, k_vals)

        in_range = np.all(idx >= 0) and np.all(idx < K_aligned * N_aligned)
        flat = idx.ravel()
        unique = len(np.unique(flat)) == len(flat)
        passed = in_range and unique
        print(f"  {label} ... range_ok={in_range} unique={unique} "
              f"{'PASS' if passed else 'FAIL'}")
        ok &= passed

    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all():
    """Run all layout tests. Returns True if all pass."""
    np.random.seed(42)
    ok = True

    ok &= test_feature_index_roundtrip()
    ok &= test_feature_index_bijectivity()
    ok &= test_feature_index_1based()
    ok &= test_weight_fp16_bijectivity()
    ok &= test_weight_fp16_roundtrip()
    ok &= test_weight_int8_bijectivity()
    ok &= test_weight_int8_roundtrip()
    ok &= test_alignment_padding()

    print()
    print("layout: ALL PASSED" if ok else "layout: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
