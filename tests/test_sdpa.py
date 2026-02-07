#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""SDPA (Scaled Dot-Product Attention) tests.

Sweeps:
  seq_len   1, 4, 8, 16, 32
  d_k       8, 16, 32, 64
  num_heads  1, 2, 4, 8
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import sdpa_f32

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def _ref_sdpa(Q, K, V, scale=None, causal=False):
    """FP16-precision SDPA reference."""
    Q16 = Q.astype(np.float16)
    K16 = K.astype(np.float16)
    V16 = V.astype(np.float16)

    d_k = Q.shape[-1]
    if scale is None:
        scale = 1.0 / np.sqrt(d_k)

    # scores = Q @ K^T * scale (FP16 matmul)
    scores = (Q16.astype(np.float32) @ K16.astype(np.float32).swapaxes(-2, -1))
    scores = (scores.astype(np.float16).astype(np.float32)
              * float(np.float16(scale)))

    if causal:
        seq_len = Q.shape[-2]
        mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
        scores = scores + mask

    # softmax (FP16 precision)
    scores16 = scores.astype(np.float16)
    max_s = np.max(scores16, axis=-1, keepdims=True)
    shifted = (scores16 - max_s).astype(np.float32)
    exp_s = np.exp(shifted).astype(np.float16)
    sum_s = np.sum(exp_s.astype(np.float32), axis=-1, keepdims=True).astype(np.float16)
    attn = exp_s.astype(np.float32) / sum_s.astype(np.float32)

    # output = attn @ V (FP16 matmul)
    output = attn.astype(np.float16).astype(np.float32) @ V16.astype(np.float32)
    return output


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_sdpa_2d(dev, tolerance=0.1):
    """Run 2-D SDPA sweep (single-head)."""
    shapes = [
        (1, 8),
        (4, 8),
        (4, 16),
        (8, 16),
        (8, 32),
        (16, 32),
        (16, 64),
        (32, 64),
    ]
    print(f"\n=== SDPA 2-D ({len(shapes)} shapes) ===")
    passed = failed = 0

    for seq_len, d_k in shapes:
        Q = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5
        K = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5
        V = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5

        result = sdpa_f32(dev, Q, K, V)
        ref = _ref_sdpa(Q, K, V)

        if check_result("sdpa_2d", result, ref, tolerance,
                        f"seq={seq_len:>3}, dk={d_k:>3}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_sdpa_causal(dev, tolerance=0.1):
    """Run causal SDPA sweep."""
    shapes = [
        (4, 8),
        (8, 16),
        (16, 32),
        (32, 64),
    ]
    print(f"\n=== SDPA causal ({len(shapes)} shapes) ===")
    passed = failed = 0

    for seq_len, d_k in shapes:
        Q = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5
        K = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5
        V = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5

        result = sdpa_f32(dev, Q, K, V, causal=True)
        ref = _ref_sdpa(Q, K, V, causal=True)

        if check_result("sdpa_causal", result, ref, tolerance,
                        f"seq={seq_len:>3}, dk={d_k:>3}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_sdpa_multihead(dev, tolerance=0.1):
    """Run multi-head SDPA sweep."""
    configs = [
        (2, 4, 8),
        (4, 8, 16),
        (8, 8, 32),
        (4, 16, 64),
    ]
    print(f"\n=== SDPA multi-head ({len(configs)} configs) ===")
    passed = failed = 0

    for num_heads, seq_len, d_k in configs:
        Q = np.random.randn(num_heads, seq_len, d_k).astype(np.float32) * 0.5
        K = np.random.randn(num_heads, seq_len, d_k).astype(np.float32) * 0.5
        V = np.random.randn(num_heads, seq_len, d_k).astype(np.float32) * 0.5

        result = sdpa_f32(dev, Q, K, V)
        ref = _ref_sdpa(Q, K, V)

        if check_result("sdpa_mh", result, ref, tolerance,
                        f"h={num_heads}, seq={seq_len:>3}, dk={d_k:>3}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def _run_sdpa_custom_scale(dev, tolerance=0.1):
    """Run SDPA with custom scale factor."""
    print("\n=== SDPA custom scale (3 tests) ===")
    passed = failed = 0

    for scale in [0.125, 0.5, 1.0]:
        seq_len, d_k = 8, 32
        Q = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5
        K = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5
        V = np.random.randn(seq_len, d_k).astype(np.float32) * 0.5

        result = sdpa_f32(dev, Q, K, V, scale=scale)
        ref = _ref_sdpa(Q, K, V, scale=scale)

        if check_result("sdpa_scale", result, ref, tolerance,
                        f"scale={scale}"):
            passed += 1
        else:
            failed += 1

    return passed, failed


def run_all():
    """Run all SDPA sweeps. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()

    total_p = total_f = 0

    for runner in [_run_sdpa_2d, _run_sdpa_causal,
                   _run_sdpa_multihead, _run_sdpa_custom_scale]:
        p, f = runner(dev)
        total_p += p
        total_f += f

    print(f"\nsdpa: {total_p} passed, {total_f} failed")
    ok = total_f == 0
    print("sdpa: ALL PASSED" if ok else "sdpa: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
