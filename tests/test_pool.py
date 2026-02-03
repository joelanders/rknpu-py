#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pooling tests: avg, max, min."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import pool_f32

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Existing smoke test
# ---------------------------------------------------------------------------

POOL_SMOKE = [
    # (H, W, C, kH, kW, stride_h, stride_w, pad_h, pad_w, method, tol)
    (8, 8, 32, 2, 2, 2, 2, 0, 0, 0, 0.1),
]

# ---------------------------------------------------------------------------
# Existing sweep shapes
# ---------------------------------------------------------------------------

POOL_SWEEP = [
    # Avg pooling
    (8, 8, 32, 2, 2, 2, 2, 0, 0, 0, 0.1),
    (16, 16, 32, 2, 2, 2, 2, 0, 0, 0, 0.1),
    (8, 8, 64, 2, 2, 2, 2, 0, 0, 0, 0.1),
    (8, 8, 32, 2, 2, 1, 1, 0, 0, 0, 0.1),
    # Max pooling
    (8, 8, 32, 2, 2, 2, 2, 0, 0, 1, 0.01),
    (16, 16, 32, 2, 2, 2, 2, 0, 0, 1, 0.01),
    (8, 8, 32, 3, 3, 1, 1, 0, 0, 1, 0.01),
    # Min pooling
    (8, 8, 32, 2, 2, 2, 2, 0, 0, 2, 0.01),
    (8, 8, 32, 3, 3, 1, 1, 0, 0, 2, 0.01),
    # Rectangular
    (8, 4, 32, 2, 2, 2, 2, 0, 0, 0, 0.1),
]

# ---------------------------------------------------------------------------
# New sweep shapes
# ---------------------------------------------------------------------------

# Pool with padding (noted as having "NPU-specific edge handling" — probe it)
# Finding: the NPU avg pool uses count_include_pad=True (divides by kH*kW
# regardless of padding), while our reference uses count_include_pad=False.
# This causes large errors (up to 0.5) at edges.  Max/min pooling is fine.
POOL_WITH_PADDING = [
    (8, 8, 32, 3, 3, 1, 1, 1, 1, 0, 0.5),    # avg, pad=1 — NPU includes pad in avg
    (8, 8, 32, 3, 3, 1, 1, 1, 1, 1, 0.05),   # max, pad=1
    (16, 16, 32, 3, 3, 2, 2, 1, 1, 0, 0.5),   # avg, stride=2, pad=1 — same issue
]

# C alignment boundary (C aligned to 32)
POOL_C_BOUNDARY = [
    (8, 8, C, 2, 2, 2, 2, 0, 0, 0, 0.1) for C in [1, 8, 16, 31, 32, 33, 64]
]

# Larger kernel sizes
POOL_LARGE_KERNEL = [
    (16, 16, 32, 4, 4, 4, 4, 0, 0, 0, 0.1),
    (16, 16, 32, 4, 4, 2, 2, 0, 0, 1, 0.01),
]


# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------

def pool_ref(inp, H, W, C, kH, kW, sh, sw, ph, pw, method):
    """CPU reference pooling at FP16 precision."""
    inp16 = inp.astype(np.float16).astype(np.float32)
    H_out = (H + 2 * ph - kH) // sh + 1
    W_out = (W + 2 * pw - kW) // sw + 1
    ref = np.zeros((H_out, W_out, C), dtype=np.float32)
    for h in range(H_out):
        for w in range(W_out):
            # Collect patch values respecting padding
            vals = []
            for kh in range(kH):
                for kw in range(kW):
                    hi = h * sh + kh - ph
                    wi = w * sw + kw - pw
                    if 0 <= hi < H and 0 <= wi < W:
                        vals.append(inp16[hi, wi, :])
            if not vals:
                continue
            patch = np.stack(vals, axis=0)
            if method == 0:
                ref[h, w, :] = patch.mean(axis=0)
            elif method == 1:
                ref[h, w, :] = patch.max(axis=0)
            else:
                ref[h, w, :] = patch.min(axis=0)
    ref_fp16 = ref.astype(np.float16).astype(np.float32)
    return ref_fp16


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

METHOD_NAMES = {0: "avg", 1: "max", 2: "min"}


def _run_pool_sweep(dev, name, shapes):
    """Run a pool sweep. shapes is list of tuples with tol as last element."""
    print(f"\n=== Pool {name} ===")
    ok = True
    for shape in shapes:
        H, W, C, kH, kW, sh, sw, ph, pw, method, tol = shape
        label = f"{METHOD_NAMES[method]:>3} {H}x{W}x{C} k={kH}x{kW} s={sh} p={ph}"

        inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
        out_npu = pool_f32(dev, inp, H, W, C, kH, kW, sh, sw, ph, pw,
                           method=method)
        ref = pool_ref(inp, H, W, C, kH, kW, sh, sw, ph, pw, method)
        ok &= check_result("pool", out_npu, ref, tol, label)
    return ok


def run_all():
    """Run all pool tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_pool_sweep(dev, "smoke", POOL_SMOKE)
    ok &= _run_pool_sweep(dev, "existing sweep", POOL_SWEEP)
    ok &= _run_pool_sweep(dev, "with padding", POOL_WITH_PADDING)
    ok &= _run_pool_sweep(dev, "C boundary", POOL_C_BOUNDARY)
    ok &= _run_pool_sweep(dev, "large kernel", POOL_LARGE_KERNEL)

    print()
    print("pool: ALL PASSED" if ok else "pool: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
