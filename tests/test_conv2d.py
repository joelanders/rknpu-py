#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conv2d tests."""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import conv2d_f32, prepare_conv2d_weights_fp16

from tests.conftest import get_device, check_result


# ---------------------------------------------------------------------------
# Existing smoke test shape
# ---------------------------------------------------------------------------

CONV_SMOKE = [(8, 8, 32, 16, 3, 3, 1, 1, 1, 1)]

# ---------------------------------------------------------------------------
# Existing sweep shapes (H, W, C, N, kH, kW, stride_h, stride_w, pad_h, pad_w)
# ---------------------------------------------------------------------------

CONV_SWEEP = [
    # 1x1 conv
    (8, 8, 32, 16, 1, 1, 1, 1, 0, 0),
    (4, 4, 64, 32, 1, 1, 1, 1, 0, 0),
    # 3x3 conv with padding
    (8, 8, 32, 16, 3, 3, 1, 1, 1, 1),
    (6, 6, 32, 16, 3, 3, 1, 1, 1, 1),
    # 5x5 conv
    (8, 8, 32, 16, 5, 5, 1, 1, 2, 2),
    # Stride 2
    (8, 8, 32, 16, 3, 3, 2, 2, 1, 1),
    (16, 16, 32, 16, 3, 3, 2, 2, 1, 1),
    # No padding
    (8, 8, 32, 16, 3, 3, 1, 1, 0, 0),
    # Rectangular input
    (8, 4, 32, 16, 3, 3, 1, 1, 1, 1),
    # Different C
    (8, 8, 64, 16, 3, 3, 1, 1, 1, 1),
]

# ---------------------------------------------------------------------------
# New sweep shapes
# ---------------------------------------------------------------------------

# Non-aligned C_in (C aligned to 32 for FP16)
CONV_C_BOUNDARY = [
    (8, 8, C, 16, 3, 3, 1, 1, 1, 1) for C in [1, 3, 16, 31, 32, 33, 63, 64]
]

# Various output filter counts N
CONV_N_SWEEP = [
    (8, 8, 32, N, 3, 3, 1, 1, 1, 1) for N in [1, 4, 8, 15, 16, 17, 32, 64]
]

# conv2d with relu=True (untested today)
CONV_RELU = [(8, 8, 32, 16, 3, 3, 1, 1, 1, 1)]

# Larger spatial dimensions
# Note: (32, 32, 32, 16, 3, 3) overflows CBUF (M=1024, K_eff=288 → 18 banks > 11).
# Only 1x1 kernels or smaller spatial dims fit.
CONV_LARGE_SPATIAL = [
    (16, 16, 32, 16, 3, 3, 1, 1, 1, 1),
    # (32, 32, ..., 1, 1) has M=1024, exceeding feature_grains 10-bit max (1023).
    # Use 30x30 instead: M=900, well within the limit.
    (30, 30, 32, 16, 1, 1, 1, 1, 0, 0),
    (16, 16, 64, 16, 1, 1, 1, 1, 0, 0),
]


# ---------------------------------------------------------------------------
# Reference implementation
# ---------------------------------------------------------------------------

def conv2d_ref(inp, weights, H, W, C, N, kH, kW, sh, sw, ph, pw, relu=False):
    """CPU reference conv2d at FP16 precision."""
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weights.astype(np.float16).astype(np.float32)
    H_out = (H + 2 * ph - kH) // sh + 1
    W_out = (W + 2 * pw - kW) // sw + 1
    ref = np.zeros((H_out, W_out, N), dtype=np.float32)
    for ho in range(H_out):
        for wo in range(W_out):
            for n in range(N):
                val = 0.0
                for kh in range(kH):
                    for kw in range(kW):
                        hi = ho * sh + kh - ph
                        wi = wo * sw + kw - pw
                        if 0 <= hi < H and 0 <= wi < W:
                            for c in range(C):
                                val += inp16[hi, wi, c] * w16[n, c, kh, kw]
                ref[ho, wo, n] = val
    if relu:
        np.maximum(ref, 0, out=ref)
    return ref


# ---------------------------------------------------------------------------
# Test runners
# ---------------------------------------------------------------------------

def _run_conv_sweep(dev, name, shapes, tolerance=0.5, relu=False):
    """Run a conv2d sweep."""
    print(f"\n=== Conv2d {name} ===")
    ok = True
    for shape in shapes:
        H, W, C, N, kH, kW, sh, sw, ph, pw = shape
        label = f"{H}x{W}x{C} N={N} k={kH}x{kW} s={sh} p={ph}"

        inp = np.random.randn(H, W, C).astype(np.float32) * 0.1
        weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1

        wbuf = prepare_conv2d_weights_fp16(dev, weights, C, kH, kW, N)
        out_npu = conv2d_f32(dev, inp, H, W, C, wbuf, N,
                             kH, kW, sh, sw, ph, pw, relu=relu)
        dev.free(wbuf)

        ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, sh, sw, ph, pw,
                         relu=relu)
        ok &= check_result("conv2d", out_npu, ref, tolerance, label)
    return ok


def run_all():
    """Run all conv2d tests. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()
    ok = True

    ok &= _run_conv_sweep(dev, "smoke", CONV_SMOKE)
    ok &= _run_conv_sweep(dev, "existing sweep", CONV_SWEEP)
    ok &= _run_conv_sweep(dev, "C boundary sweep", CONV_C_BOUNDARY)
    ok &= _run_conv_sweep(dev, "N sweep", CONV_N_SWEEP)
    ok &= _run_conv_sweep(dev, "relu", CONV_RELU, relu=True)
    ok &= _run_conv_sweep(dev, "large spatial", CONV_LARGE_SPATIAL)

    print()
    print("conv2d: ALL PASSED" if ok else "conv2d: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
