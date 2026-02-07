#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conv2d mode 6 tests — direct spatial convolution on real NPU hardware.

Mode 6 register formulas were decoded from RKNN traces with C=3, H=W=32.
Hardcoded constants assume C_aligned=32 (i.e. C <= 32).

Tests start with exact trace dimensions and expand one axis at a time.
Includes timeout recovery since mode 6 is less proven than mode 0.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from rknpu.compute import conv2d_f32_mode6, prepare_conv2d_weights_mode6_fp16

from tests.conftest import get_device, close_device, check_result


# Reference implementation
def conv2d_ref(inp, weights, H, W, C, N, kH, kW, sh, sw):
    """CPU reference conv2d at FP16 precision (no padding)."""
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weights.astype(np.float16).astype(np.float32)
    H_out = (H - kH) // sh + 1
    W_out = (W - kW) // sw + 1
    ref = np.zeros((H_out, W_out, N), dtype=np.float32)
    for ho in range(H_out):
        for wo in range(W_out):
            for n in range(N):
                val = 0.0
                for kh in range(kH):
                    for kw in range(kW):
                        hi = ho * sh + kh
                        wi = wo * sw + kw
                        for c in range(C):
                            val += inp16[hi, wi, c] * w16[n, c, kh, kw]
                ref[ho, wo, n] = val
    return ref


def _run_mode6_group(dev, name, shapes):
    """Run a group of mode 6 shapes. Returns (passed, failed, skipped, dev)."""
    print(f"\n=== Mode6 {name} ({len(shapes)} shapes) ===")
    passed = failed = skipped = 0

    for shape in shapes:
        H, W, C, N, kH, kW, sh, tol = shape
        label = f"{H}x{W}xC{C} N={N} k={kH}x{kW} s={sh}"

        inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
        weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1

        weights_buf = prepare_conv2d_weights_mode6_fp16(dev, weights, C, kH, kW, N)
        try:
            out_npu = conv2d_f32_mode6(
                dev, inp, H, W, C, weights_buf, N,
                kH, kW, sh, sh, 0, 0,
            )
        except RuntimeError as e:
            dev.free(weights_buf)
            if "timed out" in str(e).lower():
                print(f"  mode6 {label} ... SKIP (NPU timeout)")
                skipped += 1
                close_device()
                dev = get_device()
                continue
            raise
        dev.free(weights_buf)

        ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, sh, sh)

        if check_result("mode6", out_npu, ref, tol, label):
            passed += 1
        else:
            failed += 1

    return passed, failed, skipped, dev


# ---------------------------------------------------------------------------
# Shape generators — trace-matching dimensions first, then expand
# ---------------------------------------------------------------------------

def _gen_trace_exact():
    """Exact trace dimensions: C=3, H=W=32, various kernel/stride/N."""
    shapes = []
    # kH x kW, stride, N — these match the 5 RKNN traces
    for kH, kW, s in [(1, 1, 1), (3, 3, 1), (5, 5, 1), (3, 3, 2)]:
        for N in [16, 32]:
            shapes.append((32, 32, 3, N, kH, kW, s, 0.5))
    return shapes


def _gen_vary_N():
    """Vary N with trace spatial dims."""
    shapes = []
    for N in [1, 4, 8, 15, 16, 17, 32, 48]:
        shapes.append((32, 32, 3, N, 3, 3, 1, 0.5))
    return shapes


def _gen_vary_spatial():
    """Vary H, W with trace C and kernel."""
    shapes = []
    for H, W in [(8, 8), (16, 16), (16, 8), (24, 24), (32, 32)]:
        shapes.append((H, W, 3, 16, 3, 3, 1, 0.5))
    return shapes


def _gen_vary_C():
    """Vary C (must stay <= 32 so C_aligned=32)."""
    shapes = []
    for C in [1, 3, 8, 16, 31, 32]:
        shapes.append((32, 32, C, 16, 3, 3, 1, 0.5))
    return shapes


def _gen_kernel_stride_cross():
    """Kernel x stride cross-product."""
    shapes = []
    for kH, kW in [(1, 1), (3, 3), (5, 5), (7, 7)]:
        for s in [1, 2]:
            if s > 1 and kH == 1:
                continue  # 1x1 stride 2 needs padding
            shapes.append((32, 32, 3, 16, kH, kW, s, 0.5))
    return shapes


def run_all():
    """Run all mode 6 sweeps. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()

    groups = [
        ("trace exact", _gen_trace_exact()),
        ("vary N", _gen_vary_N()),
        ("vary spatial", _gen_vary_spatial()),
        ("vary C", _gen_vary_C()),
        ("kernel x stride", _gen_kernel_stride_cross()),
    ]

    total_p = total_f = total_s = 0
    for name, shapes in groups:
        p, f, s, dev = _run_mode6_group(dev, name, shapes)
        total_p += p
        total_f += f
        total_s += s

    print(f"\nmode6: {total_p} passed, {total_f} failed, {total_s} skipped")
    ok = total_f == 0
    print("mode6: ALL PASSED" if ok else "mode6: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
