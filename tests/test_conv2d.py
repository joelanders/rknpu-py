#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conv2d tests — combinatorial parameter sweeps on real NPU hardware.

Axes swept:
  C_in    alignment boundaries: 1, 3, 16, 31, 32, 33, 64
  N       alignment + multi-core: 1, 4, 15, 16, 17, 32, 48, 64
  kernel  1x1, 3x3, 5x5
  stride  1, 2 (with matching padding for same-size output)
  spatial (4,4), (6,6), (8,8), (8,4), (16,16)
  relu    True, False

Each axis is swept individually (one varies, rest fixed) and key axes are
crossed (C x N x kernel, relu x kernel x N) to probe the full space.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import itertools
import numpy as np
from rknpu.compute import conv2d_f32, prepare_conv2d_weights_fp16, align_up
from rknpu.regcmd import pad_m, NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS

from tests.conftest import get_device, check_result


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
# Shape feasibility check
# ---------------------------------------------------------------------------

def _is_feasible(H, W, C, N, kH, kW, sh, sw, ph, pw):
    """Return True if the shape fits in hardware limits (CBUF + feature_grains)."""
    H_out = (H + 2 * ph - kH) // sh + 1
    W_out = (W + 2 * pw - kW) // sw + 1
    if H_out < 1 or W_out < 1:
        return False
    C_aligned = align_up(C, 32)
    K_eff = C_aligned * kH * kW
    K_aligned = align_up(K_eff, 32)
    M = H_out * W_out
    Mp = pad_m(M)
    # feature_grains 10-bit limit
    if Mp + 1 > 1023:
        return False
    # CBUF: feature data must fit with at least 1 weight bank
    fd_bytes = Mp * K_aligned * 2  # FP16
    fd_banks = (fd_bytes + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if fd_banks > NPU_CBUF_BANKS - 1:
        return False
    # Weight per kernel must fit in 1 bank
    if K_aligned * 2 > NPU_CBUF_BANK_SIZE:
        return False
    return True


# ---------------------------------------------------------------------------
# Shape generators
# ---------------------------------------------------------------------------

def _gen_c_sweep():
    """Vary C_in at alignment boundaries."""
    shapes = []
    for C in [1, 3, 16, 31, 32, 33, 63, 64]:
        shapes.append((8, 8, C, 16, 3, 3, 1, 1, 1, 1, False))
    return shapes


def _gen_n_sweep():
    """Vary N at alignment + multi-core boundaries."""
    shapes = []
    for N in [1, 4, 8, 15, 16, 17, 32, 48, 64]:
        shapes.append((8, 8, 32, N, 3, 3, 1, 1, 1, 1, False))
    return shapes


def _gen_kernel_stride():
    """All valid kernel x stride combos."""
    shapes = []
    for kH, kW in [(1, 1), (3, 3), (5, 5)]:
        for s in [1, 2]:
            pad = kH // 2
            shapes.append((8, 8, 32, 16, kH, kW, s, s, pad, pad, False))
    return shapes


def _gen_spatial():
    """Vary input spatial dimensions."""
    shapes = []
    for H, W in [(4, 4), (6, 6), (8, 8), (8, 4), (4, 8), (16, 16)]:
        # 3x3 with padding
        shapes.append((H, W, 32, 16, 3, 3, 1, 1, 1, 1, False))
        # 1x1
        shapes.append((H, W, 32, 16, 1, 1, 1, 1, 0, 0, False))
    # Larger spatial (1x1 only — 3x3 would overflow CBUF)
    for H, W in [(30, 30)]:
        shapes.append((H, W, 32, 16, 1, 1, 1, 1, 0, 0, False))
    return shapes


def _gen_c_n_kernel_cross():
    """Cross-product: C x N x kernel (key combinatorial test)."""
    shapes = []
    for C, N, (kH, kW) in itertools.product(
        [3, 32, 64],
        [1, 16, 64],
        [(1, 1), (3, 3)],
    ):
        pad = kH // 2
        shapes.append((8, 8, C, N, kH, kW, 1, 1, pad, pad, False))
    return shapes


def _gen_relu_cross():
    """ReLU crossed with kernel and N."""
    shapes = []
    for relu, (kH, kW), N in itertools.product(
        [False, True],
        [(1, 1), (3, 3)],
        [1, 16, 64],
    ):
        pad = kH // 2
        shapes.append((8, 8, 32, N, kH, kW, 1, 1, pad, pad, relu))
    return shapes


def _gen_no_padding():
    """3x3 and 5x5 without padding (output shrinks)."""
    shapes = []
    for kH, kW in [(3, 3), (5, 5)]:
        shapes.append((8, 8, 32, 16, kH, kW, 1, 1, 0, 0, False))
        shapes.append((16, 16, 32, 16, kH, kW, 1, 1, 0, 0, False))
    return shapes


def _gen_stride2_combos():
    """Stride 2 with various spatial and kernel sizes."""
    shapes = []
    for H, W in [(8, 8), (16, 16)]:
        for kH, kW in [(3, 3), (5, 5)]:
            pad = kH // 2
            shapes.append((H, W, 32, 16, kH, kW, 2, 2, pad, pad, False))
    return shapes


# ---------------------------------------------------------------------------
# Test runner
# ---------------------------------------------------------------------------

def _run_conv_group(dev, name, shapes, tolerance=0.5):
    """Run a group of conv2d shapes. Returns (passed, failed, skipped)."""
    print(f"\n=== Conv2d {name} ({len(shapes)} shapes) ===")
    passed = failed = skipped = 0

    for shape in shapes:
        H, W, C, N, kH, kW, sh, sw, ph, pw, relu = shape
        label = f"{H}x{W}xC{C} N={N} k={kH}x{kW} s={sh} p={ph}"
        if relu:
            label += " relu"

        if not _is_feasible(H, W, C, N, kH, kW, sh, sw, ph, pw):
            print(f"  conv2d {label} ... SKIP (exceeds HW limits)")
            skipped += 1
            continue

        inp = np.random.randn(H, W, C).astype(np.float32) * 0.1
        weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1

        wbuf = prepare_conv2d_weights_fp16(dev, weights, C, kH, kW, N)
        out_npu = conv2d_f32(dev, inp, H, W, C, wbuf, N,
                             kH, kW, sh, sw, ph, pw, relu=relu)
        dev.free(wbuf)

        ref = conv2d_ref(inp, weights, H, W, C, N, kH, kW, sh, sw, ph, pw,
                         relu=relu)
        if check_result("conv2d", out_npu, ref, tolerance, label):
            passed += 1
        else:
            failed += 1

    return passed, failed, skipped


def run_all():
    """Run all conv2d sweeps. Returns True if all pass."""
    np.random.seed(42)
    dev = get_device()

    groups = [
        ("C boundary sweep", _gen_c_sweep()),
        ("N sweep", _gen_n_sweep()),
        ("kernel x stride", _gen_kernel_stride()),
        ("spatial sweep", _gen_spatial()),
        ("C x N x kernel cross", _gen_c_n_kernel_cross()),
        ("relu cross", _gen_relu_cross()),
        ("no padding", _gen_no_padding()),
        ("stride 2 combos", _gen_stride2_combos()),
    ]

    total_p = total_f = total_s = 0
    for name, shapes in groups:
        p, f, s = _run_conv_group(dev, name, shapes)
        total_p += p
        total_f += f
        total_s += s

    print(f"\nconv2d: {total_p} passed, {total_f} failed, {total_s} skipped")
    ok = total_f == 0
    print("conv2d: ALL PASSED" if ok else "conv2d: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
