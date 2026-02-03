#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke test for RKNPU Python driver: FP32 matmul."""
import numpy as np
from rknpu import Device
from rknpu.compute import (
    matmul_f32, linear_f32, linear_npu_f32, elementwise_add_f32,
    elementwise_mul_f32, elementwise_add_vec_f32, elementwise_mul_vec_f32,
    prepare_weights_fp16,
)


def test_matmul(M, K, N):
    print(f"matmul  M={M}, K={K}, N={N} ... ", end="", flush=True)

    with Device() as dev:
        # Random weights and input
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1

        # Prepare weights (FP32 -> FP16 -> packed NPU layout)
        wbuf = prepare_weights_fp16(dev, W, K, N)

        # Run on NPU
        C_npu = matmul_f32(dev, A, wbuf, N)

        dev.free(wbuf)

    # CPU reference (FP16 precision)
    A16 = A.astype(np.float16).astype(np.float32)
    W16 = W.astype(np.float16).astype(np.float32)
    C_ref = A16 @ W16

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    # Tolerance: FP16 matmul accumulates in FP32, so error should be small.
    ok = max_err < 0.05
    print("PASS" if ok else "FAIL")
    return ok


def test_matmul_relu(M, K, N):
    print(f"relu    M={M}, K={K}, N={N} ... ", end="", flush=True)

    with Device() as dev:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = matmul_f32(dev, A, wbuf, N, relu=True)
        dev.free(wbuf)

    A16 = A.astype(np.float16).astype(np.float32)
    W16 = W.astype(np.float16).astype(np.float32)
    C_ref = np.maximum(A16 @ W16, 0)

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.05
    print("PASS" if ok else "FAIL")
    return ok


def test_linear(M, K, N):
    print(f"linear  M={M}, K={K}, N={N} ... ", end="", flush=True)

    with Device() as dev:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        bias = np.random.randn(N).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = linear_f32(dev, A, wbuf, bias, N)
        dev.free(wbuf)

    A16 = A.astype(np.float16).astype(np.float32)
    W16 = W.astype(np.float16).astype(np.float32)
    C_ref = A16 @ W16 + bias

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.1
    print("PASS" if ok else "FAIL")
    return ok


def test_elementwise_add(H, C):
    print(f"ew_add  H={H}, C={C} ... ", end="", flush=True)

    A = np.random.randn(H, C).astype(np.float32) * 0.5
    B = np.random.randn(H, C).astype(np.float32) * 0.5

    with Device() as dev:
        C_npu = elementwise_add_f32(dev, A, B)

    # CPU reference at FP16 precision
    A16 = A.astype(np.float16).astype(np.float32)
    B16 = B.astype(np.float16).astype(np.float32)
    C_ref = (A16 + B16).astype(np.float16).astype(np.float32)

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.01
    print("PASS" if ok else "FAIL")
    return ok


def test_elementwise_mul(H, C):
    print(f"ew_mul  H={H}, C={C} ... ", end="", flush=True)

    A = np.random.randn(H, C).astype(np.float32) * 0.5
    B = np.random.randn(H, C).astype(np.float32) * 0.5

    with Device() as dev:
        C_npu = elementwise_mul_f32(dev, A, B)

    # CPU reference at FP16 precision
    A16 = A.astype(np.float16).astype(np.float32)
    B16 = B.astype(np.float16).astype(np.float32)
    C_ref = (A16 * B16).astype(np.float16).astype(np.float32)

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.01
    print("PASS" if ok else "FAIL")
    return ok


def test_ew_add_vec(M, N):
    print(f"ew_add_vec  M={M}, N={N} ... ", end="", flush=True)

    A = np.random.randn(M, N).astype(np.float32) * 0.5
    b = np.random.randn(N).astype(np.float32) * 0.5

    with Device() as dev:
        C_npu = elementwise_add_vec_f32(dev, A, b)

    # CPU reference at FP16 precision
    A16 = A.astype(np.float16)
    b16 = b.astype(np.float16)
    C_ref = (A16 + b16).astype(np.float32)

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.01
    print("PASS" if ok else "FAIL")
    return ok


def test_ew_mul_vec(M, N):
    print(f"ew_mul_vec  M={M}, N={N} ... ", end="", flush=True)

    A = np.random.randn(M, N).astype(np.float32) * 0.5
    b = np.random.randn(N).astype(np.float32) * 0.5

    with Device() as dev:
        C_npu = elementwise_mul_vec_f32(dev, A, b)

    # CPU reference at FP16 precision
    A16 = A.astype(np.float16)
    b16 = b.astype(np.float16)
    C_ref = (A16 * b16).astype(np.float32)

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.01
    print("PASS" if ok else "FAIL")
    return ok


def test_linear_npu(M, K, N):
    print(f"linear_npu  M={M}, K={K}, N={N} ... ", end="", flush=True)

    with Device() as dev:
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        bias = np.random.randn(N).astype(np.float32) * 0.1

        wbuf = prepare_weights_fp16(dev, W, K, N)
        C_npu = linear_npu_f32(dev, A, wbuf, bias, N)
        dev.free(wbuf)

    # CPU reference at FP16 precision
    A16 = A.astype(np.float16).astype(np.float32)
    W16 = W.astype(np.float16).astype(np.float32)
    C_ref = A16 @ W16 + bias

    max_err = np.max(np.abs(C_npu - C_ref))
    mean_err = np.mean(np.abs(C_npu - C_ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.1
    print("PASS" if ok else "FAIL")
    return ok


def test_pool():
    from rknpu.compute import pool_f32

    H, W, C = 8, 8, 32
    kH, kW = 2, 2
    stride_h, stride_w = 2, 2
    pad_h, pad_w = 0, 0

    print(f"pool    H={H}, W={W}, C={C}, k={kH}x{kW} ... ", end="", flush=True)

    inp = np.random.randn(H, W, C).astype(np.float32) * 0.5

    with Device() as dev:
        out_npu = pool_f32(dev, inp, H, W, C, kH, kW, stride_h, stride_w,
                           pad_h, pad_w, method=0)  # avg pooling

    # CPU reference: average pooling
    H_out = (H - kH) // stride_h + 1
    W_out = (W - kW) // stride_w + 1
    ref = np.zeros((H_out, W_out, C), dtype=np.float32)
    for h in range(H_out):
        for w in range(W_out):
            patch = inp[h*stride_h:h*stride_h+kH, w*stride_w:w*stride_w+kW, :]
            ref[h, w, :] = patch.mean(axis=(0, 1))

    # Compare at FP16 precision
    ref_fp16 = ref.astype(np.float16).astype(np.float32)
    max_err = np.max(np.abs(out_npu - ref_fp16))
    print(f"max_err={max_err:.6f}  ", end="")

    ok = max_err < 0.1
    print("PASS" if ok else "FAIL")
    return ok


def test_conv2d():
    from rknpu.compute import conv2d_f32, prepare_conv2d_weights_fp16

    H, W, C = 8, 8, 32
    N = 16
    kH, kW = 3, 3
    stride_h, stride_w = 1, 1
    pad_h, pad_w = 1, 1

    print(f"conv2d  H={H}, W={W}, C={C}, N={N}, k={kH}x{kW} ... ", end="", flush=True)

    inp = np.random.randn(H, W, C).astype(np.float32) * 0.1
    weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1

    with Device() as dev:
        wbuf = prepare_conv2d_weights_fp16(dev, weights, C, kH, kW, N)
        out_npu = conv2d_f32(dev, inp, H, W, C, wbuf, N,
                             kH, kW, stride_h, stride_w, pad_h, pad_w)
        dev.free(wbuf)

    # CPU reference (at FP16 precision)
    inp16 = inp.astype(np.float16).astype(np.float32)
    w16 = weights.astype(np.float16).astype(np.float32)
    H_out = (H + 2 * pad_h - kH) // stride_h + 1
    W_out = (W + 2 * pad_w - kW) // stride_w + 1
    ref = np.zeros((H_out, W_out, N), dtype=np.float32)
    for ho in range(H_out):
        for wo in range(W_out):
            for n in range(N):
                val = 0.0
                for kh in range(kH):
                    for kw in range(kW):
                        hi = ho * stride_h + kh - pad_h
                        wi = wo * stride_w + kw - pad_w
                        if 0 <= hi < H and 0 <= wi < W:
                            for c in range(C):
                                val += inp16[hi, wi, c] * w16[n, c, kh, kw]
                ref[ho, wo, n] = val

    max_err = np.max(np.abs(out_npu - ref))
    mean_err = np.mean(np.abs(out_npu - ref))
    print(f"max_err={max_err:.6f}  mean_err={mean_err:.6f}  ", end="")

    ok = max_err < 0.5  # conv accumulates more error
    print("PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------
# Extended shape sweeps
# ---------------------------------------------------------------------------

def sweep_matmul():
    """Sweep ~30 matmul shapes covering edge cases and alignment boundaries."""
    print("\n=== Matmul shape sweep ===")
    shapes = [
        # M=1 edge case
        (1, 32, 16), (1, 64, 32), (1, 128, 16),
        # Small M
        (2, 32, 16), (3, 64, 16), (5, 32, 32), (7, 64, 16),
        # Medium M
        (16, 64, 32), (32, 128, 64), (64, 256, 128), (128, 512, 256),
        (256, 128, 64),
        # K alignment boundaries (32-aligned for FP16)
        (4, 32, 16), (4, 64, 16), (4, 96, 16),
        (8, 33, 16), (8, 63, 16),  # non-aligned K
        # Larger K
        (4, 512, 16), (4, 1024, 16), (4, 2048, 16),
        # N alignment boundaries (16-aligned for FP16)
        (4, 64, 16), (4, 64, 17), (4, 64, 31), (4, 64, 48),
        # Larger N
        (4, 64, 256), (4, 64, 512), (4, 64, 1024),
        # Mixed
        (16, 256, 128), (32, 512, 64), (7, 96, 48),
    ]
    ok = True
    with Device() as dev:
        for M, K, N in shapes:
            print(f"  matmul M={M:>4}, K={K:>4}, N={N:>4} ... ", end="", flush=True)
            W = np.random.randn(K, N).astype(np.float32) * 0.1
            A = np.random.randn(M, K).astype(np.float32) * 0.1
            wbuf = prepare_weights_fp16(dev, W, K, N)
            C_npu = matmul_f32(dev, A, wbuf, N)
            dev.free(wbuf)
            A16 = A.astype(np.float16).astype(np.float32)
            W16 = W.astype(np.float16).astype(np.float32)
            C_ref = A16 @ W16
            max_err = np.max(np.abs(C_npu - C_ref))
            passed = max_err < 0.05
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_ew_add():
    """Sweep ~15 elementwise add shapes."""
    print("\n=== Elementwise add shape sweep ===")
    shapes = [
        # Minimum
        (8, 1), (8, 8),
        # Various H x C
        (16, 32), (64, 16), (128, 64), (512, 128), (1024, 64),
        # Non-power-of-2 C
        (8, 3), (8, 7), (16, 33),
        # Larger
        (256, 256), (512, 64), (2048, 32),
        # Already-aligned H
        (8, 16), (16, 8),
    ]
    ok = True
    with Device() as dev:
        for H, C in shapes:
            print(f"  ew_add H={H:>4}, C={C:>4} ... ", end="", flush=True)
            A = np.random.randn(H, C).astype(np.float32) * 0.5
            B = np.random.randn(H, C).astype(np.float32) * 0.5
            C_npu = elementwise_add_f32(dev, A, B)
            A16 = A.astype(np.float16).astype(np.float32)
            B16 = B.astype(np.float16).astype(np.float32)
            C_ref = (A16 + B16).astype(np.float16).astype(np.float32)
            max_err = np.max(np.abs(C_npu - C_ref))
            passed = max_err < 0.01
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_ew_mul():
    """Sweep ~15 elementwise mul shapes."""
    print("\n=== Elementwise mul shape sweep ===")
    shapes = [
        (8, 1), (8, 8),
        (16, 32), (64, 16), (128, 64), (512, 128), (1024, 64),
        (8, 3), (8, 7), (16, 33),
        (256, 256), (512, 64), (2048, 32),
        (8, 16), (16, 8),
    ]
    ok = True
    with Device() as dev:
        for H, C in shapes:
            print(f"  ew_mul H={H:>4}, C={C:>4} ... ", end="", flush=True)
            A = np.random.randn(H, C).astype(np.float32) * 0.5
            B = np.random.randn(H, C).astype(np.float32) * 0.5
            C_npu = elementwise_mul_f32(dev, A, B)
            A16 = A.astype(np.float16).astype(np.float32)
            B16 = B.astype(np.float16).astype(np.float32)
            C_ref = (A16 * B16).astype(np.float16).astype(np.float32)
            max_err = np.max(np.abs(C_npu - C_ref))
            passed = max_err < 0.01
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_ew_add_vec():
    """Sweep broadcast elementwise add shapes."""
    print("\n=== Elementwise add_vec shape sweep ===")
    shapes = [
        # Small
        (1, 16), (1, 32), (4, 16), (4, 32),
        # Medium
        (8, 64), (16, 128), (32, 256), (64, 768),
        # Non-power-of-2 N
        (4, 3), (8, 7), (16, 33),
        # Larger (SmolVLM-relevant shapes)
        (128, 768), (256, 768), (1024, 768),
        # Large N
        (4, 3072),
    ]
    ok = True
    with Device() as dev:
        for M, N in shapes:
            print(f"  ew_add_vec M={M:>4}, N={N:>4} ... ", end="", flush=True)
            A = np.random.randn(M, N).astype(np.float32) * 0.5
            b = np.random.randn(N).astype(np.float32) * 0.5
            C_npu = elementwise_add_vec_f32(dev, A, b)
            A16 = A.astype(np.float16)
            b16 = b.astype(np.float16)
            C_ref = (A16 + b16).astype(np.float32)
            max_err = np.max(np.abs(C_npu - C_ref))
            passed = max_err < 0.01
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_ew_mul_vec():
    """Sweep broadcast elementwise mul shapes."""
    print("\n=== Elementwise mul_vec shape sweep ===")
    shapes = [
        (1, 16), (1, 32), (4, 16), (4, 32),
        (8, 64), (16, 128), (32, 256), (64, 768),
        (4, 3), (8, 7), (16, 33),
        (128, 768), (256, 768), (1024, 768),
        (4, 3072),
    ]
    ok = True
    with Device() as dev:
        for M, N in shapes:
            print(f"  ew_mul_vec M={M:>4}, N={N:>4} ... ", end="", flush=True)
            A = np.random.randn(M, N).astype(np.float32) * 0.5
            b = np.random.randn(N).astype(np.float32) * 0.5
            C_npu = elementwise_mul_vec_f32(dev, A, b)
            A16 = A.astype(np.float16)
            b16 = b.astype(np.float16)
            C_ref = (A16 * b16).astype(np.float32)
            max_err = np.max(np.abs(C_npu - C_ref))
            passed = max_err < 0.01
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_linear_npu():
    """Sweep linear_npu shapes including SmolVLM-relevant dimensions."""
    print("\n=== Linear NPU shape sweep ===")
    shapes = [
        # Small
        (1, 32, 16), (4, 64, 32), (16, 128, 64),
        # Medium
        (32, 256, 128), (64, 512, 256),
        # SmolVLM-relevant
        (128, 768, 768), (256, 768, 3072), (256, 3072, 768),
        (1024, 768, 768), (1024, 768, 3072), (1024, 3072, 768),
        # N > 8192: forces n_tiles > 1, exercises chained EW submit
        (4, 64, 11008),
    ]
    ok = True
    with Device() as dev:
        for M, K, N in shapes:
            print(f"  linear_npu M={M:>4}, K={K:>4}, N={N:>4} ... ",
                  end="", flush=True)
            W = np.random.randn(K, N).astype(np.float32) * 0.1
            A = np.random.randn(M, K).astype(np.float32) * 0.1
            bias = np.random.randn(N).astype(np.float32) * 0.1
            wbuf = prepare_weights_fp16(dev, W, K, N)
            C_npu = linear_npu_f32(dev, A, wbuf, bias, N)
            dev.free(wbuf)
            A16 = A.astype(np.float16).astype(np.float32)
            W16 = W.astype(np.float16).astype(np.float32)
            C_ref = A16 @ W16 + bias
            max_err = np.max(np.abs(C_npu - C_ref))
            passed = max_err < 0.1
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_conv2d():
    """Sweep ~10 conv2d shapes."""
    from rknpu.compute import conv2d_f32, prepare_conv2d_weights_fp16
    print("\n=== Conv2d shape sweep ===")
    # (H, W, C, N, kH, kW, stride_h, stride_w, pad_h, pad_w)
    shapes = [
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
    ok = True
    with Device() as dev:
        for H, W, C, N, kH, kW, sh, sw, ph, pw in shapes:
            print(f"  conv2d {H}x{W}x{C} N={N} k={kH}x{kW} s={sh} p={ph} ... ",
                  end="", flush=True)
            inp = np.random.randn(H, W, C).astype(np.float32) * 0.1
            weights = np.random.randn(N, C, kH, kW).astype(np.float32) * 0.1
            wbuf = prepare_conv2d_weights_fp16(dev, weights, C, kH, kW, N)
            out_npu = conv2d_f32(dev, inp, H, W, C, wbuf, N,
                                 kH, kW, sh, sw, ph, pw)
            dev.free(wbuf)
            # CPU reference
            inp16 = inp.astype(np.float16).astype(np.float32)
            w16 = weights.astype(np.float16).astype(np.float32)
            H_out = (H + 2 * ph - kH) // sh + 1
            W_out = (W + 2 * pw - kW) // sw + 1
            ref = np.zeros((H_out, W_out, N), dtype=np.float32)
            for ho in range(H_out):
                for wo in range(W_out):
                    for n in range(N):
                        val = 0.0
                        for kkh in range(kH):
                            for kkw in range(kW):
                                hi = ho * sh + kkh - ph
                                wi = wo * sw + kkw - pw
                                if 0 <= hi < H and 0 <= wi < W:
                                    for c in range(C):
                                        val += inp16[hi, wi, c] * w16[n, c, kkh, kkw]
                        ref[ho, wo, n] = val
            max_err = np.max(np.abs(out_npu - ref))
            passed = max_err < 0.5
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


def sweep_pool():
    """Sweep ~10 pool shapes covering avg, max, min."""
    from rknpu.compute import pool_f32
    print("\n=== Pool shape sweep ===")
    # (H, W, C, kH, kW, stride_h, stride_w, pad_h, pad_w, method, tol)
    # Note: padded pooling has NPU-specific edge handling; only test no-pad cases.
    shapes = [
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
    ok = True
    method_names = {0: "avg", 1: "max", 2: "min"}
    with Device() as dev:
        for H, W, C, kH, kW, sh, sw, ph, pw, method, tol in shapes:
            print(f"  pool {method_names[method]:>3} {H}x{W}x{C} k={kH}x{kW} s={sh} p={ph} ... ",
                  end="", flush=True)
            inp = np.random.randn(H, W, C).astype(np.float32) * 0.5
            out_npu = pool_f32(dev, inp, H, W, C, kH, kW, sh, sw, ph, pw,
                               method=method)
            # CPU reference
            H_out = (H + 2 * ph - kH) // sh + 1
            W_out = (W + 2 * pw - kW) // sw + 1
            ref = np.zeros((H_out, W_out, C), dtype=np.float32)
            inp16 = inp.astype(np.float16).astype(np.float32)
            for h in range(H_out):
                for w in range(W_out):
                    patch = inp16[h*sh:h*sh+kH, w*sw:w*sw+kW, :]
                    if method == 0:
                        ref[h, w, :] = patch.mean(axis=(0, 1))
                    elif method == 1:
                        ref[h, w, :] = patch.max(axis=(0, 1))
                    else:
                        ref[h, w, :] = patch.min(axis=(0, 1))
            ref_fp16 = ref.astype(np.float16).astype(np.float32)
            max_err = np.max(np.abs(out_npu - ref_fp16))
            passed = max_err < tol
            print(f"max_err={max_err:.6f}  {'PASS' if passed else 'FAIL'}")
            ok &= passed
    return ok


# ---------------------------------------------------------------------------
# Validation rejection tests
# ---------------------------------------------------------------------------

def expect_error(exc_type, fn, label):
    """Return True if *fn* raises *exc_type*."""
    try:
        fn()
        print(f"  {label} ... FAIL (no exception)")
        return False
    except exc_type:
        print(f"  {label} ... PASS")
        return True
    except Exception as e:
        print(f"  {label} ... FAIL (got {type(e).__name__}: {e})")
        return False


def test_validation():
    """Verify invalid dims raise ValueError, not NPU timeout."""
    from rknpu.compute import pool_f32
    print("\n=== Validation rejection tests ===")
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

    # EW: C > 8192
    ok &= expect_error(ValueError, lambda: elementwise_add_f32(
        None,
        np.zeros((8, 9000), dtype=np.float32),
        np.zeros((8, 9000), dtype=np.float32),
    ), "ew_add C=9000 (exceeds 8192)")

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
    from rknpu.regcmd import fill_matmul_descriptors, PREC_FP16_CFG
    ok &= expect_error(ValueError, lambda: fill_matmul_descriptors(
        4096, 4096, 16, 0, 0, 0, False, PREC_FP16_CFG,
    ), "matmul CBUF overflow (M=4096, K=4096)")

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


if __name__ == "__main__":
    np.random.seed(42)
    all_ok = True

    # --- Original smoke tests ---
    print("=== Smoke tests ===")

    # Matmul tests
    for M, K, N in [(1, 32, 16), (4, 64, 32), (16, 128, 64)]:
        all_ok &= test_matmul(M, K, N)

    # ReLU fusion tests
    for M, K, N in [(4, 64, 32), (16, 128, 64)]:
        all_ok &= test_matmul_relu(M, K, N)

    # Linear tests
    for M, K, N in [(4, 64, 32), (16, 128, 64)]:
        all_ok &= test_linear(M, K, N)

    # Elementwise add tests (H must be multiple of 8)
    for H, C in [(256, 768), (128, 64), (32, 32)]:
        all_ok &= test_elementwise_add(H, C)

    # Elementwise mul tests
    for H, C in [(256, 768), (128, 64), (32, 32)]:
        all_ok &= test_elementwise_mul(H, C)

    # Broadcast elementwise add_vec tests
    for M, N in [(4, 32), (16, 768), (64, 128)]:
        all_ok &= test_ew_add_vec(M, N)

    # Broadcast elementwise mul_vec tests
    for M, N in [(4, 32), (16, 768), (64, 128)]:
        all_ok &= test_ew_mul_vec(M, N)

    # Linear NPU tests (matmul + bias on NPU, chained submit)
    for M, K, N in [(4, 64, 32), (16, 128, 64)]:
        all_ok &= test_linear_npu(M, K, N)

    all_ok &= test_pool()
    all_ok &= test_conv2d()

    # --- Validation rejection tests (no device needed) ---
    all_ok &= test_validation()

    # --- Extended shape sweeps ---
    all_ok &= sweep_matmul()
    all_ok &= sweep_ew_add()
    all_ok &= sweep_ew_mul()
    all_ok &= sweep_ew_add_vec()
    all_ok &= sweep_ew_mul_vec()
    all_ok &= sweep_linear_npu()
    all_ok &= sweep_conv2d()
    all_ok &= sweep_pool()

    print()
    print("All tests passed!" if all_ok else "Some tests FAILED.")
