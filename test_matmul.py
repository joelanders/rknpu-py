#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke test for RKNPU Python driver: FP32 matmul."""
import numpy as np
from rknpu import Device
from rknpu.compute import matmul_f32, linear_f32, elementwise_add_f32, prepare_weights_fp16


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


if __name__ == "__main__":
    np.random.seed(42)
    all_ok = True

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

    all_ok &= test_pool()
    all_ok &= test_conv2d()

    print()
    print("All tests passed!" if all_ok else "Some tests FAILED.")
