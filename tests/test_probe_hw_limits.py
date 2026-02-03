#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Hardware limit probing tests.

Tests that verify empirically discovered hardware limits on the RK3588 NPU.
These limits were found by running single-task operations and checking for
correct output vs timeouts or silent corruption.

Verified limits:

1. CNA matmul: max N_aligned = 8192 per single task.
   - The 14-bit weight_kernels register can encode up to 16383, but the
     hardware silently produces wrong results for N_aligned > 8192.
   - Software N-tiling (NPU_MAX_N_PER_SUBMIT=8192) is required.

2. DPU EW cube_w: max effective width = 8176 (cube_w=8175).
   - cube_w=8175 (C=8176) PASS, cube_w=8176 (C=8177) times out.
   - cube_c (channel dim) works up to 8192 — only cube_w has this limit.

3. DPU EW cube_c: works up to 8192 (full 13-bit range).
   - elementwise_add_vec with N_aligned=8192 works fine.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import ctypes
import numpy as np

from rknpu.device import RknpuTask, MEM_TASK
from rknpu.regcmd import (
    REGCMD_COUNT, REGCFG_AMOUNT,
    TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR,
    gen_matmul_fp16, pad_m,
)
from rknpu.layout import feature_index
from rknpu.compute import (
    align_up, weight_buffer_size_fp16, pack_weights_fp16,
    elementwise_add_f32, elementwise_add_vec_f32,
)

from tests.conftest import get_device, close_device, check_result, fp16_ref


TASK_SIZE = ctypes.sizeof(RknpuTask)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _single_task_matmul_fp16(dev, A_f32, W_f32, M, K, N):
    """Run a single-task FP16 matmul with arbitrary N (no software N-tiling).

    This bypasses NPU_MAX_N_PER_SUBMIT — the hardware's kernel_groups
    register handles weight streaming.  Used to probe hardware limits.
    """
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)
    Mp = pad_m(M)
    C2_in = 8
    C2_out = 4

    input_size = Mp * K_aligned * 2
    output_size = Mp * N_aligned * 4
    weight_size = weight_buffer_size_fp16(K, N)
    regcmd_size = REGCMD_COUNT * 8

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    weight_buf = dev.alloc(weight_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(TASK_SIZE, MEM_TASK)

    try:
        W_fp16 = W_f32.astype(np.float16)
        pack_weights_fp16(weight_buf, W_fp16, K, N)
        dev.sync_to_device(weight_buf)

        inp = input_buf.as_np(np.float16, count=Mp * K_aligned)
        inp[:] = 0
        A_fp16 = A_f32.astype(np.float16)
        m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
        k_vals = np.arange(K, dtype=np.intp).reshape(1, K)
        idx = feature_index(K_aligned, Mp, 1, C2_in, k_vals + 1, m_vals + 1, 1)
        inp[idx.ravel()] = A_fp16.ravel()
        dev.sync_to_device(input_buf)

        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
        gen_matmul_fp16(
            ops, M, K_aligned, N_aligned,
            input_buf.dma_addr, weight_buf.dma_addr, output_buf.dma_addr,
        )

        t = RknpuTask()
        t.enable_mask = TASK_ENABLE_MASK
        t.int_mask = TASK_INT_MASK
        t.int_clear = TASK_INT_CLEAR
        t.regcfg_amount = REGCFG_AMOUNT
        t.regcmd_addr = regcmd_buf.dma_addr
        task_buf.write_bytes(bytes(t))

        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(Mp * N_aligned * 4)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out = output_buf.as_np(np.float32, count=Mp * N_aligned)
        m_vals2 = np.arange(M, dtype=np.intp).reshape(M, 1)
        n_vals = np.arange(N, dtype=np.intp).reshape(1, N)
        out_idx = feature_index(N_aligned, Mp, 1, C2_out, n_vals + 1, m_vals2 + 1, 1)
        return out[out_idx.ravel()].reshape(M, N)
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(weight_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# Test 1: Verify matmul N=8192 boundary
# ---------------------------------------------------------------------------

def test_matmul_n_boundary():
    """Verify N_aligned=8192 works but N_aligned=8208 fails or gives wrong output."""
    print("\n=== Verify: matmul N boundary at 8192 ===")
    ok = True

    # N=8192 should work
    close_device()
    dev = get_device()
    M, K, N = 1, 64, 8192
    np.random.seed(42)
    A = np.random.randn(M, K).astype(np.float32) * 0.1
    W = np.random.randn(K, N).astype(np.float32) * 0.1
    try:
        result = _single_task_matmul_fp16(dev, A, W, M, K, N)
        ref = fp16_ref(A, W)
        ok &= check_result("matmul_boundary", result, ref, 0.05,
                            f"N={N} (should PASS)")
    except Exception as e:
        print(f"  FAIL N={N} — {type(e).__name__}: {e}")
        ok = False

    # N=8208 (next aligned value after 8192) should fail or give wrong output
    close_device()
    dev = get_device()
    N = 8208
    np.random.seed(42)
    A = np.random.randn(M, K).astype(np.float32) * 0.1
    W = np.random.randn(K, N).astype(np.float32) * 0.1
    try:
        result = _single_task_matmul_fp16(dev, A, W, M, K, N)
        ref = fp16_ref(A, W)
        err = np.max(np.abs(result - ref))
        if err > 0.1:
            print(f"  matmul_boundary N={N} (expected FAIL) ... "
                  f"max_err={err:.4f} — confirmed wrong output PASS")
        else:
            print(f"  matmul_boundary N={N} (expected FAIL) ... "
                  f"max_err={err:.4f} — unexpectedly correct! FAIL")
            ok = False
    except RuntimeError:
        print(f"  matmul_boundary N={N} (expected FAIL) ... "
              f"timeout/error — confirmed PASS")

    close_device()
    return ok


# ---------------------------------------------------------------------------
# Test 2: Verify EW cube_w boundary at 8176
# ---------------------------------------------------------------------------

def test_ew_width_boundary():
    """Verify EW cube_w=8175 (C=8176) works, cube_w=8176 (C=8177) fails."""
    print("\n=== Verify: EW cube_w boundary at 8176 ===")
    ok = True

    # C=8176 should work
    close_device()
    dev = get_device()
    H, C = 8, 8176
    np.random.seed(42)
    A = np.random.randn(H, C).astype(np.float32) * 0.5
    B = np.random.randn(H, C).astype(np.float32) * 0.5
    try:
        result = elementwise_add_f32(dev, A, B)
        ref = (A.astype(np.float16) + B.astype(np.float16)).astype(np.float32)
        ok &= check_result("ew_boundary", result, ref, 0.01,
                            f"C={C} (should PASS)")
    except Exception as e:
        print(f"  FAIL C={C} — {type(e).__name__}: {e}")
        ok = False

    # C=8177 should be rejected by validation (after our fix)
    close_device()
    dev = get_device()
    C = 8177
    try:
        elementwise_add_f32(dev, np.zeros((H, C), dtype=np.float32),
                            np.zeros((H, C), dtype=np.float32))
        print(f"  ew_boundary C={C} (expected ValueError) ... "
              f"no exception — FAIL")
        ok = False
    except ValueError:
        print(f"  ew_boundary C={C} (expected ValueError) ... "
              f"correctly rejected PASS")
    except Exception as e:
        print(f"  ew_boundary C={C} — {type(e).__name__}: {e}")
        ok = False

    close_device()
    return ok


# ---------------------------------------------------------------------------
# Test 3: Verify EW cube_c works up to 8192
# ---------------------------------------------------------------------------

def test_ew_channel_full_range():
    """Verify EW cube_c dimension works up to 8192 (full 13-bit range)."""
    print("\n=== Verify: EW cube_c works up to 8192 ===")
    ok = True

    close_device()
    dev = get_device()

    # elementwise_add_vec puts N into cube_c
    for N in [8128, 8176, 8192]:
        M = 4
        np.random.seed(42)
        A = np.random.randn(M, N).astype(np.float32) * 0.5
        b = np.random.randn(N).astype(np.float32) * 0.5
        try:
            result = elementwise_add_vec_f32(dev, A, b)
            ref = (A.astype(np.float16) + b.astype(np.float16)).astype(np.float32)
            ok &= check_result("ew_cube_c", result, ref, 0.01,
                                f"N={N} (cube_c={N-1})")
        except Exception as e:
            print(f"  FAIL N={N} — {type(e).__name__}: {e}")
            ok = False

    close_device()
    return ok


# ---------------------------------------------------------------------------
# Test 4: Software N-tiling correctness for N > 8192
# ---------------------------------------------------------------------------

def test_software_n_tiling_correctness():
    """Verify that software N-tiling produces correct results for N > 8192.

    This uses the standard matmul_f32 which does software N-tiling, confirming
    the tiling logic is correct for the shapes that single-task fails on.
    """
    print("\n=== Verify: software N-tiling correctness ===")
    ok = True

    from rknpu.compute import matmul_f32, prepare_weights_fp16

    close_device()
    dev = get_device()

    for M, K, N, tol in [(1, 64, 11008, 0.05), (4, 64, 16384, 0.05),
                          (1, 128, 11008, 0.1)]:
        np.random.seed(42)
        A = np.random.randn(M, K).astype(np.float32) * 0.1
        W = np.random.randn(K, N).astype(np.float32) * 0.1
        wbuf = prepare_weights_fp16(dev, W, K, N)
        try:
            result = matmul_f32(dev, A, wbuf, N)
            ref = fp16_ref(A, W)
            ok &= check_result("sw_n_tile", result, ref, tol,
                                f"M={M}, K={K}, N={N}")
        except Exception as e:
            print(f"  FAIL M={M}, K={K}, N={N} — {type(e).__name__}: {e}")
            ok = False
        dev.free(wbuf)

    close_device()
    return ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all():
    """Run all hardware limit verification tests. Returns True if all pass."""
    np.random.seed(42)
    ok = True

    ok &= test_matmul_n_boundary()
    ok &= test_ew_width_boundary()
    ok &= test_ew_channel_full_range()
    ok &= test_software_n_tiling_correctness()

    print()
    print("probe: ALL PASSED" if ok else "probe: SOME FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_all() else 1)
