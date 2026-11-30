#!/usr/bin/env python3
"""Test script to run rknpu-py with debug instrumentation enabled."""

import os
import sys
import numpy as np

# Enable debug logging BEFORE importing rknpu
os.environ['RKNPU_DEBUG'] = '1'

# Add the parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rknpu import Device, elementwise_add_f32, matmul_f32, prepare_weights_fp16

# ANSI colors
COLORS = {
    'header': '\033[95m',
    'okblue': '\033[94m',
    'okcyan': '\033[96m',
    'okgreen': '\033[92m',
    'warning': '\033[93m',
    'fail': '\033[91m',
    'endc': '\033[0m',
    'bold': '\033[1m',
}

def test_elementwise_add():
    """Test elementwise addition with debug output."""
    print("\n" + "="*70)
    print("TEST: elementwise_add_f32")
    print("="*70)

    dev = Device()

    # Simple test case
    H, C = 8, 16  # C must be multiple of 8 for FP16
    A = np.random.randn(H, C).astype(np.float32) * 10
    B = np.random.randn(H, C).astype(np.float32) * 10

    print(f"\nInput shapes: A={A.shape}, B={B.shape}")
    print(f"A[0,:4] = {A[0,:4]}")
    print(f"B[0,:4] = {B[0,:4]}")

    result = elementwise_add_f32(dev, A, B)

    print(f"\nResult shape: {result.shape}")
    print(f"result[0,:4] = {result[0,:4]}")

    # Verify correctness
    expected = A + B
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-3)
    print(f"\n{COLORS['okgreen']}✓ Test passed!{COLORS['endc']}")

    dev.close()


def test_matmul():
    """Test matrix multiplication with debug output."""
    print("\n" + "="*70)
    print("TEST: matmul_f32")
    print("="*70)

    dev = Device()

    M, K, N = 4, 32, 16
    A = np.random.randn(M, K).astype(np.float32)
    W = np.random.randn(K, N).astype(np.float32)

    print(f"\nShapes: A={A.shape}, W={W.shape}")

    # Prepare weights
    weights_buf = prepare_weights_fp16(dev, W, K, N)
    print(f"Weights buffer: dma_addr=0x{weights_buf.dma_addr:08x}, size={weights_buf.size}")

    print(f"\nA[0,:4] = {A[0,:4]}")
    print(f"W[:4,0] = {W[:4,0]}")

    result = matmul_f32(dev, A, weights_buf, N, core_mask=0x1)

    print(f"\nResult shape: {result.shape}")
    print(f"result[0,:4] = {result[0,:4]}")

    # Verify correctness
    expected = A @ W
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-3)
    print(f"\n{COLORS['okgreen']}✓ Test passed!{COLORS['endc']}")

    dev.free(weights_buf)
    dev.close()


if __name__ == "__main__":
    try:
        test_elementwise_add()
        test_matmul()
        print("\n" + "="*70)
        print(f"{COLORS['okgreen']}{COLORS['bold']}ALL TESTS PASSED{COLORS['endc']}")
        print("="*70)
    except Exception as e:
        print(f"\n{COLORS['fail']}TEST FAILED: {e}{COLORS['endc']}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
