#!/usr/bin/env python3
"""Simple test to capture matmul debug output."""

import os
import sys
import numpy as np

# Enable debug logging BEFORE importing rknpu
os.environ['RKNPU_DEBUG'] = '1'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rknpu import Device, matmul_f32, prepare_weights_fp16

# ANSI colors for output
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'

print(f"{C_GREEN}{'='*70}{C_END}")
print(f"{C_GREEN}Testing matmul_f32 with debug instrumentation{C_END}")
print(f"{C_GREEN}{'='*70}{C_END}")

try:
    dev = Device()

    # Small test: M=4, K=32, N=16
    M, K, N = 4, 32, 16
    A = np.random.randn(M, K).astype(np.float32) * 0.5
    W = np.random.randn(K, N).astype(np.float32) * 0.5

    print(f"\nTest parameters: M={M}, K={K}, N={N}")
    print(f"A shape: {A.shape}, W shape: {W.shape}")

    # Prepare weights
    weights_buf = prepare_weights_fp16(dev, W, K, N)
    print(f"\nWeights buffer: dma_addr=0x{weights_buf.dma_addr:08x}, size={weights_buf.size}")

    # Run matmul
    result = matmul_f32(dev, A, weights_buf, N, core_mask=0x1)

    print(f"\n{C_GREEN}Result shape: {result.shape}{C_END}")
    print(f"Result sample: {result[0, :4]}")

    # Verify correctness
    expected = A @ W
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-3)

    print(f"\n{C_GREEN}✓ Test passed!{C_END}")
    print(f"{C_GREEN}{'='*70}{C_END}")

    dev.free(weights_buf)
    dev.close()

except Exception as e:
    print(f"\n{C_RED}Test failed: {e}{C_END}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
