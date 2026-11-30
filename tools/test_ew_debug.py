#!/usr/bin/env python3
"""Simple test to verify debug instrumentation is working."""

import os
import sys
import numpy as np

# Enable debug logging BEFORE importing rknpu
os.environ['RKNPU_DEBUG'] = '1'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rknpu import Device, elementwise_add_f32

# ANSI colors for output
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'

print(f"{C_GREEN}{'='*70}{C_END}")
print(f"{C_GREEN}Testing elementwise_add with debug instrumentation{C_END}")
print(f"{C_GREEN}{'='*70}{C_END}")

try:
    dev = Device()

    # Simple test: H=8, C=16 (C must be multiple of 8)
    H, C = 8, 16
    A = np.random.randn(H, C).astype(np.float32) * 10
    B = np.random.randn(H, C).astype(np.float32) * 10

    print(f"\nTest parameters: H={H}, C={C}")
    print(f"A shape: {A.shape}, B shape: {B.shape}")
    print(f"A sample: {A[0, :4]}")
    print(f"B sample: {B[0, :4]}")

    # This should trigger all the debug output
    result = elementwise_add_f32(dev, A, B)

    print(f"\n{C_GREEN}Result shape: {result.shape}{C_END}")
    print(f"Result sample: {result[0, :4]}")

    # Verify correctness
    expected = (A.astype(np.float16) + B.astype(np.float16)).astype(np.float32)
    np.testing.assert_allclose(result, expected, rtol=1e-3, atol=1e-3)

    print(f"\n{C_GREEN}✓ Test passed!{C_END}")
    print(f"{C_GREEN}{'='*70}{C_END}")

    dev.close()

except Exception as e:
    print(f"\n{C_RED}Test failed: {e}{C_END}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
