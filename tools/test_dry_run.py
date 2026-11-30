#!/usr/bin/env python3
"""Test script that runs rknpu-py in DRY_RUN mode (no hardware access)."""

import os
import sys
import numpy as np

# IMPORTANT: Enable both debug logging AND dry-run mode BEFORE importing rknpu
os.environ['RKNPU_DEBUG'] = '1'
os.environ['RKNPU_DRY_RUN'] = '1'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rknpu import Device, elementwise_add_f32

# ANSI colors for output
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_RED = '\033[91m'
C_YELLOW = '\033[93m'

print(f"{C_YELLOW}{'='*70}{C_END}")
print(f"{C_YELLOW}DRY_RUN MODE: No actual NPU hardware operations{C_END}")
print(f"{C_YELLOW}{'='*70}{C_END}\n")

try:
    # This should work without any hardware!
    dev = Device()

    # Simple test: H=8, C=16 (C must be multiple of 8)
    H, C = 8, 16
    A = np.random.randn(H, C).astype(np.float32) * 10
    B = np.random.randn(H, C).astype(np.float32) * 10

    print(f"\nTest parameters: H={H}, C={C}")
    print(f"A shape: {A.shape}, B shape: {B.shape}")
    print(f"A sample: {A[0, :4]}")
    print(f"B sample: {B[0, :4]}")

    # This will generate all the debug output but NOT touch the hardware
    result = elementwise_add_f32(dev, A, B)

    print(f"\n{C_GREEN}Result shape: {result.shape}{C_END}")
    print(f"Result sample: {result[0, :4]}")
    print(f"\n{C_GREEN}✓ DRY_RUN test completed successfully!{C_END}")
    print(f"{C_GREEN}✓ No hardware was accessed{C_END}")
    print(f"{C_YELLOW}{'='*70}{C_END}")

    dev.close()

except Exception as e:
    print(f"\n{C_RED}Test failed: {e}{C_END}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
