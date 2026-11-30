#!/usr/bin/env python3
"""Test matmul with different sizes to show tiling behavior."""

import os
import sys
import numpy as np

# IMPORTANT: Enable DRY_RUN mode to avoid hardware access
os.environ['RKNPU_DRY_RUN'] = '1'
os.environ['RKNPU_DEBUG'] = '1'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from rknpu import Device, matmul_f32, prepare_weights_fp16
from rknpu.regcmd import NPU_MAX_N_PER_SUBMIT

# ANSI colors
C_END = '\033[0m'
C_GREEN = '\033[92m'
C_YELLOW = '\033[93m'
C_CYAN = '\033[96m'
C_BOLD = '\033[1m'

print(f"{C_YELLOW}{'='*70}{C_END}")
print(f"{C_YELLOW}{C_BOLD}Matmul Size Sweep - DRY_RUN MODE{C_END}")
print(f"{C_YELLOW}{'='*70}{C_END}\n")

# Test configurations: (M, K, N, description)
TESTS = [
    (4, 32, 16, "Small N - No tiling (N=16 < MAX_N=32768)"),
    (4, 32, 256, "Medium N - No tiling (N=256 < MAX_N=32768)"),
    (4, 32, 1024, "Larger N - No tiling (N=1024 < MAX_N=32768)"),
    (4, 32, 32768, "Max N - Boundary (N=32768 = MAX_N)"),
    (4, 32, 40000, "Large N - 2 tiles (N=40000 > MAX_N, needs 2 tiles)"),
    (4, 32, 65536, "Very large N - 2 tiles (N=65536 needs 2 tiles)"),
    (4, 32, 100000, "Huge N - 4 tiles (N=100000 needs 4 tiles)"),
]

print(f"{C_CYAN}NPU_MAX_N_PER_SUBMIT = {NPU_MAX_N_PER_SUBMIT}{C_END}\n")
print(f"{C_CYAN}Testing {len(TESTS)} different N sizes...{C_END}\n")

dev = Device()

for i, (M, K, N, desc) in enumerate(TESTS):
    print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
    print(f"{C_GREEN}{C_BOLD}TEST {i+1}/{len(TESTS)}: M={M}, K={K}, N={N}{C_END}")
    print(f"{C_GREEN}{desc}{C_END}")
    print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}\n")

    # Create test data
    A = np.random.randn(M, K).astype(np.float32) * 0.1
    W = np.random.randn(K, N).astype(np.float32) * 0.1

    # Calculate expected number of tiles
    n_tiles = (N + NPU_MAX_N_PER_SUBMIT - 1) // NPU_MAX_N_PER_SUBMIT
    print(f"{C_CYAN}Expected N-tiles: {n_tiles}{C_END}")

    # Prepare weights (this will also be in dry-run mode)
    print(f"{C_CYAN}Preparing weights...{C_END}")
    weights_buf = prepare_weights_fp16(dev, W, K, N)
    print(f"{C_CYAN}Weights: dma_addr=0x{weights_buf.dma_addr:08x}, size={weights_buf.size} bytes{C_END}")

    # Run matmul (dry-run mode, so no actual execution)
    print(f"{C_CYAN}Running matmul...{C_END}")
    result = matmul_f32(dev, A, weights_buf, N, core_mask=0x1)

    print(f"\n{C_GREEN}Result shape: {result.shape}{C_END}")
    print(f"{C_GREEN}✓ Test {i+1} complete{C_END}")

    dev.free(weights_buf)

dev.close()

print(f"\n{C_GREEN}{C_BOLD}{'='*70}{C_END}")
print(f"{C_GREEN}{C_BOLD}ALL TESTS COMPLETE{C_END}")
print(f"{C_YELLOW}NOTE: All output is zeros (DRY_RUN mode - no actual execution){C_END}")
print(f"{C_GREEN}{C_BOLD}{'='*70}{C_END}")
