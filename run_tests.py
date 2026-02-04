#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run all rknpu tests."""
import sys
import os

# Ensure the package root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from tests.conftest import close_device
from tests.test_layout import run_all as layout
from tests.test_validation import run_all as validation
from tests.test_matmul_fp16 import run_all as matmul_fp16
from tests.test_matmul_int8 import run_all as matmul_int8
from tests.test_matmul_bf16 import run_all as matmul_bf16
from tests.test_matmul_int16 import run_all as matmul_int16
from tests.test_matmul_context import run_all as matmul_context
from tests.test_linear import run_all as linear
from tests.test_elementwise import run_all as elementwise
from tests.test_conv2d import run_all as conv2d
from tests.test_pool import run_all as pool
from tests.test_chaining import run_all as chaining
from tests.test_activations import run_all as activations
from tests.test_probe_hw_limits import run_all as probe

ok = True

# Pure math first (fast, no device)
ok &= layout()
ok &= validation()

# Device tests — close_device() between suites to reset NPU state and
# release accumulated DMA mmaps, preventing EINVAL on large submissions.
ok &= matmul_fp16()
close_device()

ok &= matmul_int8()
close_device()

ok &= matmul_bf16()
close_device()

ok &= matmul_int16()
close_device()

ok &= matmul_context()
close_device()

ok &= linear()
close_device()

ok &= elementwise()
ok &= conv2d()
ok &= pool()
ok &= chaining()
close_device()

ok &= activations()
close_device()

# Hardware limit verification (uses fresh device per test)
ok &= probe()
close_device()

print()
print("=" * 50)
print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
print("=" * 50)

sys.exit(0 if ok else 1)
