#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run all rknpu tests."""
import sys
import os

# Ensure the package root is on the path
sys.path.insert(0, os.path.dirname(__file__))

from tests.test_layout import run_all as layout
from tests.test_validation import run_all as validation
from tests.test_matmul_fp16 import run_all as matmul_fp16
from tests.test_matmul_int8 import run_all as matmul_int8
from tests.test_matmul_context import run_all as matmul_context
from tests.test_linear import run_all as linear
from tests.test_elementwise import run_all as elementwise
from tests.test_conv2d import run_all as conv2d
from tests.test_pool import run_all as pool
from tests.test_chaining import run_all as chaining

ok = True

# Pure math first (fast, no device)
ok &= layout()
ok &= validation()

# Device tests
ok &= matmul_fp16()
ok &= matmul_int8()
ok &= matmul_context()
ok &= linear()
ok &= elementwise()
ok &= conv2d()
ok &= pool()
ok &= chaining()

print()
print("=" * 50)
print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
print("=" * 50)

sys.exit(0 if ok else 1)
