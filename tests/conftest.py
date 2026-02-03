# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared fixtures and helpers for rknpu tests."""
import numpy as np
from rknpu import Device


_device = None


def get_device():
    """Return a shared Device instance (opened once per process)."""
    global _device
    if _device is None:
        _device = Device()
    return _device


def check_result(name, result, reference, tolerance, extra=""):
    """Compare result vs reference, print PASS/FAIL, return bool."""
    max_err = np.max(np.abs(result - reference))
    mean_err = np.mean(np.abs(result - reference))
    tag = f"  {name}"
    if extra:
        tag += f" {extra}"
    tag += f" ... max_err={max_err:.6f}  mean_err={mean_err:.6f}  "
    ok = max_err < tolerance
    print(f"{tag}{'PASS' if ok else 'FAIL'}")
    return ok


def fp16_ref(A, W):
    """CPU reference: FP16-precision matmul."""
    return A.astype(np.float16).astype(np.float32) @ W.astype(np.float16).astype(np.float32)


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
