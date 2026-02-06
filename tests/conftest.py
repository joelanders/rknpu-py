# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared fixtures and helpers for rknpu tests."""
import gc
import numpy as np
import pytest
from rknpu import Device
from rknpu.graph import _BufferPool


_device = None


@pytest.fixture
def dev():
    """Device fixture - opens and closes NPU device for each test."""
    d = Device()
    yield d
    d.reset()
    d.close()


@pytest.fixture
def pool(dev):
    """Buffer pool fixture - creates a pool from the device."""
    return _BufferPool(dev)


def get_device():
    """Return a shared Device instance (opened once per process)."""
    global _device
    if _device is None:
        _device = Device()
    return _device


def close_device():
    """Close and discard the shared device. Forces GC to release DMA mmaps.

    Call between test suites to avoid accumulated NPU state causing EINVAL
    on large submissions.
    """
    global _device
    if _device is not None:
        _device.reset()
        _device.close()
        _device = None
    gc.collect()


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


def assert_close(name, result, reference, tolerance, extra=""):
    """Compare result vs reference, print PASS/FAIL, and assert on failure."""
    max_err = np.max(np.abs(result - reference))
    mean_err = np.mean(np.abs(result - reference))
    tag = f"  {name}"
    if extra:
        tag += f" {extra}"
    tag += f" ... max_err={max_err:.6f}  mean_err={mean_err:.6f}  "
    ok = max_err < tolerance
    print(f"{tag}{'PASS' if ok else 'FAIL'}")
    assert ok, f"{name} {extra}: max_err={max_err:.6f} > tolerance={tolerance}"
    return True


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
