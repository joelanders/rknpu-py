# SPDX-License-Identifier: GPL-3.0-or-later
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def err(name, got, ref):
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    nmse = np.sum((got - ref) ** 2) / max(np.sum(ref ** 2), 1e-30)
    print(f"{name:<28} shape={str(ref.shape):<16} max_abs_err={np.max(np.abs(got - ref)):.4f}  nmse={nmse:.1e}")


def bench(fn, n=20):
    fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3
