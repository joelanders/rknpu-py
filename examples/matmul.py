# SPDX-License-Identifier: GPL-3.0-or-later
"""FP16 matmul on the NPU against numpy.

MatmulContext preallocates the DMA buffers and register commands and tiles
M and N to fit the NPU's convolution buffer.
"""
import numpy as np
from _common import err, bench

from rknpu import Device, MatmulContext, prepare_weights_fp16

rng = np.random.default_rng(0)

with Device() as dev:
    for M, K, N in [(1, 768, 768), (64, 768, 3072), (256, 2048, 2048)]:
        A = rng.standard_normal((M, K), dtype=np.float32)
        W = rng.standard_normal((K, N), dtype=np.float32) / np.sqrt(K)
        wbuf = prepare_weights_fp16(dev, W, K, N)

        ctx = MatmulContext(dev, K, N)
        err(f"matmul {M}x{K}x{N}", ctx.run(A, M, wbuf), A @ W)
        t_npu = bench(lambda: ctx.run(A, M, wbuf))
        t_cpu = bench(lambda: A @ W)
        print(f"{'':<28} npu {t_npu:7.2f} ms   numpy {t_cpu:7.2f} ms")
        ctx.free()
        dev.free(wbuf)
