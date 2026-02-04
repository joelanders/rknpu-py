# SPDX-License-Identifier: GPL-3.0-or-later
"""NPU data layout helpers for the RK3588 tiled memory format.

The NPU does not use standard row-major layout.  Feature data and weights
are stored in hardware-specific tiled formats.

Feature data layout: ``[C/C2, H, W, C2]``
    C2 depends on the data type:
      FP16 -> C2=8,  INT8 -> C2=16,  FP32 -> C2=4,  INT32 -> C2=4

Weight layout: tiles of ``(kernels_per_group x 32)``
    FP16: 16 kernels x 32 channels
    INT8: 32 kernels x 32 channels

All index functions use **1-based** indices (matching the original rk3588-npu
C code).  They accept both scalar ints and numpy arrays for vectorised
scatter / gather.

Ported from rknpu (GPL-3.0, Jasbir Matharu <jasjnuk@gmail.com>).
"""


def feature_index(C, H, W, C2, c, h, w):
    """Return the flat element index for channel *c*, row *h*, column *w*.

    All of *c*, *h*, *w* are **1-based**.  Works element-wise with numpy
    arrays (no explicit loops needed).

    The tiled layout is ``[C/C2, H, W, C2]`` flattened in row-major order.
    """
    plane = (c - 1) // C2
    base = plane * H * W * C2
    offset = (c - 1) % C2
    return base + C2 * ((h - 1) * W + (w - 1)) + offset


def weight_index_fp16(C, k, c):
    """Return the flat element index for kernel *k*, channel *c* (FP16).

    Tiles of 16 kernels x 32 channels.  *k* and *c* are **1-based**.
    *C* is the total (aligned) channel count.
    """
    kpg = (k - 1) // 16
    cpg = (c - 1) // 32
    base = (cpg * 32) * 16 + kpg * 16 * C
    return base + (c - 1) % 32 + ((k - 1) % 16) * 32


def weight_index_int8(C, k, c):
    """Return the flat element index for kernel *k*, channel *c* (INT8).

    Tiles of 32 kernels x 32 channels.  *k* and *c* are **1-based**.
    *C* is the total (aligned) channel count.
    """
    kpg = (k - 1) // 32
    cpg = (c - 1) // 32
    base = (cpg * 32) * 32 + kpg * 32 * C
    return base + (c - 1) % 32 + ((k - 1) % 32) * 32


# BF16 and INT16 use the same tile layout as FP16 (16 kernels x 32 channels,
# 2 bytes per element).
weight_index_bf16 = weight_index_fp16
weight_index_int16 = weight_index_fp16
