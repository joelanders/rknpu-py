# SPDX-License-Identifier: GPL-3.0-or-later
"""Layer 2: High-level compute operations for the RK3588 NPU.

Provides ready-to-use matmul, conv2d, and pooling that handle multi-core
dispatch, N-tiling, data layout conversion, and FP32 <-> FP16 conversion.

Ported from rknpu (GPL-3.0, Jasbir Matharu <jasjnuk@gmail.com>).
"""
from dataclasses import dataclass

import ctypes
import numpy as np

from .device import (
    RknpuTask, MEM_TASK,
)
from . import debug
from .regcmd import (
    REGCMD_COUNT, REGCFG_AMOUNT, REGCMD_COUNT_PPU, REGCFG_AMOUNT_PPU,
    REGCMD_COUNT_EW, REGCFG_AMOUNT_EW,
    REGCMD_COUNT_LUT_UPLOAD, REGCFG_AMOUNT_LUT_UPLOAD,
    REGCMD_COUNT_MODE6, REGCFG_AMOUNT_MODE6,
    TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR,
    TASK_ENABLE_MASK_MODE6, TASK_INT_MASK_MODE6, TASK_INT_CLEAR_MODE6,
    TASK_PPU_ENABLE_MASK, TASK_PPU_INT_MASK, TASK_PPU_INT_CLEAR,
    TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR,
    NPU_MAX_N_PER_SUBMIT, NPU_CBUF_BANK_SIZE, NPU_CBUF_BANKS,
    NPU_MAX_DPU_DIM, NPU_MAX_EW_WIDTH,
    PREC_FLOAT16,
    gen_matmul_fp16, gen_matmul_int8,
    gen_matmul_bf16, gen_matmul_int16,
    gen_conv_fp16, gen_pool,
    gen_elementwise, gen_ew_op, gen_bs_mul,
    gen_lut_upload, gen_lut_execute,
    pad_m,
)
from .tiling import apply_pc_chaining
from .layout import (
    feature_index, weight_index_fp16, weight_index_int8,
    weight_index_bf16, weight_index_int16,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def align_up(val, align):
    return ((val + align - 1) // align) * align


@dataclass
class Segment:
    """A work segment for multi-core N-tiling."""
    n_offset: int   # column offset into weight/kernel dimension
    n_size: int     # number of columns
    core: int       # which core (0, 1, 2)


def compute_segments(N, core_mask, n_align):
    """Split *N* across active cores with N-tiling for large slices."""
    cores = [i for i in range(3) if core_mask & (1 << i)]
    if not cores:
        return []

    per_core = (N // len(cores) // n_align) * n_align
    if per_core == 0:
        per_core = n_align

    segments = []
    offset = 0
    for idx, core in enumerate(cores):
        remaining = N - offset
        n = remaining if idx == len(cores) - 1 else min(per_core, remaining)
        if n <= 0:
            break
        tile_offset = 0
        while tile_offset < n:
            tile_n = min(NPU_MAX_N_PER_SUBMIT, n - tile_offset)
            segments.append(Segment(offset + tile_offset, tile_n, core))
            tile_offset += tile_n
        offset += n

    return segments


# ---------------------------------------------------------------------------
# Task filling
# ---------------------------------------------------------------------------

TASK_SIZE = ctypes.sizeof(RknpuTask)


def fill_task(task_buf, regcmd_dma):
    """Write a standard CNA+DPU task struct into *task_buf*."""
    t = RknpuTask()
    t.enable_mask = TASK_ENABLE_MASK
    t.int_mask = TASK_INT_MASK
    t.int_clear = TASK_INT_CLEAR
    t.regcfg_amount = REGCFG_AMOUNT
    t.regcmd_addr = regcmd_dma
    task_buf.write_bytes(bytes(t))


def fill_task_mode6(task_buf, regcmd_dma):
    """Write a mode 6 Conv task struct (CNA+DPU+DPU_RDMA) into *task_buf*."""
    t = RknpuTask()
    t.enable_mask = TASK_ENABLE_MASK_MODE6  # 0x1D includes DPU_RDMA
    t.int_mask = TASK_INT_MASK_MODE6
    t.int_clear = TASK_INT_CLEAR_MODE6
    t.regcfg_amount = REGCFG_AMOUNT_MODE6  # 126 for mode 6
    t.regcmd_addr = regcmd_dma
    task_buf.write_bytes(bytes(t))


def fill_tasks(task_buf, regcmd_dma_addrs):
    """Write multiple CNA+DPU task structs into *task_buf*."""
    for i, addr in enumerate(regcmd_dma_addrs):
        t = RknpuTask()
        t.enable_mask = TASK_ENABLE_MASK
        t.int_mask = TASK_INT_MASK
        t.int_clear = TASK_INT_CLEAR
        t.regcfg_amount = REGCFG_AMOUNT
        t.regcmd_addr = addr
        task_buf.write_bytes(bytes(t), offset=i * TASK_SIZE)


def fill_pool_task(task_buf, regcmd_dma):
    """Write a PPU task struct into *task_buf*."""
    t = RknpuTask()
    t.enable_mask = TASK_PPU_ENABLE_MASK
    t.int_mask = TASK_PPU_INT_MASK
    t.int_clear = TASK_PPU_INT_CLEAR
    t.regcfg_amount = REGCFG_AMOUNT_PPU
    t.regcmd_addr = regcmd_dma
    task_buf.write_bytes(bytes(t))


# ---------------------------------------------------------------------------
# Weight buffer sizing
# ---------------------------------------------------------------------------

def weight_buffer_size_fp16(K, N):
    return align_up(K, 32) * align_up(N, 16) * 2


def weight_buffer_size_int8(K, N):
    return align_up(K, 64) * align_up(N, 32)


def weight_buffer_size_bf16(K, N):
    return align_up(K, 32) * align_up(N, 16) * 2


def weight_buffer_size_int16(K, N):
    return align_up(K, 32) * align_up(N, 16) * 2


# ---------------------------------------------------------------------------
# Weight packing
# ---------------------------------------------------------------------------

def pack_weights_fp16(dst_buf, src_fp16, K, N):
    """Pack FP16 weights from row-major ``[K, N]`` into NPU tiled layout.

    Parameters
    ----------
    dst_buf : Buffer
        Pre-allocated DMA buffer (at least ``weight_buffer_size_fp16(K, N)``).
    src_fp16 : numpy float16 array, shape ``[K, N]``
    """
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)

    dst = dst_buf.as_np(np.float16, count=K_aligned * N_aligned)
    dst[:] = 0

    # Vectorised scatter
    n_vals = np.arange(N).reshape(N, 1)   # [N, 1]
    k_vals = np.arange(K).reshape(1, K)   # [1, K]
    dst_idx = weight_index_fp16(K_aligned, n_vals + 1, k_vals + 1)  # [N, K]
    src_idx = k_vals * N + n_vals                                    # [N, K]
    src_flat = src_fp16.ravel()
    dst[dst_idx.ravel()] = src_flat[src_idx.ravel()]


def pack_weights_int8(dst_buf, src_int8, K, N):
    """Pack INT8 weights from row-major ``[K, N]`` into NPU tiled layout."""
    K_aligned = align_up(K, 64)
    N_aligned = align_up(N, 32)

    dst = dst_buf.as_np(np.int8, count=K_aligned * N_aligned)
    dst[:] = 0

    n_vals = np.arange(N).reshape(N, 1)
    k_vals = np.arange(K).reshape(1, K)
    dst_idx = weight_index_int8(K_aligned, n_vals + 1, k_vals + 1)
    src_idx = k_vals * N + n_vals
    src_flat = src_int8.ravel()
    dst[dst_idx.ravel()] = src_flat[src_idx.ravel()]


def pack_weights_bf16(dst_buf, src_bf16_u16, K, N):
    """Pack BF16 weights (as uint16) from row-major ``[K, N]`` into NPU tiled layout.

    Parameters
    ----------
    dst_buf : Buffer
    src_bf16_u16 : numpy uint16 array, shape ``[K, N]``
        BF16 values stored as raw uint16 (since numpy lacks native bfloat16).
    """
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)

    dst = dst_buf.as_np(np.uint16, count=K_aligned * N_aligned)
    dst[:] = 0

    n_vals = np.arange(N).reshape(N, 1)
    k_vals = np.arange(K).reshape(1, K)
    dst_idx = weight_index_bf16(K_aligned, n_vals + 1, k_vals + 1)
    src_idx = k_vals * N + n_vals
    src_flat = src_bf16_u16.ravel()
    dst[dst_idx.ravel()] = src_flat[src_idx.ravel()]


def pack_weights_int16(dst_buf, src_int16, K, N):
    """Pack INT16 weights from row-major ``[K, N]`` into NPU tiled layout."""
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)

    dst = dst_buf.as_np(np.int16, count=K_aligned * N_aligned)
    dst[:] = 0

    n_vals = np.arange(N).reshape(N, 1)
    k_vals = np.arange(K).reshape(1, K)
    dst_idx = weight_index_int16(K_aligned, n_vals + 1, k_vals + 1)
    src_idx = k_vals * N + n_vals
    src_flat = src_int16.ravel()
    dst[dst_idx.ravel()] = src_flat[src_idx.ravel()]


# ---------------------------------------------------------------------------
# Convenience: prepare weights
# ---------------------------------------------------------------------------

def prepare_weights_fp16(dev, src_fp32, K, N):
    """Convert FP32 weights to FP16 and pack into a DMA buffer.

    Parameters
    ----------
    dev : Device
    src_fp32 : numpy float32 array, shape ``[K, N]``
    K, N : int

    Returns
    -------
    Buffer
        Ready for use with :func:`matmul_fp16` / :func:`matmul_f32`.
    """
    src_fp16 = np.asarray(src_fp32, dtype=np.float32).astype(np.float16)
    buf_size = weight_buffer_size_fp16(K, N)
    buf = dev.alloc(buf_size)
    pack_weights_fp16(buf, src_fp16, K, N)
    dev.sync_to_device(buf)
    return buf


def prepare_weights_bf16(dev, src_bf16_u16, K, N):
    """Pack BF16 weights (as uint16) into a DMA buffer.

    Parameters
    ----------
    dev : Device
    src_bf16_u16 : numpy uint16 array, shape ``[K, N]``
        BF16 values stored as raw uint16.
    K, N : int

    Returns
    -------
    Buffer
    """
    src = np.asarray(src_bf16_u16, dtype=np.uint16)
    buf_size = weight_buffer_size_bf16(K, N)
    buf = dev.alloc(buf_size)
    pack_weights_bf16(buf, src, K, N)
    dev.sync_to_device(buf)
    return buf


def prepare_weights_int16(dev, src_int16, K, N):
    """Pack INT16 weights into a DMA buffer.

    Parameters
    ----------
    dev : Device
    src_int16 : numpy int16 array, shape ``[K, N]``
    K, N : int

    Returns
    -------
    Buffer
    """
    src = np.asarray(src_int16, dtype=np.int16)
    buf_size = weight_buffer_size_int16(K, N)
    buf = dev.alloc(buf_size)
    pack_weights_int16(buf, src, K, N)
    dev.sync_to_device(buf)
    return buf


# ---------------------------------------------------------------------------
# Scatter / gather helpers (numpy-vectorised layout conversion)
# ---------------------------------------------------------------------------

def _scatter_to_feature(dst_fp16, src, M, K, K_aligned, Mp, C2):
    """Scatter row-major ``[M, K]`` into NPU feature layout ``[K/C2, Mp, 1, C2]``."""
    dst_fp16[:] = 0
    m_vals = np.arange(M).reshape(M, 1)   # [M, 1]
    k_vals = np.arange(K).reshape(1, K)   # [1, K]
    dst_idx = feature_index(K_aligned, Mp, 1, C2, k_vals + 1, m_vals + 1, 1)
    dst_fp16[dst_idx.ravel()] = src.ravel()


def _gather_from_feature(src, M, N_size, N_aligned, Mp, C2):
    """Gather NPU feature layout ``[N/C2, Mp, 1, C2]`` to row-major ``[M, N_size]``."""
    m_vals = np.arange(M).reshape(M, 1)
    n_vals = np.arange(N_size).reshape(1, N_size)
    src_idx = feature_index(N_aligned, Mp, 1, C2, n_vals + 1, m_vals + 1, 1)
    return src[src_idx.ravel()].reshape(M, N_size)


# ---------------------------------------------------------------------------
# matmul_fp16
# ---------------------------------------------------------------------------

def matmul_fp16(dev, A_fp16, M, K, weights_buf, N, core_mask=0x7, relu=False):
    """FP16 x FP16 -> FP32 matrix multiplication on the NPU.

    Parameters
    ----------
    A_fp16 : numpy float16 array, shape ``[M, K]``
    weights_buf : Buffer
        Pre-packed FP16 weights.
    relu : bool
        Fuse ReLU activation.

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    debug.log_section(f"matmul_fp16 M={M}, K={K}, N={N}, relu={relu}, core_mask=0x{core_mask:x}")
    if M < 1 or K < 1 or N < 1:
        raise ValueError(f"Dimensions must be >= 1, got M={M}, K={K}, N={N}")
    K_aligned = align_up(K, 32)
    Mp = pad_m(M)
    C2_in = 8    # FP16 input
    C2_out = 4   # FP32 output

    segments = compute_segments(N, core_mask, 16)
    if not segments:
        raise ValueError("No active cores in core_mask")

    max_tile_n = max(align_up(s.n_size, 16) for s in segments)

    # Allocate DMA buffers
    input_size = Mp * K_aligned * 2
    output_size = Mp * max_tile_n * 4
    regcmd_size = REGCMD_COUNT * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # Scatter input to NPU layout
        inp = input_buf.as_np(np.float16, count=Mp * K_aligned)
        src = np.asarray(A_fp16, dtype=np.float16).reshape(M, K)
        _scatter_to_feature(inp, src, M, K, K_aligned, Mp, C2_in)
        debug.log_numpy_array(src, f"Input after FP16 cast (M={M}, K={K})")
        dev.sync_to_device(input_buf, label="input_buf")

        C = np.zeros((M, N), dtype=np.float32)

        for seg in segments:
            n_aligned = align_up(seg.n_size, 16)

            # Generate register commands
            ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
            weight_offset = int(weight_index_fp16(K_aligned, seg.n_offset + 1, 1)) * 2
            gen_matmul_fp16(
                ops, M, K_aligned, n_aligned,
                input_buf.dma_addr,
                weights_buf.dma_addr + weight_offset,
                output_buf.dma_addr,
                relu=relu,
            )

            debug.log_regcmd(regcmd_buf,
                f"matmul_fp16 segment {seg.core} (M={M}, K_aligned={K_aligned}, "
                f"N={seg.n_size}, n_aligned={n_aligned}, offset={seg.n_offset})",
                count=REGCMD_COUNT)
            debug.log_task_struct(bytes(task_buf._mmap[:ctypes.sizeof(RknpuTask)]), f"CNA+DPU Task core {seg.core}")

            fill_task(task_buf, regcmd_buf.dma_addr)
            dev.sync_to_device(regcmd_buf, label=f"regcmd_buf segment {seg.core}")
            dev.sync_to_device(task_buf, label=f"task_buf segment {seg.core}")

            output_buf.zero(Mp * n_aligned * 4)
            dev.sync_to_device(output_buf, label=f"output_buf segment {seg.core}")

            dev.submit(task_buf, 1 << seg.core)

            dev.sync_from_device(output_buf, label=f"output_buf after segment {seg.core}")
            out = output_buf.as_np(np.float32, count=Mp * n_aligned)
            tile_out = _gather_from_feature(out, M, seg.n_size, n_aligned, Mp, C2_out)
            C[:, seg.n_offset:seg.n_offset + seg.n_size] = tile_out

        return C
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# matmul_int8
# ---------------------------------------------------------------------------

def matmul_int8(dev, A_int8, M, K, weights_buf, N, core_mask=0x7,
                zero_point=0):
    """INT8 x INT8 -> INT32 matrix multiplication on the NPU.

    Parameters
    ----------
    A_int8 : numpy int8 array, shape ``[M, K]``
    zero_point : int
        Input zero-point for asymmetric quantization.  Computes
        ``(A - zero_point) @ W``.  Applied in software: the input is
        adjusted at int16 precision and clamped back to int8 before the
        NPU matmul.  For typical quantized models the clamping is lossless
        because inputs cluster around the zero-point.

    Returns
    -------
    numpy int32 array, shape ``[M, N]``
    """
    if M < 1 or K < 1 or N < 1:
        raise ValueError(f"Dimensions must be >= 1, got M={M}, K={K}, N={N}")

    src = np.asarray(A_int8, dtype=np.int8).reshape(M, K)
    if zero_point != 0:
        src = np.clip(src.astype(np.int16) - zero_point, -128, 127).astype(np.int8)

    K_aligned = align_up(K, 64)
    Mp = pad_m(M)
    C2_in = 16
    C2_out = 4

    segments = compute_segments(N, core_mask, 32)
    if not segments:
        raise ValueError("No active cores in core_mask")

    max_tile_n = max(align_up(s.n_size, 32) for s in segments)

    input_size = Mp * K_aligned
    output_size = Mp * max_tile_n * 4
    regcmd_size = REGCMD_COUNT * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp = input_buf.as_np(np.int8, count=Mp * K_aligned)
        # Scatter: feature_index works with int8 layout (C2=16)
        inp[:] = 0
        m_vals = np.arange(M).reshape(M, 1)
        k_vals = np.arange(K).reshape(1, K)
        dst_idx = feature_index(K_aligned, Mp, 1, C2_in, k_vals + 1, m_vals + 1, 1)
        inp[dst_idx.ravel()] = src.ravel()
        dev.sync_to_device(input_buf)

        C = np.zeros((M, N), dtype=np.int32)

        for seg in segments:
            n_aligned = align_up(seg.n_size, 32)

            ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
            weight_offset = int(weight_index_int8(K_aligned, seg.n_offset + 1, 1))
            gen_matmul_int8(
                ops, M, K_aligned, n_aligned,
                input_buf.dma_addr,
                weights_buf.dma_addr + weight_offset,
                output_buf.dma_addr,
            )

            fill_task(task_buf, regcmd_buf.dma_addr)
            dev.sync_to_device(regcmd_buf)
            dev.sync_to_device(task_buf)
            output_buf.zero(Mp * n_aligned * 4)
            dev.sync_to_device(output_buf)

            dev.submit(task_buf, 1 << seg.core)

            dev.sync_from_device(output_buf)
            out = output_buf.as_np(np.int32, count=Mp * n_aligned)
            tile_out = _gather_from_feature(out, M, seg.n_size, n_aligned, Mp, C2_out)
            C[:, seg.n_offset:seg.n_offset + seg.n_size] = tile_out

        return C
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# matmul_bf16
# ---------------------------------------------------------------------------

def matmul_bf16(dev, A_bf16_u16, M, K, weights_buf, N, core_mask=0x7, relu=False):
    """BF16 x BF16 -> FP32 matrix multiplication on the NPU.

    Parameters
    ----------
    A_bf16_u16 : numpy uint16 array, shape ``[M, K]``
        BF16 input stored as raw uint16.
    weights_buf : Buffer
        Pre-packed BF16 weights from :func:`prepare_weights_bf16`.
    relu : bool
        Fuse ReLU activation.

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    if M < 1 or K < 1 or N < 1:
        raise ValueError(f"Dimensions must be >= 1, got M={M}, K={K}, N={N}")
    K_aligned = align_up(K, 32)
    Mp = pad_m(M)
    C2_in = 8    # BF16: same as FP16 (2 bytes, group of 8)
    C2_out = 4   # FP32 output

    segments = compute_segments(N, core_mask, 16)
    if not segments:
        raise ValueError("No active cores in core_mask")

    max_tile_n = max(align_up(s.n_size, 16) for s in segments)

    input_size = Mp * K_aligned * 2
    output_size = Mp * max_tile_n * 4
    regcmd_size = REGCMD_COUNT * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp = input_buf.as_np(np.uint16, count=Mp * K_aligned)
        src = np.asarray(A_bf16_u16, dtype=np.uint16).reshape(M, K)
        # Scatter to NPU feature layout (same as FP16)
        inp[:] = 0
        m_vals = np.arange(M).reshape(M, 1)
        k_vals = np.arange(K).reshape(1, K)
        dst_idx = feature_index(K_aligned, Mp, 1, C2_in, k_vals + 1, m_vals + 1, 1)
        inp[dst_idx.ravel()] = src.ravel()
        dev.sync_to_device(input_buf)

        C = np.zeros((M, N), dtype=np.float32)

        for seg in segments:
            n_aligned = align_up(seg.n_size, 16)

            ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
            weight_offset = int(weight_index_bf16(K_aligned, seg.n_offset + 1, 1)) * 2
            gen_matmul_bf16(
                ops, M, K_aligned, n_aligned,
                input_buf.dma_addr,
                weights_buf.dma_addr + weight_offset,
                output_buf.dma_addr,
                relu=relu,
            )

            fill_task(task_buf, regcmd_buf.dma_addr)
            dev.sync_to_device(regcmd_buf)
            dev.sync_to_device(task_buf)
            output_buf.zero(Mp * n_aligned * 4)
            dev.sync_to_device(output_buf)

            dev.submit(task_buf, 1 << seg.core)

            dev.sync_from_device(output_buf)
            out = output_buf.as_np(np.float32, count=Mp * n_aligned)
            tile_out = _gather_from_feature(out, M, seg.n_size, n_aligned, Mp, C2_out)
            C[:, seg.n_offset:seg.n_offset + seg.n_size] = tile_out

        return C
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# matmul_int16
# ---------------------------------------------------------------------------

def matmul_int16(dev, A_int16, M, K, weights_buf, N, core_mask=0x7, relu=False):
    """INT16 x INT16 -> INT32 matrix multiplication on the NPU.

    The NPU routes all 2-byte input types (FP16, BF16, INT16) through the
    same DPU output pipeline, producing FP32 output.  The FP32 values are
    exact integer representations of the INT16×INT16 accumulator, so we
    round and cast to INT32 on readback.

    Parameters
    ----------
    A_int16 : numpy int16 array, shape ``[M, K]``
    weights_buf : Buffer
        Pre-packed INT16 weights from :func:`prepare_weights_int16`.
    relu : bool
        Fuse ReLU activation.

    Returns
    -------
    numpy int32 array, shape ``[M, N]``
    """
    if M < 1 or K < 1 or N < 1:
        raise ValueError(f"Dimensions must be >= 1, got M={M}, K={K}, N={N}")
    K_aligned = align_up(K, 32)
    Mp = pad_m(M)
    C2_in = 8    # INT16: same group size as FP16 (2 bytes)
    C2_out = 4   # FP32 output (same surface layout as FP16)

    segments = compute_segments(N, core_mask, 16)
    if not segments:
        raise ValueError("No active cores in core_mask")

    max_tile_n = max(align_up(s.n_size, 16) for s in segments)

    input_size = Mp * K_aligned * 2
    output_size = Mp * max_tile_n * 4
    regcmd_size = REGCMD_COUNT * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp = input_buf.as_np(np.int16, count=Mp * K_aligned)
        src = np.asarray(A_int16, dtype=np.int16).reshape(M, K)
        inp[:] = 0
        m_vals = np.arange(M).reshape(M, 1)
        k_vals = np.arange(K).reshape(1, K)
        dst_idx = feature_index(K_aligned, Mp, 1, C2_in, k_vals + 1, m_vals + 1, 1)
        inp[dst_idx.ravel()] = src.ravel()
        dev.sync_to_device(input_buf)

        C = np.zeros((M, N), dtype=np.float32)

        for seg in segments:
            n_aligned = align_up(seg.n_size, 16)

            ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
            weight_offset = int(weight_index_int16(K_aligned, seg.n_offset + 1, 1)) * 2
            gen_matmul_int16(
                ops, M, K_aligned, n_aligned,
                input_buf.dma_addr,
                weights_buf.dma_addr + weight_offset,
                output_buf.dma_addr,
                relu=relu,
            )

            fill_task(task_buf, regcmd_buf.dma_addr)
            dev.sync_to_device(regcmd_buf)
            dev.sync_to_device(task_buf)
            output_buf.zero(Mp * n_aligned * 4)
            dev.sync_to_device(output_buf)

            dev.submit(task_buf, 1 << seg.core)

            dev.sync_from_device(output_buf)
            out = output_buf.as_np(np.float32, count=Mp * n_aligned)
            tile_out = _gather_from_feature(out, M, seg.n_size, n_aligned, Mp, C2_out)
            C[:, seg.n_offset:seg.n_offset + seg.n_size] = tile_out

        return np.round(C).astype(np.int32)
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# matmul_int8_requant
# ---------------------------------------------------------------------------

def matmul_int8_requant(dev, A_int8, M, K, weights_buf, N,
                        truncate=0, round_type=0,
                        out_offset=0, out_scale=1, out_shift=0,
                        relu=False, zero_point=0, core_mask=0x7):
    """INT8 x INT8 -> INT8 matrix multiplication with output requantization.

    The full pipeline is:
    INT8 input x INT8 weight -> INT32 accumulator (on NPU)
    -> right-shift by *truncate* bits (on CPU)
    -> (result * out_scale + out_offset) >> out_shift (on CPU)
    -> clip to INT8 range (on CPU)

    The heavy matmul is performed on the NPU via :func:`matmul_int8`.
    Requantization is applied on the CPU — this is negligible compared to
    the matmul itself and avoids needing INT8 output surface configuration
    which requires codebook traces we don't have yet.

    Parameters
    ----------
    A_int8 : numpy int8 array, shape ``[M, K]``
    truncate : int
        Right-shift applied to the INT32 accumulator (0-31).
    round_type : int
        Rounding mode for truncation (0=floor, 1=round-half-up).
    out_offset : int
        Output converter offset (signed 32-bit).
    out_scale : int
        Output converter scale (16-bit unsigned).
    out_shift : int
        Output converter right-shift (6-bit).
    relu : bool
        Clip output to [0, 127] instead of [-128, 127].
    zero_point : int
        Input zero-point for asymmetric quantization.

    Returns
    -------
    numpy int8 array, shape ``[M, N]``
    """
    # Step 1: INT8 matmul on NPU -> INT32 accumulator
    C_i32 = matmul_int8(dev, A_int8, M, K, weights_buf, N,
                        core_mask=core_mask, zero_point=zero_point)

    # Step 2: Truncate (right-shift) with optional rounding
    if truncate > 0:
        if round_type == 1:
            # Round-half-up: add 1<<(truncate-1) before shifting
            C_i32 = (C_i32 + (1 << (truncate - 1))) >> truncate
        else:
            C_i32 = C_i32 >> truncate

    # Step 3: Output converter — (result * scale + offset) >> shift
    if out_scale != 1 or out_offset != 0 or out_shift != 0:
        C_i32 = C_i32 * out_scale + out_offset
        if out_shift > 0:
            C_i32 = C_i32 >> out_shift

    # Step 4: Clip to INT8 range
    lo = 0 if relu else -128
    return np.clip(C_i32, lo, 127).astype(np.int8)


# ---------------------------------------------------------------------------
# matmul_f32 (convenience: FP32 in/out)
# ---------------------------------------------------------------------------

def matmul_f32(dev, A, weights_buf, N, core_mask=0x7, relu=False):
    """FP32-in / FP32-out matrix multiplication.

    Parameters
    ----------
    A : numpy float32 array, shape ``[M, K]``
    relu : bool
        Fuse ReLU activation.

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    debug.log_section("matmul_f32 START")
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got ndim={A.ndim}")
    M, K = A.shape
    debug.log_numpy_array(A, f"Input A (M={M}, K={K})")
    A_fp16 = A.astype(np.float16)
    result = matmul_fp16(dev, A_fp16, M, K, weights_buf, N, core_mask, relu=relu)
    debug.log_numpy_array(result, f"Output C (M={M}, N={N})")
    debug.log_input_output(A, result, "matmul_f32 COMPLETE")
    return result


# ---------------------------------------------------------------------------
# linear_f32 (matmul + bias)
# ---------------------------------------------------------------------------

def linear_f32(dev, A, weights_buf, bias, N, core_mask=0x7, relu=False):
    """FP32-in / FP32-out linear layer: C = A @ W + bias.

    Parameters
    ----------
    A : numpy float32 array, shape ``[M, K]``
    weights_buf : Buffer
        Pre-packed FP16 weights from :func:`prepare_weights_fp16`.
    bias : numpy float32 array, shape ``[N]``
    relu : bool
        Fuse ReLU activation (applied after bias add on CPU).

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    bias_arr = np.asarray(bias, dtype=np.float32).ravel()
    if bias_arr.shape[0] != N:
        raise ValueError(f"Bias length {bias_arr.shape[0]} does not match N={N}")
    C = matmul_f32(dev, A, weights_buf, N, core_mask)
    C += bias_arr
    if relu:
        np.maximum(C, 0, out=C)
    return C


# ---------------------------------------------------------------------------
# Stateful matmul context (pre-allocated buffers, M/N-tiling)
# ---------------------------------------------------------------------------

class MatmulContext:
    """Pre-allocated matmul context for repeated C[M,N] = A[M,K] @ W[K,N].

    Eliminates per-call DMA buffer allocation.  Use :meth:`run` to execute.

    Parameters
    ----------
    dev : Device
    K, N : int
        Weight dimensions (K = input features, N = output features).
    max_M : int, optional
        If > 0, caps internal buffer sizes.  Use ``max_M=1`` for single-token
        inference to avoid over-allocating DMA buffers.
    """

    def __init__(self, dev, K, N, max_M=0):
        self.dev = dev
        self.K = K
        self.N = N
        self.K_aligned = align_up(K, 32)
        self.N_aligned = align_up(N, 16)

        # Compute M_tile from CBUF capacity (matches C implementation).
        min_wb = ((32 * self.K_aligned + NPU_CBUF_BANK_SIZE // 2)
                  + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
        if min_wb < 1:
            min_wb = 1
        max_fd_banks = NPU_CBUF_BANKS - min_wb
        if max_fd_banks > NPU_CBUF_BANKS - 1:
            max_fd_banks = NPU_CBUF_BANKS - 1
        if max_fd_banks < 1:
            max_fd_banks = 1
        max_pad_m = (max_fd_banks * NPU_CBUF_BANK_SIZE) // (self.K_aligned * 2)
        self.M_tile = (max_pad_m // 4) * 4
        if self.M_tile < 4:
            self.M_tile = 4

        if max_M > 0:
            capped = ((max_M + 3) // 4) * 4
            if capped < self.M_tile:
                self.M_tile = capped

        # Number of N-tiles (for chained submission).
        self.n_tiles = (N + NPU_MAX_N_PER_SUBMIT - 1) // NPU_MAX_N_PER_SUBMIT

        # Allocate DMA buffers sized for one M-tile, all N-tiles chained.
        Mp_tile = pad_m(self.M_tile)
        input_size = Mp_tile * self.K_aligned * 2               # FP16
        output_size = Mp_tile * self.N_aligned * 4               # FP32 (covers all N-tiles)
        regcmd_size = REGCMD_COUNT * 8 * self.n_tiles            # one blob per N-tile
        task_size = ctypes.sizeof(RknpuTask) * self.n_tiles      # one task per N-tile

        self.input_buf = dev.alloc(input_size)
        self.output_buf = dev.alloc(output_size)
        self.regcmd_buf = dev.alloc(regcmd_size)
        self.task_buf = dev.alloc(task_size, MEM_TASK)

        # Pre-computed scatter/gather index caches (keyed by M or (M, N_tile)).
        self._scatter_cache = {}
        self._gather_cache = {}

    def _scatter_idx(self, M):
        """Get (or compute) scatter indices for M rows, K columns."""
        idx = self._scatter_cache.get(M)
        if idx is None:
            Mp = pad_m(M)
            m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
            k_vals = np.arange(self.K, dtype=np.intp).reshape(1, self.K)
            idx = feature_index(self.K_aligned, Mp, 1, 8,
                                k_vals + 1, m_vals + 1, 1).ravel()
            self._scatter_cache[M] = idx
        return idx

    def _gather_idx(self, M, N_tile, N_aligned):
        """Get (or compute) gather indices for M rows from N_tile output columns."""
        key = (M, N_tile, N_aligned)
        idx = self._gather_cache.get(key)
        if idx is None:
            Mp = pad_m(M)
            m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
            n_vals = np.arange(N_tile, dtype=np.intp).reshape(1, N_tile)
            idx = feature_index(N_aligned, Mp, 1, 4,
                                n_vals + 1, m_vals + 1, 1).ravel()
            self._gather_cache[key] = idx
        return idx

    def run(self, A_f32, M, weights_buf, out=None):
        """Execute C[M,N] = A[M,K] @ W[K,N].

        Parameters
        ----------
        A_f32 : numpy float32 array, shape ``[M, K]`` (or flat ``[M*K]``).
        M : int
            Number of rows.
        weights_buf : Buffer
            Pre-packed FP16 weights from :func:`prepare_weights_fp16`.
        out : numpy float32 array, optional
            Pre-allocated output of shape ``[M, N]``.

        Returns
        -------
        numpy float32 array, shape ``[M, N]``
        """
        dev = self.dev
        K, N = self.K, self.N
        K_aligned = self.K_aligned
        M_tile = self.M_tile

        A_f32 = np.asarray(A_f32, dtype=np.float32)
        if A_f32.ndim == 1:
            A_f32 = A_f32.reshape(M, K)

        if out is None:
            out = np.empty((M, N), dtype=np.float32)

        for m_off in range(0, M, M_tile):
            M_this = min(M - m_off, M_tile)
            Mp = pad_m(M_this)

            # Scatter FP32 -> FP16 in NPU feature layout.
            inp = self.input_buf.as_np(np.float16, count=Mp * K_aligned)
            inp[:] = 0
            a_fp16 = A_f32[m_off:m_off + M_this].astype(np.float16)
            scatter_idx = self._scatter_idx(M_this)
            inp[scatter_idx] = a_fp16.ravel()
            dev.sync_to_device(self.input_buf)

            # N-tiling: generate all regcmds + task structs, single submit.
            REGCMD_BYTES = REGCMD_COUNT * 8
            n_tiles = self.n_tiles
            output_byte_offset = 0
            regcmd_dma_addrs = []
            tile_info = []  # (n_off, N_this, N_this_aligned, output_elem_offset)

            all_ops = self.regcmd_buf.as_np(np.uint64,
                                            count=REGCMD_COUNT * n_tiles)
            for i, n_off in enumerate(range(0, N, NPU_MAX_N_PER_SUBMIT)):
                N_this = min(N - n_off, NPU_MAX_N_PER_SUBMIT)
                N_this_aligned = align_up(N_this, 16)

                ops = all_ops[i * REGCMD_COUNT : (i + 1) * REGCMD_COUNT]
                w_off = int(weight_index_fp16(K_aligned, n_off + 1, 1)) * 2
                gen_matmul_fp16(
                    ops, M_this, K_aligned, N_this_aligned,
                    self.input_buf.dma_addr,
                    weights_buf.dma_addr + w_off,
                    self.output_buf.dma_addr + output_byte_offset,
                )
                regcmd_dma_addrs.append(
                    self.regcmd_buf.dma_addr + i * REGCMD_BYTES)
                tile_info.append((n_off, N_this, N_this_aligned,
                                  output_byte_offset // 4))
                output_byte_offset += Mp * N_this_aligned * 4

            # Patch PC chain links between consecutive N-tile regcmd blobs.
            apply_pc_chaining(self.regcmd_buf, all_ops, n_tiles)

            N_aligned_total = output_byte_offset // (Mp * 4)

            fill_tasks(self.task_buf, regcmd_dma_addrs)
            dev.sync_to_device(self.regcmd_buf)
            dev.sync_to_device(self.task_buf)

            self.output_buf.zero(Mp * N_aligned_total * 4)
            dev.sync_to_device(self.output_buf)

            dev.submit(self.task_buf, 0x1, num_tasks=n_tiles)

            dev.sync_from_device(self.output_buf)

            all_out = self.output_buf.as_np(np.float32,
                                            count=Mp * N_aligned_total)
            for n_off, N_this, N_this_aligned, elem_offset in tile_info:
                gather_idx = self._gather_idx(M_this, N_this, N_this_aligned)
                out[m_off:m_off + M_this, n_off:n_off + N_this] = \
                    all_out[elem_offset + gather_idx].reshape(M_this, N_this)

        return out

    def free(self):
        """Free all DMA buffers."""
        self.dev.free(self.input_buf)
        self.dev.free(self.output_buf)
        self.dev.free(self.regcmd_buf)
        self.dev.free(self.task_buf)


# ---------------------------------------------------------------------------
# Conv2d weight packing
# ---------------------------------------------------------------------------

def conv2d_weight_buffer_size_fp16(C_in, kH, kW, N):
    C_aligned = align_up(C_in, 32)
    K_eff = C_aligned * kH * kW
    return weight_buffer_size_fp16(K_eff, N)


def pack_conv2d_weights_fp16(dst_buf, src_fp16, C_in, kH, kW, N):
    """Pack FP16 conv2d weights ``[N, C_in, kH, kW]`` into NPU tiled layout."""
    C_aligned = align_up(C_in, 32)
    K_eff = C_aligned * kH * kW
    K_aligned = align_up(K_eff, 32)
    N_aligned = align_up(N, 16)

    dst = dst_buf.as_np(np.float16, count=K_aligned * N_aligned)
    dst[:] = 0

    src = np.asarray(src_fp16, dtype=np.float16).reshape(N, C_in, kH, kW)

    # Build the full scatter index arrays.
    # CNA reads weights in [kH][kW][C] order: chan = (kh*kW + kw)*C_aligned + c
    for n in range(N):
        for kh in range(kH):
            for kw_idx in range(kW):
                for c in range(C_in):
                    chan = (kh * kW + kw_idx) * C_aligned + c
                    dst_idx = weight_index_fp16(K_aligned, n + 1, chan + 1)
                    dst[dst_idx] = src[n, c, kh, kw_idx]


def prepare_conv2d_weights_fp16(dev, src_fp32, C_in, kH, kW, N):
    """Convert FP32 conv2d weights to FP16 and pack into a DMA buffer.

    Parameters
    ----------
    src_fp32 : numpy float32 array, shape ``[N, C_in, kH, kW]``

    Returns
    -------
    Buffer
    """
    src_fp16 = np.asarray(src_fp32, dtype=np.float32).astype(np.float16)
    buf_size = conv2d_weight_buffer_size_fp16(C_in, kH, kW, N)
    buf = dev.alloc(buf_size)
    pack_conv2d_weights_fp16(buf, src_fp16, C_in, kH, kW, N)
    dev.sync_to_device(buf)
    return buf


# ---------------------------------------------------------------------------
# Mode 6 weight packing — compact [kpos, N, C_aligned8] layout
# ---------------------------------------------------------------------------

def conv2d_weight_buffer_size_mode6_fp16(C_in, kH, kW, N):
    """Buffer size for mode 6 conv2d weights in bytes."""
    C_aligned = align_up(C_in, 8)   # mode 6 aligns C to C2=8
    N_aligned = align_up(N, 16)
    return kH * kW * N_aligned * C_aligned * 2


def pack_conv2d_weights_mode6_fp16(dst_buf, src_fp16, C_in, kH, kW, N):
    """Pack FP16 conv2d weights ``[N, C_in, kH, kW]`` into mode 6 layout.

    Mode 6 layout: ``[kpos, N_aligned, C_aligned8]`` where
    ``kpos = kh * kW + kw`` and ``C_aligned8 = align_up(C_in, 8)``.
    """
    C_aligned = align_up(C_in, 8)
    N_aligned = align_up(N, 16)
    total = kH * kW * N_aligned * C_aligned

    dst = dst_buf.as_np(np.float16, count=total)
    dst[:] = 0

    src = np.asarray(src_fp16, dtype=np.float16).reshape(N, C_in, kH, kW)

    for kh in range(kH):
        for kw_idx in range(kW):
            kpos = kh * kW + kw_idx
            for n in range(N):
                for c in range(C_in):
                    idx = kpos * N_aligned * C_aligned + n * C_aligned + c
                    dst[idx] = src[n, c, kh, kw_idx]


def prepare_conv2d_weights_mode6_fp16(dev, src_fp32, C_in, kH, kW, N):
    """Convert FP32 conv2d weights to FP16 mode 6 layout and DMA-alloc.

    Parameters
    ----------
    src_fp32 : numpy float32 array, shape ``[N, C_in, kH, kW]``

    Returns
    -------
    Buffer
    """
    src_fp16 = np.asarray(src_fp32, dtype=np.float32).astype(np.float16)
    buf_size = conv2d_weight_buffer_size_mode6_fp16(C_in, kH, kW, N)
    buf = dev.alloc(buf_size)
    pack_conv2d_weights_mode6_fp16(buf, src_fp16, C_in, kH, kW, N)
    dev.sync_to_device(buf)
    return buf


# ---------------------------------------------------------------------------
# conv2d_f32
# ---------------------------------------------------------------------------

def conv2d_f32(dev, input_f32, H, W, C, weights_buf, N,
               kH, kW, stride_h, stride_w, pad_h, pad_w,
               relu=False, core_mask=0x7):
    """FP32-in / FP32-out conv2d on the NPU.

    Parameters
    ----------
    input_f32 : numpy float32 array, shape ``[H, W, C]``

    Returns
    -------
    numpy float32 array, shape ``[H_out, W_out, N]``
    """
    inp = np.asarray(input_f32, dtype=np.float32).reshape(H, W, C)

    H_out = (H + 2 * pad_h - kH) // stride_h + 1
    W_out = (W + 2 * pad_w - kW) // stride_w + 1
    if H_out < 1 or W_out < 1:
        raise ValueError(f"Conv output dims must be >= 1, got H_out={H_out}, W_out={W_out}")

    C_aligned = align_up(C, 32)
    C2_in = 8
    C2_out = 4
    K_eff = C_aligned * kH * kW
    K_eff_aligned = align_up(K_eff, 32)

    is_1x1 = (kH == 1 and kW == 1 and stride_h == 1 and stride_w == 1
              and pad_h == 0 and pad_w == 0)
    M = H_out * W_out
    M_padded = pad_m(M)

    segments = compute_segments(N, core_mask, 16)
    if not segments:
        raise ValueError("No active cores in core_mask")

    max_tile_n = max(align_up(s.n_size, 16) for s in segments)

    input_size = K_eff_aligned * M_padded * 2
    output_size = align_up(max_tile_n, 16) * M_padded * 4
    regcmd_size = REGCMD_COUNT * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # Scatter input into NPU feature layout
        inp_fp16 = input_buf.as_np(np.float16, count=K_eff_aligned * M_padded)
        inp_fp16[:] = 0

        if is_1x1:
            for h in range(H):
                for w in range(W):
                    m = h * W + w
                    for c in range(C):
                        idx = feature_index(K_eff_aligned, M_padded, 1, C2_in,
                                            c + 1, m + 1, 1)
                        inp_fp16[idx] = np.float16(inp[h, w, c])
        else:
            # Spatial conv: im2col
            for ho in range(H_out):
                for wo in range(W_out):
                    m = ho * W_out + wo
                    for kh in range(kH):
                        for kw_idx in range(kW):
                            hi = ho * stride_h + kh - pad_h
                            wi = wo * stride_w + kw_idx - pad_w
                            for c in range(C):
                                val = np.float16(0)
                                if 0 <= hi < H and 0 <= wi < W:
                                    val = np.float16(inp[hi, wi, c])
                                k = (kh * kW + kw_idx) * C_aligned + c
                                idx = feature_index(K_eff_aligned, M_padded, 1,
                                                    C2_in, k + 1, m + 1, 1)
                                inp_fp16[idx] = val

        dev.sync_to_device(input_buf)

        output = np.zeros((H_out, W_out, N), dtype=np.float32)

        for seg in segments:
            n_aligned = align_up(seg.n_size, 16)

            ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT)
            weight_offset = int(weight_index_fp16(K_eff_aligned, seg.n_offset + 1, 1)) * 2
            gen_conv_fp16(
                ops, M, K_eff_aligned, n_aligned,
                input_buf.dma_addr,
                weights_buf.dma_addr + weight_offset,
                output_buf.dma_addr,
                relu=relu,
            )

            fill_task(task_buf, regcmd_buf.dma_addr)
            dev.sync_to_device(regcmd_buf)
            dev.sync_to_device(task_buf)
            output_buf.zero(n_aligned * M_padded * 4)
            dev.sync_to_device(output_buf)

            dev.submit(task_buf, 1 << seg.core)

            dev.sync_from_device(output_buf)
            out = output_buf.as_np(np.float32, count=n_aligned * M_padded)

            for h in range(H_out):
                for w in range(W_out):
                    m = h * W_out + w
                    for n in range(seg.n_size):
                        idx = feature_index(n_aligned, M_padded, 1, C2_out,
                                            n + 1, m + 1, 1)
                        output[h, w, seg.n_offset + n] = out[idx]

        return output
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# conv2d_f32_mode6: RKNN-compatible mode 6 Conv
# ---------------------------------------------------------------------------

def conv2d_f32_mode6(dev, input_f32, H, W, C, weights_buf, N,
                   kH, kW, stride_h, stride_w, pad_h, pad_w, bias=None):
    """FP32-in / FP32-out conv2d using RKNN's mode 6 (direct spatial convolution).

    Mode 6 tells the CNA to read spatial input in ``[C/8, H, W, 8]`` layout
    and perform convolution internally (no software im2col needed).

    Weight buffer must be prepared with :func:`prepare_conv2d_weights_mode6_fp16`
    (compact ``[kpos, N, C_aligned8]`` layout), NOT the mode 0 tiled layout.

    Parameters
    ----------
    input_f32 : numpy float32 array, shape ``[H, W, C]``
    weights_buf : Buffer
        Prepared weight buffer from :func:`prepare_conv2d_weights_mode6_fp16`.
    N : int
        Number of output channels.
    kH, kW : int
        Kernel size.
    stride_h, stride_w : int
        Stride (stride_h == stride_w required).
    pad_h, pad_w : int
        Padding (not yet supported — must be 0).
    bias : numpy array or None
        Bias to add, shape ``[N]``.

    Returns
    -------
    numpy float32 array, shape ``[H_out, W_out, N]``
    """
    inp = np.asarray(input_f32, dtype=np.float32).reshape(H, W, C)

    if pad_h != 0 or pad_w != 0:
        raise ValueError("Mode 6 padding not yet supported (pad must be 0)")

    H_out = (H + 2 * pad_h - kH) // stride_h + 1
    W_out = (W + 2 * pad_w - kW) // stride_w + 1
    if H_out < 1 or W_out < 1:
        raise ValueError(f"Conv output dims must be >= 1, got H_out={H_out}, W_out={W_out}")

    # Mode 6 uses C_aligned=32 in register formulas but C_aligned=8 for data
    C_aligned = align_up(C, 32)
    K_eff = C_aligned * kH * kW
    K_eff_aligned = align_up(K_eff, 32)
    N_aligned = align_up(N, 16)
    M = H_out * W_out
    M_padded = pad_m(M)
    C2_in = 8   # FP16 input grouping
    C2_out = 8  # FP16 output grouping (DPU outputs FP16 in mode 6)

    # Allocate buffers — spatial input, FP16 output
    input_size = C_aligned * H * W * 2       # spatial [C/8, H, W, 8] in FP16
    output_size = N_aligned * M_padded * 2   # [N/8, M_padded, 1, 8] in FP16
    regcmd_size = REGCMD_COUNT_MODE6 * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # Scatter input into spatial NPU layout [C/8, H, W, 8]
        inp_fp16 = input_buf.as_np(np.float16, count=C_aligned * H * W)
        inp_fp16[:] = 0
        for h in range(H):
            for w in range(W):
                for c in range(C):
                    idx = feature_index(C_aligned, H, W, C2_in,
                                        c + 1, h + 1, w + 1)
                    inp_fp16[idx] = np.float16(inp[h, w, c])

        dev.sync_to_device(input_buf)

        # Generate mode 6 register commands — write directly into DMA buffer
        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_MODE6)
        from .regcmd import gen_conv_fp16_mode6

        gen_conv_fp16_mode6(
            ops, M, K_eff_aligned, N,
            input_buf.dma_addr,
            weights_buf.dma_addr,
            output_buf.dma_addr,
            kH, kW, stride_h, H_out, W_out,
            H_in=H, W_in=W,
        )

        fill_task_mode6(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(output_size)
        dev.sync_to_device(output_buf)

        # Submit to single core (mode 6 doesn't do N-tiling)
        dev.submit(task_buf, 0x1)

        # Gather FP16 output → FP32
        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=N_aligned * M_padded)

        output = np.zeros((H_out, W_out, N), dtype=np.float32)
        for h in range(H_out):
            for w in range(W_out):
                m = h * W_out + w
                for n in range(N):
                    idx = feature_index(N_aligned, M_padded, 1, C2_out,
                                        n + 1, m + 1, 1)
                    output[h, w, n] = float(out_fp16[idx])

        if bias is not None:
            output = output + bias.reshape(1, 1, -1)

        return output

    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# Elementwise task filling
# ---------------------------------------------------------------------------

def fill_ew_task(task_buf, regcmd_dma):
    """Write a DPU+DPU_RDMA elementwise task struct into *task_buf*."""
    t = RknpuTask()
    t.enable_mask = TASK_EW_ENABLE_MASK
    t.int_mask = TASK_EW_INT_MASK
    t.int_clear = TASK_EW_INT_CLEAR
    t.regcfg_amount = REGCFG_AMOUNT_EW
    t.regcmd_addr = regcmd_dma
    task_buf.write_bytes(bytes(t))


def fill_lut_upload_task(task_buf, regcmd_dma):
    """Write a DPU+DPU_RDMA LUT upload task struct into *task_buf*."""
    t = RknpuTask()
    t.enable_mask = TASK_EW_ENABLE_MASK
    t.int_mask = TASK_EW_INT_MASK
    t.int_clear = TASK_EW_INT_CLEAR
    t.regcfg_amount = REGCFG_AMOUNT_LUT_UPLOAD
    t.regcmd_addr = regcmd_dma
    task_buf.write_bytes(bytes(t))


# ---------------------------------------------------------------------------
# elementwise_add_f32
# ---------------------------------------------------------------------------

def elementwise_add_f32(dev, A_f32, B_f32):
    """FP32-in / FP32-out element-wise addition on the NPU.

    Both inputs must have the same shape ``[H, C]`` where C is a multiple of 8.
    Internally computes in FP16: result = fp16(A) + fp16(B), returned as FP32.

    Uses the DPU EW unit in add mode.  Data is stored in the transposed
    feature layout ``[H/8, 1, C, 8]`` where H becomes channels and C becomes
    width.  The DPU_RDMA reads both operands and the EW unit adds them.

    Parameters
    ----------
    A_f32, B_f32 : numpy float32 arrays, same shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    debug.log_section("elementwise_add_f32 START")

    A = np.asarray(A_f32, dtype=np.float32)
    B = np.asarray(B_f32, dtype=np.float32)
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: {A.shape} vs {B.shape}")
    if A.ndim == 1:
        A = A.reshape(1, -1)
        B = B.reshape(1, -1)
    H, C = A.shape

    # H must be aligned to 8 for the channel dimension
    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM} (13-bit register)")
    if C > NPU_MAX_EW_WIDTH:
        raise ValueError(f"C={C}: max {NPU_MAX_EW_WIDTH} (EW cube_w hardware limit)")
    C2 = 8  # FP16 channel group

    # Feature layout [H_aligned/8, 1, C, 8]: width=C, height=1, channels=H_aligned
    buf_elems = H_aligned * C  # total FP16 elements
    buf_size = buf_elems * 2   # bytes
    regcmd_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_a_buf = dev.alloc(buf_size)
    input_b_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # Scatter A and B to transposed feature layout [H_aligned/8, 1, C, 8]
        # In this layout: "channel" = H row, "width" = C col, "height" = 1
        a_fp16 = input_a_buf.as_np(np.float16, count=buf_elems)
        b_fp16 = input_b_buf.as_np(np.float16, count=buf_elems)
        a_fp16[:] = 0
        b_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        # feature_index(C_total, H_total, W_total, C2, c, h, w)
        # Here: C_total=H_aligned (H is channels), H_total=1, W_total=C
        # c = h_val+1 (row becomes channel), h = 1 (always), w = c_val+1
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()

        a_fp16[idx] = A.astype(np.float16).ravel()
        b_fp16[idx] = B.astype(np.float16).ravel()

        debug.log_numpy_array(A, "Raw input A (FP32)", show_all=True)
        debug.log_numpy_array(B, "Raw input B (FP32)", show_all=True)
        debug.log_numpy_array(a_fp16[idx].reshape(H, C), "Input A scattered to NPU layout (FP16)", show_all=True)
        debug.log_numpy_array(b_fp16[idx].reshape(H, C), "Input B scattered to NPU layout (FP16)", show_all=True)

        dev.sync_to_device(input_a_buf, label="input_a_buf")
        dev.sync_to_device(input_b_buf, label="input_b_buf")

        # Generate register commands
        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_elementwise(
            ops, H_aligned, C,
            input_a_buf.dma_addr,
            input_b_buf.dma_addr,
            output_buf.dma_addr,
        )

        debug.log_regcmd(regcmd_buf, f"elementwise_add (H={H}, C={C})", count=REGCMD_COUNT_EW)
        debug.log_task_struct(bytes(task_buf._mmap[:ctypes.sizeof(RknpuTask)]), "EW Task")

        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf, label="regcmd_buf")
        dev.sync_to_device(task_buf, label="task_buf")
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        # Submit to core 0
        dev.submit(task_buf, 0x1)

        # Gather output FP16 -> FP32
        dev.sync_from_device(output_buf, label="output_buf")
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = np.zeros((H, C), dtype=np.float32)
        result[:] = out_fp16[idx].reshape(H, C).astype(np.float32)

        debug.log_numpy_array(out_fp16[idx].reshape(H, C), "Output from NPU (FP16)", show_all=True)
        debug.log_numpy_array(result, "Final output (FP32)", show_all=True)
        debug.log_input_output(A, result, "elementwise_add_f32 COMPLETE")
        return result
    finally:
        dev.free(input_a_buf)
        dev.free(input_b_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# elementwise_mul_f32
# ---------------------------------------------------------------------------

def elementwise_mul_f32(dev, A_f32, B_f32):
    """FP16-precision element-wise multiplication on the NPU.

    Both inputs must have the same shape ``[H, C]`` where C <= 8176.
    Internally computes in FP16: result = fp16(A) * fp16(B), returned as FP32.

    Parameters
    ----------
    dev : Device
    A_f32, B_f32 : numpy float32 arrays, same shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    return _elementwise_npu_f32(dev, A_f32, B_f32, 'mul')


def _elementwise_npu_f32(dev, A_f32, B_f32, op):
    """Internal: NPU element-wise op for 'add', 'sub', 'mul', 'div'."""
    A = np.asarray(A_f32, dtype=np.float32)
    B = np.asarray(B_f32, dtype=np.float32)
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: {A.shape} vs {B.shape}")
    if A.ndim == 1:
        A = A.reshape(1, -1)
        B = B.reshape(1, -1)
    H, C = A.shape

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM} (13-bit register)")
    if C > NPU_MAX_EW_WIDTH:
        raise ValueError(f"C={C}: max {NPU_MAX_EW_WIDTH} (EW cube_w hardware limit)")
    C2 = 8

    buf_elems = H_aligned * C
    buf_size = buf_elems * 2
    regcmd_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2

    input_a_buf = dev.alloc(buf_size)
    input_b_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        a_fp16 = input_a_buf.as_np(np.float16, count=buf_elems)
        b_fp16 = input_b_buf.as_np(np.float16, count=buf_elems)
        a_fp16[:] = 0
        b_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()

        a_fp16[idx] = A.astype(np.float16).ravel()
        b_fp16[idx] = B.astype(np.float16).ravel()

        dev.sync_to_device(input_a_buf)
        dev.sync_to_device(input_b_buf)

        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_ew_op(
            ops, op,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_a_dma=input_a_buf.dma_addr,
            src_b_dma=input_b_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
        )

        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = np.zeros((H, C), dtype=np.float32)
        result[:] = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_a_buf)
        dev.free(input_b_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


def elementwise_sub_f32(dev, A_f32, B_f32):
    """FP32-in / FP32-out element-wise subtraction on the NPU.

    Both inputs must have the same shape ``[H, C]`` where C <= 8176.
    Internally computes in FP16: result = fp16(A) - fp16(B), returned as FP32.

    Parameters
    ----------
    A_f32, B_f32 : numpy float32 arrays, same shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    return _elementwise_npu_f32(dev, A_f32, B_f32, 'sub')


def elementwise_div_f32(dev, A_f32, B_f32):
    """FP16-precision element-wise division.

    Both inputs must have the same shape ``[H, C]``.
    Computes ``fp16(A) / fp16(B)`` at FP16 precision, returned as FP32.

    Note: The RKNN-Lite div trace uses a complex 19-task pipeline (LUT + PPU)
    that is not yet reverse-engineered.  Division is performed on the CPU
    at FP16 precision to match NPU semantics.

    Parameters
    ----------
    dev : Device (unused, kept for API consistency)
    A_f32, B_f32 : numpy float32 arrays, same shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    B = np.asarray(B_f32, dtype=np.float32)
    if A.shape != B.shape:
        raise ValueError(f"Shape mismatch: {A.shape} vs {B.shape}")
    A16 = A.astype(np.float16)
    B16 = B.astype(np.float16)
    return (A16 / B16).astype(np.float32)


# ---------------------------------------------------------------------------
# Broadcast elementwise: vector [N] applied to matrix [M, N]
# ---------------------------------------------------------------------------

def elementwise_add_vec_f32(dev, A_f32, b_f32):
    """A[M,N] + b[N] -> result[M,N], add on NPU.

    Broadcasts vector *b* across all rows of matrix *A* and performs
    element-wise addition using the NPU DPU EW unit.

    Data is scattered into matmul output layout ``[N_aligned/8, Mp, 1, 8]``
    where N is channels and M is height.  The bias vector is tiled across
    all rows.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[M, N]``
    b_f32 : numpy float32 array, shape ``[N]``

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    b = np.asarray(b_f32, dtype=np.float32).ravel()
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got ndim={A.ndim}")
    M, N = A.shape
    if b.shape[0] != N:
        raise ValueError(f"b length {b.shape[0]} does not match N={N}")

    N_aligned = align_up(N, 8)
    Mp = pad_m(M)
    C2 = 8  # FP16

    if N_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"N_aligned={N_aligned}: max {NPU_MAX_DPU_DIM}")

    # Feature layout [N_aligned/8, Mp, 1, 8]: channels=N, height=Mp, width=1
    buf_elems = N_aligned * Mp
    buf_size = buf_elems * 2  # FP16 bytes
    regcmd_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = Mp * 1 * C2 * 2  # height * width * C2 * elem_size

    input_a_buf = dev.alloc(buf_size)
    input_b_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        a_fp16 = input_a_buf.as_np(np.float16, count=buf_elems)
        b_fp16 = input_b_buf.as_np(np.float16, count=buf_elems)
        a_fp16[:] = 0
        b_fp16[:] = 0

        # Scatter A into [N_aligned/8, Mp, 1, 8] layout
        A16 = A.astype(np.float16)
        m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
        n_vals = np.arange(N, dtype=np.intp).reshape(1, N)
        a_idx = feature_index(N_aligned, Mp, 1, C2, n_vals + 1, m_vals + 1, 1)
        a_fp16[a_idx.ravel()] = A16.ravel()

        # Scatter b tiled: for each row h in 0..Mp-1, write b[n]
        b16 = b.astype(np.float16)
        for h in range(Mp):
            h_idx = feature_index(N_aligned, Mp, 1, C2,
                                  n_vals.ravel() + 1, h + 1, 1)
            b_fp16[h_idx.ravel()] = b16[:N]

        dev.sync_to_device(input_a_buf)
        dev.sync_to_device(input_b_buf)

        # Generate EW add register commands
        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_ew_op(
            ops, 'add',
            cube_w=0, cube_h=Mp - 1, cube_c=N_aligned - 1,
            src_a_dma=input_a_buf.dma_addr,
            src_b_dma=input_b_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
        )

        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        # Gather result
        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[a_idx.ravel()].reshape(M, N).astype(np.float32)

        return result
    finally:
        dev.free(input_a_buf)
        dev.free(input_b_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


def linear_npu_f32(dev, A, weights_buf, bias, N, core_mask=0x7, relu=False):
    """FP32-in / FP32-out linear layer with NPU bias addition: C = A @ W + bias.

    Unlike :func:`linear_f32`, the bias addition is performed on the NPU
    using the DPU EW unit.  All N-tile matmul + EW add pairs are chained
    into a single submit per M-tile using heterogeneous task chaining.

    Parameters
    ----------
    A : numpy float32 array, shape ``[M, K]``
    weights_buf : Buffer
        Pre-packed FP16 weights from :func:`prepare_weights_fp16`.
    bias : numpy float32 array, shape ``[N]``
    N : int
        Output dimension.
    relu : bool
        Fuse ReLU activation (applied by matmul, before bias add).

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    A = np.asarray(A, dtype=np.float32)
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got ndim={A.ndim}")
    M, K = A.shape
    bias_arr = np.asarray(bias, dtype=np.float32).ravel()
    if bias_arr.shape[0] != N:
        raise ValueError(f"Bias length {bias_arr.shape[0]} does not match N={N}")

    K_aligned = align_up(K, 32)
    C2_in = 8    # FP16 input
    C2_out = 8   # FP16 matmul output (fp16_output=True)

    # Compute M-tile from CBUF capacity (same logic as MatmulContext).
    min_wb = ((32 * K_aligned + NPU_CBUF_BANK_SIZE // 2)
              + NPU_CBUF_BANK_SIZE - 1) // NPU_CBUF_BANK_SIZE
    if min_wb < 1:
        min_wb = 1
    max_fd_banks = NPU_CBUF_BANKS - min_wb
    if max_fd_banks > NPU_CBUF_BANKS - 1:
        max_fd_banks = NPU_CBUF_BANKS - 1
    if max_fd_banks < 1:
        max_fd_banks = 1
    max_pad_m = (max_fd_banks * NPU_CBUF_BANK_SIZE) // (K_aligned * 2)
    M_tile = (max_pad_m // 4) * 4
    if M_tile < 4:
        M_tile = 4

    n_tiles = (N + NPU_MAX_N_PER_SUBMIT - 1) // NPU_MAX_N_PER_SUBMIT
    N_aligned_full = align_up(N, 16)
    Mp_tile = pad_m(M_tile)

    REGCMD_MATMUL_BYTES = REGCMD_COUNT * 8
    # EW regcmd is 73*8=584 bytes; must be 16-byte aligned for DMA.
    REGCMD_EW_STRIDE = align_up(REGCMD_COUNT_EW * 8, 16)  # 592
    REGCMD_EW_STRIDE_U64 = REGCMD_EW_STRIDE // 8          # 74

    # Allocate buffers sized for one M-tile, all N-tiles chained.
    # Task buf holds max(n_tiles) tasks — reused for matmul then EW submits.
    input_size = Mp_tile * K_aligned * 2
    fp16_buf_size = Mp_tile * N_aligned_full * 2   # covers all N-tiles
    regcmd_matmul_size = REGCMD_MATMUL_BYTES * n_tiles
    regcmd_ew_size = REGCMD_EW_STRIDE * n_tiles
    task_size = TASK_SIZE * n_tiles

    input_buf = dev.alloc(input_size)
    matmul_out_buf = dev.alloc(fp16_buf_size)
    bias_buf = dev.alloc(fp16_buf_size)
    ew_out_buf = dev.alloc(fp16_buf_size)
    regcmd_matmul_buf = dev.alloc(regcmd_matmul_size)
    regcmd_ew_buf = dev.alloc(regcmd_ew_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        C_result = np.zeros((M, N), dtype=np.float32)
        A_fp16 = A.astype(np.float16)

        for m_off in range(0, M, M_tile):
            M_this = min(M - m_off, M_tile)
            Mp = pad_m(M_this)

            # Scatter this M-tile to NPU layout
            inp = input_buf.as_np(np.float16, count=Mp * K_aligned)
            _scatter_to_feature(inp, A_fp16[m_off:m_off + M_this],
                                M_this, K, K_aligned, Mp, C2_in)
            dev.sync_to_device(input_buf)

            # Generate all regcmds + bias for all N-tiles
            all_mm_ops = regcmd_matmul_buf.as_np(
                np.uint64, count=REGCMD_COUNT * n_tiles)
            all_ew_ops = regcmd_ew_buf.as_np(
                np.uint64, count=REGCMD_EW_STRIDE_U64 * n_tiles)
            bias_fp16 = bias_buf.as_np(
                np.float16, count=Mp * N_aligned_full)
            bias_fp16[:] = 0

            tile_info = []
            fp16_byte_offset = 0

            for i, n_off in enumerate(range(0, N, NPU_MAX_N_PER_SUBMIT)):
                N_this = min(N - n_off, NPU_MAX_N_PER_SUBMIT)
                n_aligned = align_up(N_this, 16)
                tile_fp16_bytes = Mp * n_aligned * 2
                fp16_elem_offset = fp16_byte_offset // 2

                # --- Matmul regcmd ---
                mm_ops = all_mm_ops[i * REGCMD_COUNT:(i + 1) * REGCMD_COUNT]
                w_off = int(weight_index_fp16(K_aligned, n_off + 1, 1)) * 2
                gen_matmul_fp16(
                    mm_ops, M_this, K_aligned, n_aligned,
                    input_buf.dma_addr,
                    weights_buf.dma_addr + w_off,
                    matmul_out_buf.dma_addr + fp16_byte_offset,
                    fp16_output=True, relu=relu,
                )

                # --- EW add regcmd (at 16-byte aligned stride) ---
                ew_ops = all_ew_ops[
                    i * REGCMD_EW_STRIDE_U64:
                    i * REGCMD_EW_STRIDE_U64 + REGCMD_COUNT_EW]
                surf_stride = Mp * 1 * C2_out * 2
                gen_ew_op(
                    ew_ops, 'add',
                    cube_w=0, cube_h=Mp - 1, cube_c=n_aligned - 1,
                    src_a_dma=matmul_out_buf.dma_addr + fp16_byte_offset,
                    src_b_dma=bias_buf.dma_addr + fp16_byte_offset,
                    dst_dma=ew_out_buf.dma_addr + fp16_byte_offset,
                    surf_stride=surf_stride,
                )

                # --- Fill tiled bias at this offset ---
                b16 = bias_arr[n_off:n_off + N_this].astype(np.float16)
                n_vals = np.arange(N_this, dtype=np.intp)
                for h in range(Mp):
                    h_idx = feature_index(n_aligned, Mp, 1, C2_out,
                                          n_vals + 1, h + 1, 1)
                    bias_fp16[fp16_elem_offset + h_idx.ravel()] = b16

                tile_info.append((n_off, N_this, n_aligned, fp16_elem_offset))
                fp16_byte_offset += tile_fp16_bytes

            # Patch PC chain links for matmul regcmd blobs.
            apply_pc_chaining(regcmd_matmul_buf, all_mm_ops, n_tiles)

            total_fp16_elems = fp16_byte_offset // 2

            # Sync regcmds and bias (both submits read from these)
            dev.sync_to_device(regcmd_matmul_buf)
            dev.sync_to_device(regcmd_ew_buf)
            dev.sync_to_device(bias_buf)

            # --- Submit 1: chain all N-tile matmuls (homogeneous CNA+DPU) ---
            for i in range(n_tiles):
                t = RknpuTask()
                t.enable_mask = TASK_ENABLE_MASK
                t.int_mask = TASK_INT_MASK
                t.int_clear = TASK_INT_CLEAR
                t.regcfg_amount = REGCFG_AMOUNT
                t.regcmd_addr = (regcmd_matmul_buf.dma_addr
                                 + i * REGCMD_MATMUL_BYTES)
                task_buf.write_bytes(bytes(t), offset=i * TASK_SIZE)
            dev.sync_to_device(task_buf)

            matmul_out_buf.zero(fp16_byte_offset)
            dev.sync_to_device(matmul_out_buf)

            dev.submit(task_buf, 0x1, num_tasks=n_tiles)

            # --- Submit 2: individual EW adds (DPU-only tasks don't support
            #     PC chaining, so submit one at a time) ---
            ew_out_buf.zero(fp16_byte_offset)
            dev.sync_to_device(ew_out_buf)

            for i in range(n_tiles):
                t = RknpuTask()
                t.enable_mask = TASK_EW_ENABLE_MASK
                t.int_mask = TASK_EW_INT_MASK
                t.int_clear = TASK_EW_INT_CLEAR
                t.regcfg_amount = REGCFG_AMOUNT_EW
                t.regcmd_addr = (regcmd_ew_buf.dma_addr
                                 + i * REGCMD_EW_STRIDE)
                task_buf.write_bytes(bytes(t), offset=0)
                dev.sync_to_device(task_buf)
                dev.submit(task_buf, 0x1)

            # Gather all tiles from EW output (FP16 -> FP32)
            dev.sync_from_device(ew_out_buf)
            out_fp16 = ew_out_buf.as_np(np.float16, count=total_fp16_elems)
            for n_off, N_this, n_aligned, elem_off in tile_info:
                tile_out = _gather_from_feature(
                    out_fp16[elem_off:elem_off + Mp * n_aligned],
                    M_this, N_this, n_aligned, Mp, C2_out)
                C_result[m_off:m_off + M_this,
                         n_off:n_off + N_this] = tile_out.astype(np.float32)

        return C_result
    finally:
        dev.free(input_buf)
        dev.free(matmul_out_buf)
        dev.free(bias_buf)
        dev.free(ew_out_buf)
        dev.free(regcmd_matmul_buf)
        dev.free(regcmd_ew_buf)
        dev.free(task_buf)


def elementwise_mul_vec_f32(dev, A_f32, b_f32):
    """A[M,N] * b[N] -> result[M,N], broadcast multiply on NPU.

    Broadcasts vector *b* across all rows of matrix *A* and performs
    element-wise multiplication using the NPU DPU EW unit.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[M, N]``
    b_f32 : numpy float32 array, shape ``[N]``

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    return _elementwise_vec_npu_f32(dev, A_f32, b_f32, 'mul')


def _elementwise_vec_npu_f32(dev, A_f32, b_f32, op):
    """Internal: NPU broadcast vector elementwise for 'add', 'sub', 'mul', 'div'."""
    A = np.asarray(A_f32, dtype=np.float32)
    b = np.asarray(b_f32, dtype=np.float32).ravel()
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got ndim={A.ndim}")
    M, N = A.shape
    if b.shape[0] != N:
        raise ValueError(f"b length {b.shape[0]} does not match N={N}")

    N_aligned = align_up(N, 8)
    Mp = pad_m(M)
    C2 = 8

    if N_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"N_aligned={N_aligned}: max {NPU_MAX_DPU_DIM}")

    buf_elems = N_aligned * Mp
    buf_size = buf_elems * 2
    regcmd_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = Mp * 1 * C2 * 2

    input_a_buf = dev.alloc(buf_size)
    input_b_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        a_fp16 = input_a_buf.as_np(np.float16, count=buf_elems)
        b_fp16 = input_b_buf.as_np(np.float16, count=buf_elems)
        a_fp16[:] = 0
        b_fp16[:] = 0

        A16 = A.astype(np.float16)
        m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
        n_vals = np.arange(N, dtype=np.intp).reshape(1, N)
        a_idx = feature_index(N_aligned, Mp, 1, C2, n_vals + 1, m_vals + 1, 1)
        a_fp16[a_idx.ravel()] = A16.ravel()

        b16 = b.astype(np.float16)
        for h in range(Mp):
            h_idx = feature_index(N_aligned, Mp, 1, C2,
                                  n_vals.ravel() + 1, h + 1, 1)
            b_fp16[h_idx.ravel()] = b16[:N]

        dev.sync_to_device(input_a_buf)
        dev.sync_to_device(input_b_buf)

        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_ew_op(
            ops, op,
            cube_w=0, cube_h=Mp - 1, cube_c=N_aligned - 1,
            src_a_dma=input_a_buf.dma_addr,
            src_b_dma=input_b_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
        )

        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[a_idx.ravel()].reshape(M, N).astype(np.float32)

        return result
    finally:
        dev.free(input_a_buf)
        dev.free(input_b_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


def elementwise_sub_vec_f32(dev, A_f32, b_f32):
    """A[M,N] - b[N] -> result[M,N], subtract on NPU.

    Broadcasts vector *b* across all rows of matrix *A* and performs
    element-wise subtraction using the NPU DPU EW unit.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[M, N]``
    b_f32 : numpy float32 array, shape ``[N]``

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    return _elementwise_vec_npu_f32(dev, A_f32, b_f32, 'sub')


def elementwise_div_vec_f32(dev, A_f32, b_f32):
    """A[M,N] / b[N] -> result[M,N], FP16-precision broadcast divide.

    Broadcasts vector *b* across all rows of matrix *A* and performs
    element-wise division at FP16 precision.

    Parameters
    ----------
    dev : Device (unused, kept for API consistency)
    A_f32 : numpy float32 array, shape ``[M, N]``
    b_f32 : numpy float32 array, shape ``[N]``

    Returns
    -------
    numpy float32 array, shape ``[M, N]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    b = np.asarray(b_f32, dtype=np.float32).ravel()
    if A.ndim != 2:
        raise ValueError(f"A must be 2-D, got ndim={A.ndim}")
    M, N = A.shape
    if b.shape[0] != N:
        raise ValueError(f"b length {b.shape[0]} does not match N={N}")

    A16 = A.astype(np.float16)
    b16 = b.astype(np.float16)
    return (A16 / b16).astype(np.float32)


# ---------------------------------------------------------------------------
# scalar_mul_f32 (NPU BS multiply path)
# ---------------------------------------------------------------------------

def scalar_mul_f32(dev, A_f32, scalar):
    """FP16-precision element-wise scalar multiplication on the NPU.

    Uses the DPU BS multiply path to multiply every element of *A* by a
    scalar constant.  Input and output are FP32 with FP16 internal precision.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``
    scalar : float
        Scalar value to multiply by.

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")
    H, C = A.shape

    # Encode scalar as FP16
    scalar_fp16 = int(np.float16(scalar).view(np.uint16))

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")
    if C > NPU_MAX_DPU_DIM:
        raise ValueError(f"C={C}: max {NPU_MAX_DPU_DIM}")
    C2 = 8  # FP16 channel group

    # Feature layout [H_aligned/8, 1, C, 8]: H becomes channels, C becomes width
    buf_elems = H_aligned * C
    buf_size = buf_elems * 2   # FP16 bytes
    regcmd_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2   # width * C2 * elem_size

    input_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # Scatter A to transposed feature layout
        inp_fp16 = input_buf.as_np(np.float16, count=buf_elems)
        inp_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
        inp_fp16[idx] = A.astype(np.float16).ravel()
        dev.sync_to_device(input_buf)

        # Generate BS multiply register commands
        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_bs_mul(
            ops,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_dma=input_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
            scalar_fp16=scalar_fp16,
        )

        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        # Gather output FP16 -> FP32
        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# tanh_f32 (NPU LUT-based activation)
# ---------------------------------------------------------------------------

def tanh_f32(dev, A_f32):
    """FP16-precision tanh activation on the NPU using hardware LUT.

    Uses a 2-step NPU pipeline:
    1. Upload tanh LUT tables (513 LE + 513 LO entries)
    2. Execute LUT activation with BN pre-scaling

    The BN stage pre-scales inputs to map the tanh domain to the LUT index
    range, the EW stage performs the LUT lookup, and the output conversion
    produces the final FP16 result.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    from .lut_tables import TANH_LE_TABLE, TANH_LO_TABLE

    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")
    H, C = A.shape

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")
    if C > NPU_MAX_DPU_DIM:
        raise ValueError(f"C={C}: max {NPU_MAX_DPU_DIM}")
    C2 = 8  # FP16 channel group

    # Feature layout [H_aligned/8, 1, C, 8]: H becomes channels, C becomes width
    buf_elems = H_aligned * C
    buf_size = buf_elems * 2   # FP16 bytes
    regcmd_lut_size = REGCMD_COUNT_LUT_UPLOAD * 8
    regcmd_exec_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2   # width * C2 * elem_size

    input_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_lut_buf = dev.alloc(regcmd_lut_size)
    regcmd_exec_buf = dev.alloc(regcmd_exec_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # Scatter input to transposed feature layout
        inp_fp16 = input_buf.as_np(np.float16, count=buf_elems)
        inp_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
        inp_fp16[idx] = A.astype(np.float16).ravel()
        dev.sync_to_device(input_buf)

        # --- Submit 1: LUT upload ---
        ops_lut = regcmd_lut_buf.as_np(np.uint64, count=REGCMD_COUNT_LUT_UPLOAD)
        gen_lut_upload(ops_lut, TANH_LE_TABLE, TANH_LO_TABLE,
                       dummy_dma=input_buf.dma_addr)

        fill_lut_upload_task(task_buf, regcmd_lut_buf.dma_addr)
        dev.sync_to_device(regcmd_lut_buf)
        dev.sync_to_device(task_buf)

        dev.submit(task_buf, 0x1)

        # --- Submit 2: LUT execute (tanh) ---
        ops_exec = regcmd_exec_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_lut_execute(
            ops_exec,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_dma=input_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
        )

        fill_ew_task(task_buf, regcmd_exec_buf.dma_addr)
        dev.sync_to_device(regcmd_exec_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        # Gather output FP16 -> FP32
        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_lut_buf)
        dev.free(regcmd_exec_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# gelu_f32 (NPU tanh + CPU composition)
# ---------------------------------------------------------------------------

def gelu_f32(dev, A_f32):
    """GELU activation using NPU tanh + CPU composition.

    Implements the sigmoid approximation used by SmolVLM::

        GELU(x) = x * 0.5 * (1 + tanh(0.851 * x))

    The tanh is computed on the NPU via hardware LUT.  The input scaling
    and final composition are done on the CPU (cheap numpy ops).

    Internal precision is FP16, matching the NPU pipeline.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")

    # FP16 precision throughout (matches NPU semantics)
    A16 = A.astype(np.float16)
    # Scale by 0.851 = 1.702/2 at FP16 precision
    scaled = (A16 * np.float16(0.851)).astype(np.float32)
    # tanh on NPU via hardware LUT
    t = tanh_f32(dev, scaled)
    # Compose: GELU = x * 0.5 * (1 + tanh(0.851 * x))
    return A16.astype(np.float32) * np.float32(0.5) * (np.float32(1.0) + t)


# ---------------------------------------------------------------------------
# gelu_npu_f32 (all-NPU: sigmoid LUT + EW multiply)
# ---------------------------------------------------------------------------

def gelu_npu_f32(dev, A_f32):
    """All-NPU GELU activation using sigmoid(1.702x) approximation.

    Implements::

        GELU(x) ≈ x × σ(1.702x)

    Three separate NPU submissions (not PC-chained — see SubmitBatch
    docstring in graph.py for the EW→EW WDMA/RDMA hazard):
    1. Upload sigmoid LUT tables
    2. Execute sigmoid LUT with BN pre-scale = 4416 (≈ 2596 × 1.702)
    3. Elementwise multiply: x × sigmoid(1.702x)

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    from .lut_tables import SIGMOID_LE_TABLE, SIGMOID_LO_TABLE

    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")
    H, C = A.shape

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")
    if C > NPU_MAX_EW_WIDTH:
        raise ValueError(f"C={C}: max {NPU_MAX_EW_WIDTH}")
    C2 = 8

    buf_elems = H_aligned * C
    buf_size = buf_elems * 2
    regcmd_lut_size = REGCMD_COUNT_LUT_UPLOAD * 8
    regcmd_ew_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2

    input_buf = dev.alloc(buf_size)
    sigmoid_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_lut_buf = dev.alloc(regcmd_lut_size)
    regcmd_ew_buf = dev.alloc(regcmd_ew_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp_fp16 = input_buf.as_np(np.float16, count=buf_elems)
        inp_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
        inp_fp16[idx] = A.astype(np.float16).ravel()
        dev.sync_to_device(input_buf)

        # --- Submit 1: LUT upload (sigmoid tables) ---
        ops_lut = regcmd_lut_buf.as_np(np.uint64, count=REGCMD_COUNT_LUT_UPLOAD)
        gen_lut_upload(ops_lut, SIGMOID_LE_TABLE, SIGMOID_LO_TABLE,
                       dummy_dma=input_buf.dma_addr)

        fill_lut_upload_task(task_buf, regcmd_lut_buf.dma_addr)
        dev.sync_to_device(regcmd_lut_buf)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)

        # --- Submit 2: sigmoid(1.702x) via LUT ---
        # BN pre-scale = 4416 (FP16 0x6C50) ≈ 2596 × 1.702
        ops_ew = regcmd_ew_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_lut_execute(
            ops_ew,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_dma=input_buf.dma_addr,
            dst_dma=sigmoid_buf.dma_addr,
            surf_stride=surf_stride,
            bn_mul_cfg=0x6C500000,
            ew_cfg=0x300,
            lut_le_slope_scale=0x5A43,
            lut_le_slope_shift=0x16,
        )

        fill_ew_task(task_buf, regcmd_ew_buf.dma_addr)
        dev.sync_to_device(regcmd_ew_buf)
        dev.sync_to_device(task_buf)
        sigmoid_buf.zero(buf_size)
        dev.sync_to_device(sigmoid_buf)
        dev.submit(task_buf, 0x1)

        # --- Submit 3: x × sigmoid(1.702x) ---
        gen_ew_op(
            ops_ew, 'mul',
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_a_dma=input_buf.dma_addr,
            src_b_dma=sigmoid_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
        )

        fill_ew_task(task_buf, regcmd_ew_buf.dma_addr)
        dev.sync_to_device(regcmd_ew_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)
        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_buf)
        dev.free(sigmoid_buf)
        dev.free(output_buf)
        dev.free(regcmd_lut_buf)
        dev.free(regcmd_ew_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# silu_f32 (NPU: x * sigmoid(x), aka Swish)
# ---------------------------------------------------------------------------

def silu_f32(dev, A_f32):
    """All-NPU SiLU (Swish) activation: x * sigmoid(x).

    3-submit pipeline:
    1. Upload sigmoid LUT tables
    2. Execute sigmoid LUT  (sigmoid_buf = sigmoid(x))
    3. Elementwise multiply  (output_buf = x * sigmoid(x))

    EW→EW PC chaining has a WDMA/RDMA race condition on shared
    buffers (sporadic corruption on certain shapes), so we use
    separate submits with implicit ioctl fences between them.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    from .lut_tables import SIGMOID_LE_TABLE, SIGMOID_LO_TABLE

    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")
    H, C = A.shape

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")
    if C > NPU_MAX_EW_WIDTH:
        raise ValueError(f"C={C}: max {NPU_MAX_EW_WIDTH}")
    C2 = 8

    buf_elems = H_aligned * C
    buf_size = buf_elems * 2
    regcmd_lut_size = REGCMD_COUNT_LUT_UPLOAD * 8
    regcmd_ew_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2

    input_buf = dev.alloc(buf_size)
    sigmoid_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_lut_buf = dev.alloc(regcmd_lut_size)
    regcmd_ew_buf = dev.alloc(regcmd_ew_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp_fp16 = input_buf.as_np(np.float16, count=buf_elems)
        inp_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
        inp_fp16[idx] = A.astype(np.float16).ravel()
        dev.sync_to_device(input_buf)

        # --- Submit 1: LUT upload (sigmoid tables) ---
        ops_lut = regcmd_lut_buf.as_np(np.uint64, count=REGCMD_COUNT_LUT_UPLOAD)
        gen_lut_upload(ops_lut, SIGMOID_LE_TABLE, SIGMOID_LO_TABLE,
                       dummy_dma=input_buf.dma_addr)

        fill_lut_upload_task(task_buf, regcmd_lut_buf.dma_addr)
        dev.sync_to_device(regcmd_lut_buf)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)

        # --- Submit 2: sigmoid(x) via LUT ---
        ops_ew = regcmd_ew_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_lut_execute(
            ops_ew,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_dma=input_buf.dma_addr,
            dst_dma=sigmoid_buf.dma_addr,
            surf_stride=surf_stride,
            bn_mul_cfg=0x69120000,
            ew_cfg=0x300,
            lut_le_slope_scale=0x5A43,
            lut_le_slope_shift=0x16,
        )

        fill_ew_task(task_buf, regcmd_ew_buf.dma_addr)
        dev.sync_to_device(regcmd_ew_buf)
        dev.sync_to_device(task_buf)
        sigmoid_buf.zero(buf_size)
        dev.sync_to_device(sigmoid_buf)
        dev.submit(task_buf, 0x1)

        # --- Submit 3: x * sigmoid(x) ---
        gen_ew_op(
            ops_ew, 'mul',
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_a_dma=input_buf.dma_addr,
            src_b_dma=sigmoid_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
        )

        fill_ew_task(task_buf, regcmd_ew_buf.dma_addr)
        dev.sync_to_device(regcmd_ew_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)
        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_buf)
        dev.free(sigmoid_buf)
        dev.free(output_buf)
        dev.free(regcmd_lut_buf)
        dev.free(regcmd_ew_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# sigmoid_f32 (NPU LUT-based activation)
# ---------------------------------------------------------------------------

def sigmoid_f32(dev, A_f32):
    """FP16-precision sigmoid activation on the NPU using hardware LUT.

    Uses a 2-step NPU pipeline:
    1. Upload sigmoid LUT tables (513 LE + 513 LO entries)
    2. Execute LUT activation with BN pre-scaling

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    from .lut_tables import SIGMOID_LE_TABLE, SIGMOID_LO_TABLE

    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")
    H, C = A.shape

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")
    if C > NPU_MAX_DPU_DIM:
        raise ValueError(f"C={C}: max {NPU_MAX_DPU_DIM}")
    C2 = 8

    buf_elems = H_aligned * C
    buf_size = buf_elems * 2
    regcmd_lut_size = REGCMD_COUNT_LUT_UPLOAD * 8
    regcmd_exec_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2

    input_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_lut_buf = dev.alloc(regcmd_lut_size)
    regcmd_exec_buf = dev.alloc(regcmd_exec_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp_fp16 = input_buf.as_np(np.float16, count=buf_elems)
        inp_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
        inp_fp16[idx] = A.astype(np.float16).ravel()
        dev.sync_to_device(input_buf)

        # --- Submit 1: LUT upload ---
        ops_lut = regcmd_lut_buf.as_np(np.uint64, count=REGCMD_COUNT_LUT_UPLOAD)
        gen_lut_upload(ops_lut, SIGMOID_LE_TABLE, SIGMOID_LO_TABLE,
                       dummy_dma=input_buf.dma_addr)

        fill_lut_upload_task(task_buf, regcmd_lut_buf.dma_addr)
        dev.sync_to_device(regcmd_lut_buf)
        dev.sync_to_device(task_buf)

        dev.submit(task_buf, 0x1)

        # --- Submit 2: LUT execute (sigmoid) ---
        ops_exec = regcmd_exec_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_lut_execute(
            ops_exec,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_dma=input_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
            bn_mul_cfg=0x69120000,
            ew_cfg=0x300,
            lut_le_slope_scale=0x5A43,
            lut_le_slope_shift=0x16,
        )

        fill_ew_task(task_buf, regcmd_exec_buf.dma_addr)
        dev.sync_to_device(regcmd_exec_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_lut_buf)
        dev.free(regcmd_exec_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# exp_f32 (NPU LUT-based)
# ---------------------------------------------------------------------------

def exp_f32(dev, A_f32):
    """FP16-precision exp() on the NPU using hardware LUT.

    Uses a 2-step NPU pipeline:
    1. Upload exp LUT tables (513 LE + 513 LO entries)
    2. Execute LUT activation with BN pre-scaling

    Accurate for inputs in [-11, 0] (Q0.15 output range [0, 1]).
    For inputs > 0, output saturates at ~1.0 (LUT limitation).
    Primary use case: softmax where inputs are always <= 0 after max subtraction.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, shape ``[H, C]``

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    from .lut_tables import EXP_LE_TABLE, EXP_LO_TABLE

    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")
    H, C = A.shape

    H_aligned = align_up(H, 8)
    if H_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"H_aligned={H_aligned}: max {NPU_MAX_DPU_DIM}")
    if C > NPU_MAX_DPU_DIM:
        raise ValueError(f"C={C}: max {NPU_MAX_DPU_DIM}")
    C2 = 8

    buf_elems = H_aligned * C
    buf_size = buf_elems * 2
    regcmd_lut_size = REGCMD_COUNT_LUT_UPLOAD * 8
    regcmd_exec_size = REGCMD_COUNT_EW * 8
    task_size = ctypes.sizeof(RknpuTask)
    surf_stride = C * C2 * 2

    input_buf = dev.alloc(buf_size)
    output_buf = dev.alloc(buf_size)
    regcmd_lut_buf = dev.alloc(regcmd_lut_size)
    regcmd_exec_buf = dev.alloc(regcmd_exec_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        inp_fp16 = input_buf.as_np(np.float16, count=buf_elems)
        inp_fp16[:] = 0

        h_vals = np.arange(H, dtype=np.intp).reshape(H, 1)
        c_vals = np.arange(C, dtype=np.intp).reshape(1, C)
        idx = feature_index(H_aligned, 1, C, C2, h_vals + 1, 1, c_vals + 1).ravel()
        inp_fp16[idx] = A.astype(np.float16).ravel()
        dev.sync_to_device(input_buf)

        # --- Submit 1: LUT upload ---
        ops_lut = regcmd_lut_buf.as_np(np.uint64, count=REGCMD_COUNT_LUT_UPLOAD)
        gen_lut_upload(ops_lut, EXP_LE_TABLE, EXP_LO_TABLE,
                       dummy_dma=input_buf.dma_addr)

        fill_lut_upload_task(task_buf, regcmd_lut_buf.dma_addr)
        dev.sync_to_device(regcmd_lut_buf)
        dev.sync_to_device(task_buf)

        dev.submit(task_buf, 0x1)

        # --- Submit 2: LUT execute (exp) ---
        ops_exec = regcmd_exec_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
        gen_lut_execute(
            ops_exec,
            cube_w=C - 1, cube_h=0, cube_c=H_aligned - 1,
            src_dma=input_buf.dma_addr,
            dst_dma=output_buf.dma_addr,
            surf_stride=surf_stride,
            bn_mul_cfg=0x65D10000,
            ew_cfg=0x300,
        )

        fill_ew_task(task_buf, regcmd_exec_buf.dma_addr)
        dev.sync_to_device(regcmd_exec_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(buf_size)
        dev.sync_to_device(output_buf)

        dev.submit(task_buf, 0x1)

        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=buf_elems)
        result = out_fp16[idx].reshape(H, C).astype(np.float32)

        return result
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_lut_buf)
        dev.free(regcmd_exec_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# CPU activations (trivial ops where DMA overhead > compute)
# ---------------------------------------------------------------------------

def relu_f32(A_f32):
    """ReLU activation at FP16 precision (CPU).

    Parameters
    ----------
    A_f32 : numpy float32 array

    Returns
    -------
    numpy float32 array, same shape
    """
    A = np.asarray(A_f32, dtype=np.float32)
    return np.maximum(A.astype(np.float16), np.float16(0)).astype(np.float32)


def leaky_relu_f32(A_f32, alpha=0.01):
    """Leaky ReLU activation at FP16 precision (CPU).

    Parameters
    ----------
    A_f32 : numpy float32 array
    alpha : float
        Negative slope. Default 0.01.

    Returns
    -------
    numpy float32 array, same shape
    """
    A16 = np.asarray(A_f32, dtype=np.float32).astype(np.float16)
    alpha16 = np.float16(alpha)
    return np.where(A16 > np.float16(0), A16, A16 * alpha16).astype(np.float32)


def elu_f32(A_f32, alpha=1.0):
    """ELU activation at FP16 precision (CPU).

    Parameters
    ----------
    A_f32 : numpy float32 array
    alpha : float
        Scale for negative region. Default 1.0.

    Returns
    -------
    numpy float32 array, same shape
    """
    A16 = np.asarray(A_f32, dtype=np.float32).astype(np.float16)
    alpha16 = np.float16(alpha)
    return np.where(
        A16 > np.float16(0),
        A16,
        alpha16 * (np.exp(A16.astype(np.float32)).astype(np.float16) - np.float16(1))
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# rms_norm_f32 / layer_norm_f32 (CPU)
# ---------------------------------------------------------------------------

def rms_norm_f32(A_f32, gamma_f32, eps=1e-6):
    """RMSNorm at FP32 precision (CPU).

    Computes::

        RMSNorm(x) = x / sqrt(mean(x^2) + eps) * gamma

    Parameters
    ----------
    A_f32 : numpy float32 array, shape ``[H, C]``
    gamma_f32 : numpy float32 array, shape ``[C]``
        Per-channel scale weights.
    eps : float
        Small constant for numerical stability. Default 1e-6.

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    gamma = np.asarray(gamma_f32, dtype=np.float32)
    rms = np.sqrt(np.mean(A * A, axis=-1, keepdims=True) + eps)
    return (A / rms) * gamma


def layer_norm_f32(A_f32, gamma_f32=None, beta_f32=None, eps=1e-5):
    """LayerNorm at FP32 precision (CPU).

    Computes::

        LayerNorm(x) = (x - mean) / sqrt(var + eps) * gamma + beta

    Parameters
    ----------
    A_f32 : numpy float32 array, shape ``[H, C]``
    gamma_f32 : numpy float32 array, shape ``[C]``, optional
        Per-channel scale. If None, no scaling applied.
    beta_f32 : numpy float32 array, shape ``[C]``, optional
        Per-channel bias. If None, no bias applied.
    eps : float
        Small constant for numerical stability. Default 1e-5.

    Returns
    -------
    numpy float32 array, shape ``[H, C]``
    """
    A = np.asarray(A_f32, dtype=np.float32)
    mean = np.mean(A, axis=-1, keepdims=True)
    var = np.var(A, axis=-1, keepdims=True)
    x_norm = (A - mean) / np.sqrt(var + eps)
    if gamma_f32 is not None:
        x_norm = x_norm * np.asarray(gamma_f32, dtype=np.float32)
    if beta_f32 is not None:
        x_norm = x_norm + np.asarray(beta_f32, dtype=np.float32)
    return x_norm


# ---------------------------------------------------------------------------
# softmax_f32 (CPU, FP16 precision to match NPU pipeline)
# ---------------------------------------------------------------------------

def softmax_f32(A_f32, axis=-1):
    """Softmax at FP16 precision (CPU).

    Computes ``softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))`` along
    the specified axis.  Internal arithmetic uses FP16 to match NPU semantics.

    Parameters
    ----------
    A_f32 : numpy float32 array
    axis : int
        Axis along which to compute softmax (default -1, last axis).

    Returns
    -------
    numpy float32 array, same shape
    """
    A = np.asarray(A_f32, dtype=np.float32)
    A16 = A.astype(np.float16)
    # Subtract max for numerical stability (FP16 precision)
    max_val = np.max(A16, axis=axis, keepdims=True)
    shifted = (A16 - max_val).astype(np.float32)
    # exp at FP32 then truncate to FP16 (matches NPU LUT precision)
    exp_vals = np.exp(shifted).astype(np.float16)
    sum_vals = np.sum(exp_vals.astype(np.float32), axis=axis, keepdims=True).astype(np.float16)
    result = (exp_vals.astype(np.float32) / sum_vals.astype(np.float32))
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# softmax_npu_f32 (hybrid: CPU max/sub + NPU exp + CPU sum/div)
# ---------------------------------------------------------------------------

def softmax_npu_f32(dev, A_f32, axis=-1):
    """Softmax using NPU hardware exp() LUT.

    Computes ``softmax(x) = exp(x - max(x)) / sum(exp(x - max(x)))`` along
    the specified axis.  The exp() step runs on the NPU via hardware LUT;
    max, subtract, sum, and divide are done on the CPU.

    Parameters
    ----------
    dev : Device
    A_f32 : numpy float32 array, 2-D ``[H, C]``
        Softmax is computed along *axis* (default: last axis).
    axis : int
        Axis along which to compute softmax (default -1, last axis).

    Returns
    -------
    numpy float32 array, same shape
    """
    A = np.asarray(A_f32, dtype=np.float32)
    if A.ndim == 1:
        A = A.reshape(1, -1)
    if A.ndim != 2:
        raise ValueError(f"A must be 1-D or 2-D, got ndim={A.ndim}")

    A16 = A.astype(np.float16)
    # CPU: subtract max for numerical stability (FP16 precision)
    max_val = np.max(A16, axis=axis, keepdims=True)
    shifted = (A16 - max_val).astype(np.float32)

    # NPU: exp via hardware LUT (accurate for inputs <= 0)
    exp_vals = exp_f32(dev, shifted)

    # CPU: normalize
    exp_vals_f16 = exp_vals.astype(np.float16)
    sum_vals = np.sum(exp_vals_f16.astype(np.float32), axis=axis, keepdims=True).astype(np.float16)
    result = exp_vals_f16.astype(np.float32) / sum_vals.astype(np.float32)
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# pool_f32
# ---------------------------------------------------------------------------

def pool_f32(dev, input_f32, H, W, C, kH, kW, stride_h, stride_w,
             pad_h, pad_w, method, core_mask=0x1):
    """Standalone PPU pooling: avg (0), max (1), or min (2).

    Parameters
    ----------
    input_f32 : numpy float32 array, shape ``[H, W, C]``

    Returns
    -------
    numpy float32 array, shape ``[H_out, W_out, C]``
    """
    if H < 1 or W < 1 or C < 1:
        raise ValueError(f"Dimensions must be >= 1, got H={H}, W={W}, C={C}")
    if kH < 1 or kW < 1:
        raise ValueError(f"Kernel dims must be >= 1, got kH={kH}, kW={kW}")
    if stride_h < 1 or stride_w < 1:
        raise ValueError(f"Strides must be >= 1, got stride_h={stride_h}, stride_w={stride_w}")
    inp = np.asarray(input_f32, dtype=np.float32).reshape(H, W, C)

    H_out = (H + 2 * pad_h - kH) // stride_h + 1
    W_out = (W + 2 * pad_w - kW) // stride_w + 1
    if H_out < 1 or W_out < 1:
        raise ValueError(f"Pool output dims must be >= 1, got H_out={H_out}, W_out={W_out}")

    C_aligned = align_up(C, 32)
    if C_aligned > NPU_MAX_DPU_DIM:
        raise ValueError(f"C_aligned={C_aligned}: max {NPU_MAX_DPU_DIM} (13-bit register)")
    C2 = 8  # FP16

    input_size = C_aligned * H * W * 2
    output_size = C_aligned * H_out * W_out * 2
    regcmd_size = REGCMD_COUNT_PPU * 8
    task_size = ctypes.sizeof(RknpuTask)

    input_buf = dev.alloc(input_size)
    output_buf = dev.alloc(output_size)
    regcmd_buf = dev.alloc(regcmd_size)
    task_buf = dev.alloc(task_size, MEM_TASK)

    try:
        # FP32 -> FP16 in NPU feature layout [C/8, H, W, 8]
        inp_fp16 = input_buf.as_np(np.float16, count=C_aligned * H * W)
        inp_fp16[:] = 0

        for h in range(H):
            for w in range(W):
                for c in range(C):
                    idx = feature_index(C_aligned, H, W, C2, c + 1, h + 1, w + 1)
                    inp_fp16[idx] = np.float16(inp[h, w, c])

        dev.sync_to_device(input_buf)

        # Generate PPU register commands
        ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_PPU)
        gen_pool(
            ops, H, W, C_aligned, kH, kW, stride_h, stride_w,
            pad_h, pad_h, pad_w, pad_w,
            method, input_buf.dma_addr, output_buf.dma_addr,
            PREC_FLOAT16,
        )

        fill_pool_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        output_buf.zero(output_size)
        dev.sync_to_device(output_buf)

        # Submit to first active core
        mask = 1
        for i in range(3):
            if core_mask & (1 << i):
                mask = 1 << i
                break
        dev.submit(task_buf, mask)

        # Gather FP16 output -> FP32
        dev.sync_from_device(output_buf)
        out_fp16 = output_buf.as_np(np.float16, count=C_aligned * H_out * W_out)

        output = np.zeros((H_out, W_out, C), dtype=np.float32)
        for h in range(H_out):
            for w in range(W_out):
                for c in range(C):
                    idx = feature_index(C_aligned, H_out, W_out, C2,
                                        c + 1, h + 1, w + 1)
                    output[h, w, c] = float(out_fp16[idx])

        return output
    finally:
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# sdpa_f32 — Scaled Dot-Product Attention
# ---------------------------------------------------------------------------

def sdpa_f32(dev, Q, K, V, scale=None, causal=False):
    """Scaled Dot-Product Attention on the NPU.

    Computes::

        Attention(Q, K, V) = softmax(Q @ K^T * scale) @ V

    Composed from existing NPU primitives:
    matmul_fp16 (Q @ K^T), scalar_mul_f32 (scale), softmax_npu_f32, matmul_fp16 (attn @ V).

    Supports single-head (2-D) and multi-head (3-D) inputs.

    Parameters
    ----------
    dev : Device
    Q : numpy float32 array, ``[seq_len, d_k]`` or ``[num_heads, seq_len, d_k]``
    K : numpy float32 array, same shape as Q
    V : numpy float32 array, ``[seq_len, d_v]`` or ``[num_heads, seq_len, d_v]``
    scale : float, optional
        Scaling factor applied to Q @ K^T.  Default ``1 / sqrt(d_k)``.
    causal : bool
        If True, apply causal mask (upper triangle = -inf) before softmax.

    Returns
    -------
    numpy float32 array, same leading dims as Q, last dim = d_v
    """
    Q = np.asarray(Q, dtype=np.float32)
    K = np.asarray(K, dtype=np.float32)
    V = np.asarray(V, dtype=np.float32)

    multi_head = Q.ndim == 3
    if multi_head:
        num_heads, seq_len, d_k = Q.shape
        d_v = V.shape[-1]
        outputs = np.zeros((num_heads, seq_len, d_v), dtype=np.float32)
        for h in range(num_heads):
            outputs[h] = sdpa_f32(dev, Q[h], K[h], V[h],
                                  scale=scale, causal=causal)
        return outputs

    if Q.ndim != 2:
        raise ValueError(f"Q must be 2-D or 3-D, got ndim={Q.ndim}")

    seq_len, d_k = Q.shape
    d_v = V.shape[-1]

    if scale is None:
        scale = 1.0 / np.sqrt(d_k).item()

    # --- Step 1: scores = Q @ K^T  (shape [seq_len, seq_len]) ---
    K_T = np.ascontiguousarray(K.T)  # [d_k, seq_len]
    wbuf_K = prepare_weights_fp16(dev, K_T, d_k, seq_len)
    try:
        scores = matmul_f32(dev, Q, wbuf_K, seq_len)
    finally:
        dev.free(wbuf_K)

    # --- Step 2: scores *= scale ---
    scale_f16 = float(np.float16(scale))
    if scale_f16 != 1.0:
        scores = scalar_mul_f32(dev, scores, scale_f16)

    # --- Step 3: causal mask (CPU, tiny) ---
    if causal:
        mask = np.triu(np.full((seq_len, seq_len), -np.inf, dtype=np.float32), k=1)
        scores = scores + mask

    # --- Step 4: attn_weights = softmax(scores) ---
    attn_weights = softmax_npu_f32(dev, scores, axis=-1)

    # --- Step 5: output = attn_weights @ V  (shape [seq_len, d_v]) ---
    wbuf_V = prepare_weights_fp16(dev, V, seq_len, d_v)
    try:
        output = matmul_f32(dev, attn_weights, wbuf_V, d_v)
    finally:
        dev.free(wbuf_V)

    return output
