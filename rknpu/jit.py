# SPDX-License-Identifier: GPL-3.0-or-later
"""JIT execution plan infrastructure for the RK3588 NPU.

Mirrors tinygrad's ``Runner`` / ``ExecItem`` / ``CapturedJit`` pattern:
build a static execution plan once, then replay it with minimal Python
overhead per forward pass.

Classes
-------
Runner
    Abstract base for a single executable step.
CPURunner
    Wraps a compiled C kernel (:class:`compiler.ClangProgram`).
NPURunner
    Pre-bakes NPU register commands for a specific (MatmulContext, weight)
    pair, eliminating per-call ``gen_matmul_fp16`` and ``fill_task``.
ExecItem
    Pairs a Runner with its buffer references.
CapturedJit
    An ordered list of ExecItems that replays a full forward pass.
"""
import ctypes

import numpy as np

from .compiler import (
    KERNEL_SCATTER_F32_TO_FP16,
    KERNEL_GATHER_F32,
)
from .compute import (
    align_up,
)
from .layout import weight_index_fp16
from .regcmd import (
    REGCMD_COUNT, gen_matmul_fp16, pad_m,
    NPU_MAX_N_PER_SUBMIT, patch_pc_chain,
)


# ---------------------------------------------------------------------------
# Runner base
# ---------------------------------------------------------------------------

class Runner:
    """Abstract base for a single executable step."""

    def __init__(self, display_name: str):
        self.display_name = display_name

    def __call__(self, var_vals: dict):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# CPURunner
# ---------------------------------------------------------------------------

class CPURunner(Runner):
    """Wraps a ClangProgram with a fixed set of buffer pointers + scalars.

    Parameters
    ----------
    display_name : str
    fn : callable
        The compiled C function (a :class:`ClangProgram` instance).
    fixed_args : tuple
        Arguments that do not change between calls (buffer pointers, dims).
    var_keys : list[str]
        Names of var_vals entries to append as extra int args at call time.
    """

    def __init__(self, display_name, fn, fixed_args, var_keys=None):
        super().__init__(display_name)
        self.fn = fn
        self.fixed_args = fixed_args
        self.var_keys = var_keys or []

    def __call__(self, var_vals: dict):
        if self.var_keys:
            extra = tuple(var_vals[k] for k in self.var_keys)
            self.fn(*self.fixed_args, *extra)
        else:
            self.fn(*self.fixed_args)


# ---------------------------------------------------------------------------
# NPURunner
# ---------------------------------------------------------------------------

class NPURunner(Runner):
    """Pre-baked NPU matmul: skip gen_matmul_fp16 / fill_task per call.

    At init time, pre-computes regcmd bytes and task struct for every
    N-tile segment.  At call time, writes the pre-computed bytes into
    the DMA buffers, syncs, submits, and gathers.

    For the llama2 forward pass (M=1), there is typically a single segment
    per matmul (N <= 8192 for most layers).

    Parameters
    ----------
    display_name : str
    ctx : MatmulContext
        Pre-allocated matmul context (owns DMA buffers).
    weights_buf : Buffer
        Pre-packed FP16 weight buffer.
    input_array : numpy float32 array
        The source array that will be scattered into the input buffer.
        Must be a view into a persistent buffer (not a temporary).
    output_array : numpy float32 array
        The destination array for gathered results.
    """

    def __init__(self, display_name, ctx, weights_buf, input_array, output_array):
        super().__init__(display_name)
        self.ctx = ctx
        self.dev = ctx.dev
        self.weights_buf = weights_buf
        self.input_array = input_array
        self.output_array = output_array

        K = ctx.K
        N = ctx.N
        K_aligned = ctx.K_aligned
        M = input_array.shape[0]
        Mp = pad_m(M)
        REGCMD_BYTES = REGCMD_COUNT * 8

        # Pre-compute scatter indices (FP32 -> FP16 tiled)
        self._scatter_idx = ctx._scatter_idx(M).copy()
        self._scatter_count = M * K
        self._inp_count = Mp * K_aligned

        # Pre-compute all regcmd blobs concatenated + per-segment metadata
        n_segs = ctx.n_tiles
        all_regcmd = np.zeros(REGCMD_COUNT * n_segs, dtype=np.uint64)

        self._segments = []
        output_byte_offset = 0
        for i, n_off in enumerate(range(0, N, NPU_MAX_N_PER_SUBMIT)):
            N_this = min(N - n_off, NPU_MAX_N_PER_SUBMIT)
            N_this_aligned = align_up(N_this, 16)

            ops_slice = all_regcmd[i * REGCMD_COUNT : (i + 1) * REGCMD_COUNT]
            w_off = int(weight_index_fp16(K_aligned, n_off + 1, 1)) * 2
            gen_matmul_fp16(
                ops_slice, M, K_aligned, N_this_aligned,
                ctx.input_buf.dma_addr,
                weights_buf.dma_addr + w_off,
                ctx.output_buf.dma_addr + output_byte_offset,
            )

            gather_idx = ctx._gather_idx(M, N_this, N_this_aligned).copy()

            self._segments.append({
                "n_off": n_off,
                "N_this": N_this,
                "N_this_aligned": N_this_aligned,
                "gather_idx": gather_idx,
                "output_elem_offset": output_byte_offset // 4,
            })
            output_byte_offset += Mp * N_this_aligned * 4

        # Patch PC chain links between consecutive regcmd blobs.
        for i in range(n_segs - 1):
            ops_i = all_regcmd[i * REGCMD_COUNT : (i + 1) * REGCMD_COUNT]
            next_addr = ctx.regcmd_buf.dma_addr + (i + 1) * REGCMD_BYTES
            patch_pc_chain(ops_i, next_addr)

        self._all_regcmd_bytes = all_regcmd.tobytes()
        self._total_output_elems = output_byte_offset // 4
        self._total_output_bytes = output_byte_offset

        # Pre-compute all task struct bytes (one per segment)
        regcmd_dma_addrs = [
            ctx.regcmd_buf.dma_addr + i * REGCMD_BYTES
            for i in range(n_segs)
        ]
        self._all_task_bytes = b"".join(
            self._make_task_bytes(ctx, addr) for addr in regcmd_dma_addrs
        )
        self._n_segments = n_segs

        self._M = M
        self._Mp = Mp

        # Prepare ctypes pointers for scatter/gather kernels
        self._scatter_idx_ptr = self._scatter_idx.ctypes.data_as(
            ctypes.POINTER(ctypes.c_int64))

    @staticmethod
    def _make_task_bytes(ctx, regcmd_addr=None):
        from .device import RknpuTask
        from .regcmd import REGCFG_AMOUNT, TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR
        t = RknpuTask()
        t.enable_mask = TASK_ENABLE_MASK
        t.int_mask = TASK_INT_MASK
        t.int_clear = TASK_INT_CLEAR
        t.regcfg_amount = REGCFG_AMOUNT
        t.regcmd_addr = regcmd_addr if regcmd_addr is not None else ctx.regcmd_buf.dma_addr
        return bytes(t)

    def __call__(self, var_vals: dict):
        dev = self.dev
        ctx = self.ctx
        M = self._M
        inp_buf = ctx.input_buf
        out_buf = ctx.output_buf

        # Scatter: FP32 input -> FP16 tiled in DMA buffer (C compiled)
        inp_np = inp_buf.as_np(np.uint16, count=self._inp_count)
        src = self.input_array
        KERNEL_SCATTER_F32_TO_FP16(
            inp_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            self._inp_count,
            src.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._scatter_idx_ptr,
            self._scatter_count,
        )
        dev.sync_to_device(inp_buf)

        # Write all regcmd + task bytes at once
        ctx.regcmd_buf.write_bytes(self._all_regcmd_bytes)
        ctx.task_buf.write_bytes(self._all_task_bytes)
        dev.sync_to_device(ctx.regcmd_buf)
        dev.sync_to_device(ctx.task_buf)

        # Zero all output regions, single sync
        out_buf.zero(self._total_output_bytes)
        dev.sync_to_device(out_buf)

        # Single chained submit
        dev.submit(ctx.task_buf, 0x1, num_tasks=self._n_segments)

        # Single sync back
        dev.sync_from_device(out_buf)

        # Gather all tiles (loop still needed, but pure CPU work)
        out = self.output_array
        all_out = out_buf.as_np(np.float32, count=self._total_output_elems)
        for seg in self._segments:
            gather_idx = seg["gather_idx"]
            n_off = seg["n_off"]
            N_this = seg["N_this"]
            elem_offset = seg["output_elem_offset"]

            dst_slice = out[:, n_off:n_off + N_this]
            KERNEL_GATHER_F32(
                dst_slice.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                all_out[elem_offset:].ctypes.data_as(
                    ctypes.POINTER(ctypes.c_float)),
                gather_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                M * N_this,
            )


# ---------------------------------------------------------------------------
# ExecItem
# ---------------------------------------------------------------------------

class ExecItem:
    """Pairs a Runner with its invocation context."""

    def __init__(self, runner: Runner):
        self.runner = runner

    def run(self, var_vals: dict):
        self.runner(var_vals)


# ---------------------------------------------------------------------------
# CapturedJit
# ---------------------------------------------------------------------------

class CapturedJit:
    """An ordered list of ExecItems that replays a full forward pass.

    Parameters
    ----------
    jit_cache : list[ExecItem]
        The execution plan.
    output_ref : numpy array
        Reference to the output buffer (e.g. logits).
    """

    def __init__(self, jit_cache: list, output_ref):
        self.jit_cache = jit_cache
        self.output_ref = output_ref

    def __call__(self, **var_vals):
        for item in self.jit_cache:
            item.run(var_vals)
        return self.output_ref
