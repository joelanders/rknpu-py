# SPDX-License-Identifier: GPL-3.0-or-later
"""ONNX graph → NPU execution compiler for the RK3588.

Walks an ONNX graph topologically, maps operations to NPU register command
generators or CPU (numpy) fallbacks, and keeps intermediate tensors in FP16
tiled NPU format between consecutive NPU ops to avoid scatter/gather overhead.

Usage::

    from rknpu import Device
    from rknpu.graph import CompiledGraph

    with Device() as dev:
        graph = CompiledGraph(dev, "model.onnx")
        result = graph.run(input=np.random.randn(1, 1024, 768).astype(np.float32))
        graph.free()
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import onnx
from onnx import numpy_helper

from .device import Device, Buffer, RknpuTask, MEM_DEFAULT, MEM_TASK
from .regcmd import (
    REGCMD_COUNT, REGCFG_AMOUNT,
    REGCMD_COUNT_EW, REGCFG_AMOUNT_EW,
    REGCMD_COUNT_LUT_UPLOAD, TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR,
    TASK_EW_ENABLE_MASK, TASK_EW_INT_MASK, TASK_EW_INT_CLEAR,
    gen_matmul_fp16,
    gen_ew_op, gen_bs_mul,
    gen_lut_upload, gen_lut_execute,
    pad_m,
    npuop, OP_REG_PC, OP_REG_CNA, OP_REG_DPU,
    PC_BASE_ADDRESS, PC_REGISTER_AMOUNTS,
    CNA_FEATURE_DATA_ADDR, DPU_DST_BASE_ADD,
)
from .compute import (
    align_up, prepare_weights_fp16, TASK_SIZE, fill_tasks,
    fill_ew_task, fill_lut_upload_task,
)
from .tiling import MTilingStrategy, apply_pc_chaining
from .liveness import LivenessAnalysis
from .lut_tables import SIGMOID_LE_TABLE, SIGMOID_LO_TABLE

# ---------------------------------------------------------------------------
# Tensor state tracking
# ---------------------------------------------------------------------------

class TensorState(Enum):
    CPU = 1    # numpy array
    NPU = 2   # DMA buffer in FP16 tiled format [C/8, H, 1, 8]


@dataclass
class TensorInfo:
    """Tracks one named tensor flowing through the graph."""
    name: str
    shape: tuple             # full N-D logical shape
    state: TensorState = TensorState.CPU
    cpu_data: np.ndarray | None = None
    npu_buf: Buffer | None = None
    # NPU layout params when state == NPU: (C_aligned, Mp)
    npu_C: int = 0
    npu_Mp: int = 0
    consumers_remaining: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

C2 = 8  # FP16 channel group size

REGCMD_BYTES = REGCMD_COUNT * 8
REGCMD_EW_BYTES = align_up(REGCMD_COUNT_EW * 8, 16)
REGCMD_EW_STRIDE_U64 = REGCMD_EW_BYTES // 8
REGCMD_LUT_UPLOAD_BYTES = REGCMD_COUNT_LUT_UPLOAD * 8


class _BufferPool:
    """Reusable DMA buffer pool to eliminate per-run alloc/free overhead."""

    __slots__ = ('_dev', '_pools', '_all')

    def __init__(self, dev):
        self._dev = dev
        self._pools = {}   # (size_key, flags) -> [buf, ...]
        self._all = []     # all buffers ever allocated (for final free)

    def get(self, size, flags=MEM_DEFAULT):
        key = (align_up(size, 4096), flags)
        pool = self._pools.get(key)
        if pool:
            return pool.pop()
        buf = self._dev.alloc(key[0], flags)
        self._all.append(buf)
        return buf

    def put(self, buf, flags=MEM_DEFAULT):
        key = (align_up(buf.size, 4096), flags)
        pool = self._pools.get(key)
        if pool is None:
            pool = []
            self._pools[key] = pool
        pool.append(buf)

    def free_all(self):
        for buf in self._all:
            try:
                self._dev.free(buf)
            except Exception:
                pass
        self._all.clear()
        self._pools.clear()


@dataclass
class _BatchTask:
    """One task within a batched submit."""
    regcmd_dma: int
    regcfg_amount: int
    regcmd_count: int
    enable_mask: int
    int_mask: int
    int_clear: int
    regcmd_buf: Buffer
    regcmd_offset: int


class SubmitBatch:
    """Accumulates NPU tasks across operations for a single submit.

    Cross-type PC chaining (CNA+DPU ↔ EW) is handled uniformly: the PC
    tail at ``ops[regcfg_amount]`` is the same for all task types.

    **WDMA/RDMA hazard — EW → EW with shared buffers:**

    PC chaining two EW (DPU+DPU_RDMA) tasks where the first task's WDMA
    writes to a buffer that the second task's RDMA reads from causes
    sporadic data corruption (typically 2-4 values per run).  The DPU's
    WDMA write buffer is not guaranteed to be flushed to DRAM before the
    next task's RDMA reads from the same address.  CNA+DPU → EW chains
    do NOT have this problem because the CNA pipeline provides enough
    latency for the preceding WDMA to commit.

    Confirmed experimentally: inserting a CNA+DPU noop or an EW noop
    barrier between the two EW tasks does NOT fix the issue — the WDMA
    and RDMA engines have no coherency between them.

    Safe chains:   CNA+DPU → EW,  CNA+DPU → CNA+DPU,  LUT_upload → EW
    Unsafe chains: EW → EW when the second reads a buffer the first wrote

    In practice this means callers must not enqueue two consecutive
    ``add_ew()`` tasks that share an intermediate buffer without a
    ``flush()`` in between.  (See also ``linear_npu_f32`` in compute.py
    which submits EW add tasks individually for the same reason.)
    """

    __slots__ = ('_dev', '_pool', '_tasks', '_bufs_to_sync',
                 '_bufs_to_free', '_bufs_to_free_task')

    def __init__(self, dev, pool):
        self._dev = dev
        self._pool = pool
        self._tasks: list[_BatchTask] = []
        self._bufs_to_sync: list[Buffer] = []
        self._bufs_to_free: list[Buffer] = []
        self._bufs_to_free_task: list[Buffer] = []

    def add_cna_dpu(self, regcmd_buf, offset=0, count=1):
        """Add *count* CNA+DPU tasks (e.g. matmul M-tiles)."""
        for i in range(count):
            off = offset + i * REGCMD_BYTES
            self._tasks.append(_BatchTask(
                regcmd_dma=regcmd_buf.dma_addr + off,
                regcfg_amount=REGCFG_AMOUNT,
                regcmd_count=REGCMD_COUNT,
                enable_mask=TASK_ENABLE_MASK,
                int_mask=TASK_INT_MASK,
                int_clear=TASK_INT_CLEAR,
                regcmd_buf=regcmd_buf,
                regcmd_offset=off,
            ))

    def add_ew(self, regcmd_buf, offset=0):
        """Add one DPU+RDMA elementwise task."""
        self._tasks.append(_BatchTask(
            regcmd_dma=regcmd_buf.dma_addr + offset,
            regcfg_amount=REGCFG_AMOUNT_EW,
            regcmd_count=REGCMD_COUNT_EW,
            enable_mask=TASK_EW_ENABLE_MASK,
            int_mask=TASK_EW_INT_MASK,
            int_clear=TASK_EW_INT_CLEAR,
            regcmd_buf=regcmd_buf,
            regcmd_offset=offset,
        ))

    def needs_sync(self, buf):
        """Register *buf* for ``sync_to_device`` at flush time."""
        self._bufs_to_sync.append(buf)

    def defer_free(self, buf, task=False):
        """Return *buf* to pool after the next flush.

        Must not be freed before flush because the batch still needs
        the buffer's DMA memory for hardware submission.
        """
        if task:
            self._bufs_to_free_task.append(buf)
        else:
            self._bufs_to_free.append(buf)

    def flush(self):
        """Patch PC chains, fill task structs, sync, submit."""
        if not self._tasks:
            return
        n = len(self._tasks)

        # 1. Patch cross-task PC chains
        for i in range(n - 1):
            cur = self._tasks[i]
            nxt = self._tasks[i + 1]
            ops = np.frombuffer(cur.regcmd_buf._mmap, dtype=np.uint64,
                                count=cur.regcmd_count,
                                offset=cur.regcmd_offset)
            ops[cur.regcfg_amount] = npuop(
                OP_REG_PC, nxt.regcmd_dma & 0xFFFFFFFF, PC_BASE_ADDRESS)
            # Kernel formula: (regcfg_amount + 4 + scale-1) // scale - 1
            # with scale=2.  Handles odd regcmd counts (EW has 73 cmds).
            pc_amt = (nxt.regcfg_amount + 4 + 1) // 2 - 1
            ops[cur.regcfg_amount + 1] = npuop(
                OP_REG_PC, pc_amt, PC_REGISTER_AMOUNTS)

        # 2. Fill task structs into a single task buffer
        task_buf = self._pool.get(n * TASK_SIZE, MEM_TASK)
        for i, bt in enumerate(self._tasks):
            t = RknpuTask()
            t.enable_mask = bt.enable_mask
            t.int_mask = bt.int_mask
            t.int_clear = bt.int_clear
            t.regcfg_amount = bt.regcfg_amount
            t.regcmd_addr = bt.regcmd_dma
            task_buf.write_bytes(bytes(t), offset=i * TASK_SIZE)

        # 3. Sync all registered buffers (deduplicated)
        synced = set()
        for buf in self._bufs_to_sync:
            bid = id(buf)
            if bid not in synced:
                self._dev.sync_to_device(buf)
                synced.add(bid)
        self._dev.sync_to_device(task_buf)

        # 4. Single submit
        self._dev.submit(task_buf, 0x1, num_tasks=n)

        self._pool.put(task_buf, MEM_TASK)
        for buf in self._bufs_to_free:
            self._pool.put(buf)
        for buf in self._bufs_to_free_task:
            self._pool.put(buf, MEM_TASK)
        self._tasks.clear()
        self._bufs_to_sync.clear()
        self._bufs_to_free.clear()
        self._bufs_to_free_task.clear()


def _as_2d(shape):
    """Flatten N-D shape to (M, N) for NPU ops.

    Collapses all dimensions except the last into M.
    """
    if len(shape) == 0:
        return (1, 1)
    if len(shape) == 1:
        return (1, shape[0])
    return (int(np.prod(shape[:-1])), shape[-1])


def _scatter_to_npu(dev, data_f32, M, C, C_aligned, Mp, pool=None):
    """Scatter row-major [M, C] FP32 to NPU tiled [C_aligned/8, Mp, 1, 8] FP16.

    Returns a DMA Buffer.
    """
    buf_size = Mp * C_aligned * 2
    buf = pool.get(buf_size) if pool else dev.alloc(buf_size)
    n_surf = C_aligned // C2
    # Pad to [Mp, C_aligned], reshape to surfaces, transpose to tiled layout
    padded = np.zeros((Mp, C_aligned), dtype=np.float16)
    padded[:M, :C] = data_f32[:M, :C].astype(np.float16)
    tiled = padded.reshape(Mp, n_surf, C2).transpose(1, 0, 2)
    fp16 = buf.as_np(np.float16, count=Mp * C_aligned)
    fp16[:] = tiled.ravel()
    dev.sync_to_device(buf)
    return buf


def _gather_from_npu(dev, buf, M, C, C_aligned, Mp):
    """Gather NPU tiled [C_aligned/8, Mp, 1, 8] FP16 to row-major [M, C] FP32."""
    dev.sync_from_device(buf)
    fp16 = buf.as_np(np.float16, count=Mp * C_aligned)
    n_surf = C_aligned // C2
    # Tiled layout [n_surf, Mp, C2] → transpose to [Mp, n_surf, C2] → flat
    flat = fp16.reshape(n_surf, Mp, C2).transpose(1, 0, 2).reshape(Mp, C_aligned)
    return flat[:M, :C].astype(np.float32)


def _scatter_bias(dev, bias_f32, N, N_aligned, Mp, pool=None):
    """Scatter bias [N] into tiled broadcast format [N_aligned/8, Mp, 1, 8] FP16."""
    buf_size = Mp * N_aligned * 2
    buf = pool.get(buf_size) if pool else dev.alloc(buf_size)
    n_surf = N_aligned // C2
    # Broadcast bias across all Mp rows, then tile
    padded = np.zeros((Mp, N_aligned), dtype=np.float16)
    padded[:, :N] = bias_f32[:N].astype(np.float16)
    tiled = padded.reshape(Mp, n_surf, C2).transpose(1, 0, 2)
    fp16 = buf.as_np(np.float16, count=Mp * N_aligned)
    fp16[:] = tiled.ravel()
    dev.sync_to_device(buf)
    return buf


def _scatter_to_npu_offset(buf, byte_offset, data_f32, M, C, C_aligned, Mp):
    """Scatter row-major [M, C] FP32 into NPU FP16 tiled layout at buf+offset."""
    n_elems = Mp * C_aligned
    n_surf = C_aligned // C2
    fp16 = np.frombuffer(buf._mmap, dtype=np.float16,
                         count=n_elems, offset=byte_offset)
    padded = np.zeros((Mp, C_aligned), dtype=np.float16)
    padded[:M, :C] = data_f32[:M, :C].astype(np.float16)
    fp16[:] = padded.reshape(Mp, n_surf, C2).transpose(1, 0, 2).ravel()


def _gather_from_npu_offset(buf, byte_offset, M, C, C_aligned, Mp):
    """Gather NPU FP16 tiled layout at buf+offset to row-major [M, C] FP32."""
    n_elems = Mp * C_aligned
    n_surf = C_aligned // C2
    fp16 = np.frombuffer(buf._mmap, dtype=np.float16,
                         count=n_elems, offset=byte_offset)
    flat = fp16.reshape(n_surf, Mp, C2).transpose(1, 0, 2).reshape(Mp, C_aligned)
    return flat[:M, :C].astype(np.float32)


# ---------------------------------------------------------------------------
# NPU op execution
# ---------------------------------------------------------------------------

def _exec_matmul(dev, tensors, node, init_map, weight_bufs=None,
                 dyn_weight_cache=None, pool=None, batch=None):
    """Execute MatMul on NPU (initializer weights) or CPU (dynamic×dynamic).

    For initializer weights: flattens N-D input to 2D, runs NPU matmul with
    stride-overridden tiles writing directly into a full output buffer.

    For dynamic×dynamic (e.g., attention QK^T): batched NPU matmul with
    runtime weight packing and caching (always immediate submit).
    """
    inp_name, weight_name = node.input[0], node.input[1]
    out_name = node.output[0]

    inp_info = tensors[inp_name]

    # --- Dynamic × dynamic MatMul: batched NPU path ---
    if weight_name not in init_map:
        a = _ensure_cpu(dev, inp_info)
        b = _ensure_cpu(dev, tensors[weight_name])

        a_shape, b_shape = a.shape, b.shape
        inner_M, inner_K = a_shape[-2], a_shape[-1]
        inner_N = b_shape[-1]
        batch_shape = np.broadcast_shapes(a_shape[:-2], b_shape[:-2])
        n_batch = int(np.prod(batch_shape)) if batch_shape else 1

        a_bc = np.broadcast_to(a, batch_shape + (inner_M, inner_K)).reshape(
            n_batch, inner_M, inner_K)
        b_bc = np.broadcast_to(b, batch_shape + (inner_K, inner_N)).reshape(
            n_batch, inner_K, inner_N)

        # Check cache for packed weights (keyed by tensor name)
        cache_key = weight_name
        if dyn_weight_cache is not None and cache_key in dyn_weight_cache:
            wbufs = dyn_weight_cache[cache_key]
        else:
            wbufs = []
            for i in range(n_batch):
                wbuf = prepare_weights_fp16(dev, b_bc[i], inner_K, inner_N)
                wbufs.append(wbuf)
            if dyn_weight_cache is not None:
                dyn_weight_cache[cache_key] = wbufs

        K_aligned = align_up(inner_K, 32)
        N_aligned = align_up(inner_N, 16)
        Mp = pad_m(inner_M)

        _alloc = pool.get if pool else dev.alloc
        inp_tile_bytes = Mp * K_aligned * 2
        out_tile_bytes = Mp * N_aligned * 2
        all_inp = _alloc(n_batch * inp_tile_bytes)
        all_out = _alloc(n_batch * out_tile_bytes)
        regcmd_buf = _alloc(n_batch * REGCMD_BYTES)
        task_buf = _alloc(n_batch * TASK_SIZE, MEM_TASK)

        for i in range(n_batch):
            _scatter_to_npu_offset(all_inp, i * inp_tile_bytes,
                                   a_bc[i], inner_M, inner_K, K_aligned, Mp)
            ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT, offset=i * REGCMD_BYTES)
            gen_matmul_fp16(ops, inner_M, K_aligned, N_aligned,
                            all_inp.dma_addr + i * inp_tile_bytes,
                            wbufs[i].dma_addr,
                            all_out.dma_addr + i * out_tile_bytes,
                            fp16_output=True)

        all_regcmd = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                    count=REGCMD_COUNT * n_batch)
        apply_pc_chaining(regcmd_buf, all_regcmd, n_batch)

        fill_tasks(task_buf, [regcmd_buf.dma_addr + i * REGCMD_BYTES
                              for i in range(n_batch)])
        all_out.zero(n_batch * out_tile_bytes)
        dev.sync_to_device(all_inp)
        dev.sync_to_device(all_out)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1, num_tasks=n_batch)

        dev.sync_from_device(all_out)
        result = np.zeros(batch_shape + (inner_M, inner_N), dtype=np.float32)
        flat_result = result.reshape(n_batch, inner_M, inner_N)
        for i in range(n_batch):
            flat_result[i] = _gather_from_npu_offset(
                all_out, i * out_tile_bytes,
                inner_M, inner_N, N_aligned, Mp)

        _free = (lambda b, f=MEM_DEFAULT: pool.put(b, f)) if pool else dev.free
        _free(all_inp)
        _free(all_out)
        _free(regcmd_buf)
        _free(task_buf, MEM_TASK)

        tensors[out_name] = TensorInfo(
            name=out_name, shape=result.shape,
            state=TensorState.CPU, cpu_data=result)
        return

    # --- Initializer weight MatMul: NPU path ---
    nd_shape = inp_info.shape
    M, K = _as_2d(nd_shape)
    Mp = pad_m(M)

    W = init_map[weight_name].astype(np.float32)
    N = W.shape[1]
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)

    wbuf = (weight_bufs[weight_name]
            if weight_bufs and weight_name in weight_bufs
            else prepare_weights_fp16(dev, W, K, N))

    # Prepare input: use NPU-resident buffer directly or scatter from CPU
    npu_direct = (inp_info.state == TensorState.NPU
                  and inp_info.npu_C == K_aligned
                  and inp_info.npu_Mp == Mp)

    _alloc = pool.get if pool else dev.alloc
    _free = (lambda b, f=MEM_DEFAULT: pool.put(b, f)) if pool else dev.free

    if npu_direct:
        inp_buf = inp_info.npu_buf
    else:
        # Ensure input on CPU, scatter full [M, K] into one NPU buffer
        if inp_info.state == TensorState.NPU:
            M2, K2 = _as_2d(inp_info.shape)
            inp_info.cpu_data = _gather_from_npu(
                dev, inp_info.npu_buf, M2, K2,
                inp_info.npu_C, inp_info.npu_Mp,
            ).reshape(inp_info.shape)
            inp_info.state = TensorState.CPU
        inp_cpu = inp_info.cpu_data.reshape(M, K)
        inp_buf = _scatter_to_npu(dev, inp_cpu, M, K, K_aligned, Mp,
                                   pool=pool)

    # M-tiling with full tiles + DMA patching
    strategy = MTilingStrategy(M, K_aligned, Mp)
    M_tile = strategy.tile_size
    n_tiles = strategy.n_tiles

    # Full output buffer — tiles write directly here via stride override
    out_buf = _alloc(Mp * N_aligned * 2)
    out_buf.zero(Mp * N_aligned * 2)

    # Stride overrides: tile DMA addresses are offsets within full buffers
    cna_surf = 4 * (Mp // 4 - 1)   # CNA input surface stride for full M
    dst_stride = Mp                  # DPU output surface stride for full M

    # Full tiles with DMA patching: generate tile0 template, copy and patch for tiles 1+
    regcmd_buf = _alloc(n_tiles * REGCMD_BYTES)

    # Tile 0: generate full 112-cmd task
    M_this_0 = min(M, M_tile)
    ops0 = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                         count=REGCMD_COUNT, offset=0)
    gen_matmul_fp16(
        ops0, M_this_0, K_aligned, N_aligned,
        inp_buf.dma_addr, wbuf.dma_addr, out_buf.dma_addr,
        fp16_output=True,
        cna_surf_stride=cna_surf,
        dst_surf_stride=dst_stride,
    )

    # Tiles 1+: copy tile0 and patch only DMA addresses
    for t_idx in range(1, n_tiles):
        # PC-chained tiles must all be M_tile rows, so the last tile is
        # shifted back to end at Mp; the overlapping rows are recomputed
        # with identical results.
        m_off = min(t_idx * M_tile, Mp - M_tile)
        tile_offset = t_idx * REGCMD_BYTES

        # Copy tile0 template
        ops_tile = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                 count=REGCMD_COUNT, offset=tile_offset)
        ops_tile[:] = ops0

        # Patch DMA addresses (only 2 registers!)
        tile_inp_dma = inp_buf.dma_addr + m_off * C2 * 2
        tile_out_dma = out_buf.dma_addr + m_off * C2 * 2
        ops_tile[25] = npuop(OP_REG_CNA, tile_inp_dma & 0xFFFFFFFF, CNA_FEATURE_DATA_ADDR)
        ops_tile[61] = npuop(OP_REG_DPU, tile_out_dma & 0xFFFFFFFF, DPU_DST_BASE_ADD)

    # PC chain between tiles
    all_regcmd = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT * n_tiles)
    strategy.apply_chaining(regcmd_buf, all_regcmd)

    if batch is not None:
        batch.needs_sync(inp_buf)
        batch.needs_sync(out_buf)
        batch.needs_sync(regcmd_buf)
        batch.add_cna_dpu(regcmd_buf, offset=0, count=n_tiles)
        batch.defer_free(regcmd_buf)
        if not npu_direct:
            batch.defer_free(inp_buf)
    else:
        task_buf = _alloc(n_tiles * TASK_SIZE, MEM_TASK)
        fill_tasks(task_buf, [regcmd_buf.dma_addr + t_idx * REGCMD_BYTES
                              for t_idx in range(n_tiles)])
        dev.sync_to_device(inp_buf)
        dev.sync_to_device(out_buf)
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1, num_tasks=n_tiles)
        _free(task_buf, MEM_TASK)
        _free(regcmd_buf)
        if not npu_direct:
            _free(inp_buf)

    if not (weight_bufs and weight_name in weight_bufs):
        if batch is not None:
            batch.defer_free(wbuf)
        else:
            _free(wbuf)

    # Output shape: batch dims from input, last dim = N
    out_shape = (*nd_shape[:-1], N)
    tensors[out_name] = TensorInfo(
        name=out_name, shape=out_shape,
        state=TensorState.NPU, npu_buf=out_buf,
        npu_C=N_aligned, npu_Mp=Mp,
    )


def _exec_add(dev, tensors, node, init_map, bias_bufs=None, pool=None,
              batch=None):
    """Execute Add on NPU: element-wise or broadcast bias."""
    a_name, b_name = node.input[0], node.input[1]
    out_name = node.output[0]

    a_info = tensors[a_name]
    nd_shape = a_info.shape
    M, N = _as_2d(nd_shape)
    Mp = pad_m(M)
    N_aligned = align_up(N, 16)

    # Ensure A is in NPU format (flatten to 2D for scatter)
    if a_info.state == TensorState.CPU:
        a_cpu_2d = a_info.cpu_data.reshape(M, N)
        a_info.npu_buf = _scatter_to_npu(dev, a_cpu_2d, M, N, N_aligned, Mp,
                                          pool=pool)
        a_info.npu_C = N_aligned
        a_info.npu_Mp = Mp
        a_info.state = TensorState.NPU

    # Determine B — check pre-scattered bias cache first
    cached_bias = False
    if bias_bufs and b_name in bias_bufs:
        bias_buf = bias_bufs[b_name]
        cached_bias = True
        is_bias = True
        is_same_shape = False
    else:
        if b_name in init_map:
            b_data = init_map[b_name].astype(np.float32)
        else:
            b_info = tensors[b_name]
            if b_info.state == TensorState.CPU:
                b_data = b_info.cpu_data
            else:
                b_data = None  # same-shape NPU tensor

        is_bias = (b_data is not None and b_data.ndim == 1
                   and b_data.shape[0] == N)
        is_same_shape = (b_data is not None and b_data.size > 1
                         and _as_2d(b_data.shape) == (M, N))

        if is_bias:
            bias_buf = _scatter_bias(dev, b_data, N, N_aligned, Mp, pool=pool)
        elif is_same_shape:
            bias_buf = _scatter_to_npu(dev, b_data.reshape(M, N), M, N,
                                       N_aligned, Mp, pool=pool)
        elif b_data is None:
            b_info_npu = tensors[b_name]
            if b_info_npu.state != TensorState.NPU:
                raise ValueError(
                    f"Expected {b_name} in NPU format for ew add")
            bias_buf = b_info_npu.npu_buf
        else:
            raise ValueError(
                f"Unsupported Add shapes: A={a_info.shape}, B={b_data.shape}")

    _alloc = pool.get if pool else dev.alloc
    _free = (lambda b, f=MEM_DEFAULT: pool.put(b, f)) if pool else dev.free
    out_buf = _alloc(Mp * N_aligned * 2)
    out_fp16 = out_buf.as_np(np.float16, count=Mp * N_aligned)
    out_fp16[:] = 0

    surf_stride = Mp * 1 * C2 * 2

    regcmd_buf = _alloc(REGCMD_EW_BYTES)

    ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
    gen_ew_op(
        ops, 'add',
        cube_w=0, cube_h=Mp - 1, cube_c=N_aligned - 1,
        src_a_dma=a_info.npu_buf.dma_addr,
        src_b_dma=bias_buf.dma_addr,
        dst_dma=out_buf.dma_addr,
        surf_stride=surf_stride,
    )

    if batch is not None:
        batch.needs_sync(out_buf)
        batch.needs_sync(regcmd_buf)
        batch.add_ew(regcmd_buf)
        batch.defer_free(regcmd_buf)
        if not cached_bias and (is_bias or is_same_shape):
            batch.defer_free(bias_buf)
    else:
        dev.sync_to_device(out_buf)
        dev.sync_to_device(regcmd_buf)
        task_buf = _alloc(TASK_SIZE, MEM_TASK)
        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)
        _free(regcmd_buf)
        _free(task_buf, MEM_TASK)
        if not cached_bias and (is_bias or is_same_shape):
            _free(bias_buf)

    tensors[out_name] = TensorInfo(
        name=out_name, shape=nd_shape,
        state=TensorState.NPU, npu_buf=out_buf,
        npu_C=N_aligned, npu_Mp=Mp,
    )


def _exec_mul_scalar(dev, tensors, node, init_map, pool=None, batch=None):
    """Execute Mul by scalar on NPU via BS mul."""
    a_name, b_name = node.input[0], node.input[1]
    out_name = node.output[0]

    # Figure out which input is scalar
    if b_name in init_map and init_map[b_name].size == 1:
        tensor_name, scalar_val = a_name, float(init_map[b_name].flat[0])
    elif a_name in init_map and init_map[a_name].size == 1:
        tensor_name, scalar_val = b_name, float(init_map[a_name].flat[0])
    else:
        return None  # not a scalar mul

    info = tensors[tensor_name]
    nd_shape = info.shape
    M, N = _as_2d(nd_shape)
    Mp = pad_m(M)
    N_aligned = align_up(N, 16)

    # Ensure input is in NPU format (flatten to 2D for scatter)
    if info.state == TensorState.CPU:
        cpu_2d = info.cpu_data.reshape(M, N)
        info.npu_buf = _scatter_to_npu(dev, cpu_2d, M, N, N_aligned, Mp,
                                        pool=pool)
        info.npu_C = N_aligned
        info.npu_Mp = Mp
        info.state = TensorState.NPU

    _alloc = pool.get if pool else dev.alloc
    _free = (lambda b, f=MEM_DEFAULT: pool.put(b, f)) if pool else dev.free
    out_buf = _alloc(Mp * N_aligned * 2)
    out_fp16 = out_buf.as_np(np.float16, count=Mp * N_aligned)
    out_fp16[:] = 0

    surf_stride = Mp * 1 * C2 * 2

    regcmd_buf = _alloc(REGCMD_EW_BYTES)

    ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
    scalar_fp16 = int(np.float16(scalar_val).view(np.uint16))
    gen_bs_mul(
        ops,
        cube_w=0, cube_h=Mp - 1, cube_c=N_aligned - 1,
        src_dma=info.npu_buf.dma_addr,
        dst_dma=out_buf.dma_addr,
        surf_stride=surf_stride,
        scalar_fp16=scalar_fp16,
    )

    if batch is not None:
        batch.needs_sync(out_buf)
        batch.needs_sync(regcmd_buf)
        batch.add_ew(regcmd_buf)
        batch.defer_free(regcmd_buf)
    else:
        dev.sync_to_device(out_buf)
        dev.sync_to_device(regcmd_buf)
        task_buf = _alloc(TASK_SIZE, MEM_TASK)
        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)
        _free(regcmd_buf)
        _free(task_buf, MEM_TASK)

    tensors[out_name] = TensorInfo(
        name=out_name, shape=nd_shape,
        state=TensorState.NPU, npu_buf=out_buf,
        npu_C=N_aligned, npu_Mp=Mp,
    )
    return True  # success


def _exec_ew_mul_npu(dev, tensors, node, init_map, pool=None, batch=None):
    """Execute element-wise Mul on NPU via DPU EW multiply.

    Both inputs must be same-shape runtime tensors (≤3D).
    Uses gen_ew_op('mul', ...) which maps to EW_CFG=0x108003C4.
    """
    a_name, b_name = node.input[0], node.input[1]
    out_name = node.output[0]

    a_info = tensors[a_name]
    nd_shape = a_info.shape
    M, N = _as_2d(nd_shape)
    Mp = pad_m(M)
    N_aligned = align_up(N, 16)

    # Ensure A is in NPU format
    if a_info.state == TensorState.CPU:
        a_cpu_2d = a_info.cpu_data.reshape(M, N)
        a_info.npu_buf = _scatter_to_npu(dev, a_cpu_2d, M, N, N_aligned, Mp,
                                          pool=pool)
        a_info.npu_C = N_aligned
        a_info.npu_Mp = Mp
        a_info.state = TensorState.NPU

    # Ensure B is in NPU format
    b_info = tensors[b_name]
    if b_info.state == TensorState.CPU:
        b_cpu_2d = b_info.cpu_data.reshape(M, N)
        b_info.npu_buf = _scatter_to_npu(dev, b_cpu_2d, M, N, N_aligned, Mp,
                                          pool=pool)
        b_info.npu_C = N_aligned
        b_info.npu_Mp = Mp
        b_info.state = TensorState.NPU

    out_buf = pool.get(Mp * N_aligned * 2)
    out_buf.zero(Mp * N_aligned * 2)

    surf_stride = Mp * 1 * C2 * 2

    regcmd_buf = pool.get(REGCMD_EW_BYTES)

    ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
    gen_ew_op(
        ops, 'mul',
        cube_w=0, cube_h=Mp - 1, cube_c=N_aligned - 1,
        src_a_dma=a_info.npu_buf.dma_addr,
        src_b_dma=b_info.npu_buf.dma_addr,
        dst_dma=out_buf.dma_addr,
        surf_stride=surf_stride,
    )

    if batch is not None:
        batch.needs_sync(out_buf)
        batch.needs_sync(regcmd_buf)
        batch.add_ew(regcmd_buf)
        batch.defer_free(regcmd_buf)
    else:
        dev.sync_to_device(out_buf)
        dev.sync_to_device(regcmd_buf)
        task_buf = pool.get(TASK_SIZE, MEM_TASK)
        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)
        pool.put(regcmd_buf)
        pool.put(task_buf, MEM_TASK)

    tensors[out_name] = TensorInfo(
        name=out_name, shape=nd_shape,
        state=TensorState.NPU, npu_buf=out_buf,
        npu_C=N_aligned, npu_Mp=Mp,
    )


# ---------------------------------------------------------------------------
# CPU op execution
# ---------------------------------------------------------------------------

def _ensure_cpu(dev, info):
    """Ensure tensor is available as a CPU numpy array (full N-D shape).

    Caches CPU data without destroying NPU state, so the tensor's npu_buf
    remains valid for downstream NPU ops (e.g., residual connections).
    """
    if info.cpu_data is None and info.state == TensorState.NPU:
        M, N = _as_2d(info.shape)
        data_2d = _gather_from_npu(dev, info.npu_buf, M, N,
                                   info.npu_C, info.npu_Mp)
        info.cpu_data = data_2d.reshape(info.shape)
    return info.cpu_data


def _exec_layer_norm_cpu(dev, tensors, node, init_map):
    """Execute LayerNormalization on CPU."""
    x_name = node.input[0]
    out_name = node.output[0]
    x_info = tensors[x_name]
    x = _ensure_cpu(dev, x_info)

    gamma = init_map.get(node.input[1])
    beta = init_map.get(node.input[2]) if len(node.input) > 2 else None

    axis = -1
    eps = 1e-5
    for attr in node.attribute:
        if attr.name == 'axis':
            axis = attr.i
        elif attr.name == 'epsilon':
            eps = attr.f

    mean = np.mean(x, axis=axis, keepdims=True)
    var = np.var(x, axis=axis, keepdims=True)
    x_norm = (x - mean) / np.sqrt(var + eps)
    if gamma is not None:
        x_norm = x_norm * gamma.astype(np.float32)
    if beta is not None:
        x_norm = x_norm + beta.astype(np.float32)

    tensors[out_name] = TensorInfo(
        name=out_name, shape=x_info.shape,
        state=TensorState.CPU, cpu_data=x_norm.astype(np.float32),
    )


def _exec_sigmoid_npu(dev, tensors, node, init_map, pool, lut_uploaded,
                      sigmoid_wbufs=None, batch=None):
    """Execute Sigmoid on NPU via DPU+RDMA LUT activation.

    Uses gen_lut_execute() with sigmoid parameters — a single DPU+RDMA
    task with no CBUF constraint (no M-tiling needed).

    Parameters
    ----------
    lut_uploaded : list
        Single-element list [bool] tracking whether the sigmoid LUT
        has been uploaded in this run.  Modified in-place.
    sigmoid_wbufs : dict or None
        Unused (kept for API compatibility).
    batch : SubmitBatch or None
        If provided, LUT execute task is added to batch instead of
        submitted immediately.  LUT upload is always immediate (separate
        submit) because it has 1097 regcfg commands — too large for
        PINGPONG interleave with other task types.
    """
    x_info = tensors[node.input[0]]
    out_name = node.output[0]
    nd_shape = x_info.shape
    M, N = _as_2d(nd_shape)
    Mp = pad_m(M)
    N_aligned = align_up(N, 16)

    # Step 1: Upload sigmoid LUT (once per run, always immediate submit)
    if not lut_uploaded[0]:
        if batch is not None:
            batch.flush()  # drain pending tasks before LUT upload
        regcmd_lut = pool.get(REGCMD_LUT_UPLOAD_BYTES)
        task_buf = pool.get(TASK_SIZE, MEM_TASK)
        dummy_buf = pool.get(16)
        ops_lut = regcmd_lut.as_np(np.uint64, count=REGCMD_COUNT_LUT_UPLOAD)
        gen_lut_upload(ops_lut, SIGMOID_LE_TABLE, SIGMOID_LO_TABLE,
                       dummy_dma=dummy_buf.dma_addr)
        fill_lut_upload_task(task_buf, regcmd_lut.dma_addr)
        dev.sync_to_device(regcmd_lut)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)
        pool.put(dummy_buf)
        pool.put(regcmd_lut)
        pool.put(task_buf, MEM_TASK)
        lut_uploaded[0] = True

    # Step 2: Ensure input is in NPU tiled format
    if x_info.state == TensorState.CPU:
        cpu_2d = x_info.cpu_data.reshape(M, N)
        x_info.npu_buf = _scatter_to_npu(dev, cpu_2d, M, N, N_aligned, Mp,
                                          pool=pool)
        x_info.npu_C = N_aligned
        x_info.npu_Mp = Mp
        x_info.state = TensorState.NPU

    # Step 3: Allocate output, run DPU+RDMA LUT sigmoid
    out_buf = pool.get(Mp * N_aligned * 2)
    out_buf.zero(Mp * N_aligned * 2)

    surf_stride = Mp * 1 * C2 * 2

    regcmd_buf = pool.get(REGCMD_EW_BYTES)

    ops = regcmd_buf.as_np(np.uint64, count=REGCMD_COUNT_EW)
    gen_lut_execute(
        ops,
        cube_w=0, cube_h=Mp - 1, cube_c=N_aligned - 1,
        src_dma=x_info.npu_buf.dma_addr,
        dst_dma=out_buf.dma_addr,
        surf_stride=surf_stride,
        bn_mul_cfg=0x69120000,
    )

    if batch is not None:
        batch.needs_sync(out_buf)
        batch.needs_sync(regcmd_buf)
        batch.add_ew(regcmd_buf)
        batch.defer_free(regcmd_buf)
    else:
        dev.sync_to_device(out_buf)
        dev.sync_to_device(regcmd_buf)
        task_buf = pool.get(TASK_SIZE, MEM_TASK)
        fill_ew_task(task_buf, regcmd_buf.dma_addr)
        dev.sync_to_device(task_buf)
        dev.submit(task_buf, 0x1)
        pool.put(regcmd_buf)
        pool.put(task_buf, MEM_TASK)

    tensors[out_name] = TensorInfo(
        name=out_name, shape=nd_shape,
        state=TensorState.NPU, npu_buf=out_buf,
        npu_C=N_aligned, npu_Mp=Mp,
    )


def _exec_softmax_cpu(dev, tensors, node, init_map):
    """Execute Softmax on CPU."""
    axis = -1
    for attr in node.attribute:
        if attr.name == 'axis':
            axis = attr.i
    x_info = tensors[node.input[0]]
    x = _ensure_cpu(dev, x_info)
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    result = e / np.sum(e, axis=axis, keepdims=True)
    tensors[node.output[0]] = TensorInfo(
        name=node.output[0], shape=x_info.shape,
        state=TensorState.CPU, cpu_data=result.astype(np.float32),
    )


def _exec_reshape_cpu(dev, tensors, node, init_map):
    """Execute Reshape on CPU (preserves N-D shape)."""
    x_info = tensors[node.input[0]]
    x = _ensure_cpu(dev, x_info)
    if node.input[1] in init_map:
        new_shape = init_map[node.input[1]].astype(np.int64).tolist()
    else:
        new_shape = _ensure_cpu(dev, tensors[node.input[1]]).astype(
            np.int64).tolist()
    result = np.reshape(x, new_shape)
    tensors[node.output[0]] = TensorInfo(
        name=node.output[0], shape=result.shape,
        state=TensorState.CPU, cpu_data=result,
    )


def _exec_transpose_cpu(dev, tensors, node, init_map):
    """Execute Transpose on CPU (preserves N-D shape)."""
    perm = None
    for attr in node.attribute:
        if attr.name == 'perm':
            perm = list(attr.ints)
    x_info = tensors[node.input[0]]
    x = _ensure_cpu(dev, x_info)
    result = np.transpose(x, perm) if perm else np.transpose(x)
    result = np.ascontiguousarray(result)
    tensors[node.output[0]] = TensorInfo(
        name=node.output[0], shape=result.shape,
        state=TensorState.CPU, cpu_data=result,
    )


def _exec_split_cpu(dev, tensors, node, init_map):
    """Execute Split on CPU."""
    x_info = tensors[node.input[0]]
    x = _ensure_cpu(dev, x_info)

    axis = 0
    for attr in node.attribute:
        if attr.name == 'axis':
            axis = attr.i

    # Get split sizes
    if len(node.input) > 1 and node.input[1] in init_map:
        sizes = init_map[node.input[1]].astype(np.int64).tolist()
    elif len(node.input) > 1 and node.input[1] in tensors:
        sizes = _ensure_cpu(dev, tensors[node.input[1]]).astype(
            np.int64).tolist()
    else:
        n_outputs = len(node.output)
        sizes = [x.shape[axis] // n_outputs] * n_outputs

    indices = np.cumsum(sizes)[:-1].tolist()
    chunks = np.split(x, indices, axis=axis)

    for i, out_name in enumerate(node.output):
        chunk = np.ascontiguousarray(chunks[i])
        tensors[out_name] = TensorInfo(
            name=out_name, shape=chunk.shape,
            state=TensorState.CPU, cpu_data=chunk,
        )


def _exec_concat_cpu(dev, tensors, node, init_map):
    """Execute Concat on CPU."""
    axis = 0
    for attr in node.attribute:
        if attr.name == 'axis':
            axis = attr.i

    arrays = []
    for inp_name in node.input:
        info = tensors[inp_name]
        arrays.append(_ensure_cpu(dev, info))

    result = np.concatenate(arrays, axis=axis)
    tensors[node.output[0]] = TensorInfo(
        name=node.output[0], shape=result.shape,
        state=TensorState.CPU, cpu_data=result,
    )


# ---------------------------------------------------------------------------
# ONNX graph analysis
# ---------------------------------------------------------------------------

def _load_onnx(path):
    """Load ONNX model and run shape inference."""
    model = onnx.load(path)
    model = onnx.shape_inference.infer_shapes(model)
    return model


def _build_init_map(graph):
    """Build name → numpy array map for all initializers."""
    init_map = {}
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        init_map[init.name] = arr
    return init_map


def _build_shape_map(graph):
    """Build name → shape tuple map for all tensors."""
    shape_map = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.tensor_type.HasField('shape'):
            dims = []
            for d in vi.type.tensor_type.shape.dim:
                dims.append(d.dim_value if d.dim_value > 0 else 1)
            shape_map[vi.name] = tuple(dims)
    return shape_map


def _topo_sort(graph, init_map):
    """Topological sort of graph nodes, skipping pure-initializer ops."""
    return list(graph.node)


# ---------------------------------------------------------------------------
# Mul dispatch: scalar vs CPU
# ---------------------------------------------------------------------------

def _classify_mul(node, init_map, tensors):
    """Determine if a Mul is scalar (NPU), element-wise (NPU), or CPU."""
    a_name, b_name = node.input[0], node.input[1]
    # Check for scalar initializer
    if b_name in init_map and init_map[b_name].size == 1:
        tensor_name = a_name
        if tensor_name in tensors and len(tensors[tensor_name].shape) > 3:
            return 'cpu'
        # Only use NPU when input is already NPU-resident (avoids wasteful
        # scatter→DPU→gather round-trip for tensors that are on CPU)
        if tensor_name in tensors and tensors[tensor_name].state == TensorState.NPU:
            return 'scalar'
        return 'cpu'
    if a_name in init_map and init_map[a_name].size == 1:
        tensor_name = b_name
        if tensor_name in tensors and len(tensors[tensor_name].shape) > 3:
            return 'cpu'
        if tensor_name in tensors and tensors[tensor_name].state == TensorState.NPU:
            return 'scalar'
        return 'cpu'
    # Check for same-shape runtime tensor * tensor (EW multiply on NPU)
    a_info = tensors.get(a_name)
    b_info = tensors.get(b_name)
    if a_info is not None and b_info is not None:
        a_shape = a_info.shape
        b_shape = b_info.shape
        if a_shape == b_shape and len(a_shape) <= 3:
            return 'ew_mul'
    return 'cpu'


# ---------------------------------------------------------------------------
# CompiledGraph
# ---------------------------------------------------------------------------

class CompiledGraph:
    """An ONNX model compiled for execution on the RK3588 NPU.

    Parameters
    ----------
    dev : Device
    onnx_path : str
        Path to the ``.onnx`` model file.
    """

    def __init__(self, dev: Device, onnx_path: str):
        self.dev = dev
        self.model = _load_onnx(onnx_path)
        self.graph = self.model.graph
        self.init_map = _build_init_map(self.graph)
        self.shape_map = _build_shape_map(self.graph)
        self.nodes = _topo_sort(self.graph, self.init_map)

        # Identify graph input/output names
        init_names = set(self.init_map.keys())
        self.input_names = [inp.name for inp in self.graph.input
                            if inp.name not in init_names]
        self.output_names = [out.name for out in self.graph.output]

        # Compute liveness analysis for buffer management
        self._liveness = LivenessAnalysis(self.nodes, init_names)

        # Pre-allocated buffers (freed on .free())
        self._alloc_bufs = []
        self._pool = _BufferPool(dev)

        # Identity weight cache for sigmoid (keyed by K_aligned)
        self._sigmoid_wbufs = {}

        # Pre-pack initializer weights for MatMul nodes
        self._weight_bufs = {}
        for node in self.nodes:
            if node.op_type == 'MatMul' and node.input[1] in self.init_map:
                w_name = node.input[1]
                if w_name not in self._weight_bufs:
                    W = self.init_map[w_name].astype(np.float32)
                    K, N = W.shape
                    self._weight_bufs[w_name] = prepare_weights_fp16(
                        dev, W, K, N)

        # Pre-scatter bias initializers for Add nodes
        self._bias_bufs = {}
        for node in self.nodes:
            if node.op_type == 'Add' and node.input[1] in self.init_map:
                b_name = node.input[1]
                if b_name in self._bias_bufs:
                    continue
                b_data = self.init_map[b_name]
                if b_data.ndim != 1:
                    continue
                # Determine M, N from first input shape
                a_name = node.input[0]
                if a_name not in self.shape_map:
                    continue
                a_shape = self.shape_map[a_name]
                M_bias, N_bias = _as_2d(a_shape)
                if b_data.shape[0] != N_bias:
                    continue
                Mp_bias = pad_m(M_bias)
                N_aligned_bias = align_up(N_bias, 16)
                self._bias_bufs[b_name] = _scatter_bias(
                    dev, b_data.astype(np.float32), N_bias,
                    N_aligned_bias, Mp_bias)

    def run(self, **inputs: np.ndarray) -> dict[str, np.ndarray]:
        """Execute the graph.

        Parameters
        ----------
        **inputs : np.ndarray
            Named graph inputs (e.g., ``input=np.array(...)``).

        Returns
        -------
        dict mapping output names to numpy FP32 arrays.
        """
        dev = self.dev
        tensors: dict[str, TensorInfo] = {}
        self._dyn_weight_cache = {}
        self._sigmoid_lut_uploaded = [False]

        # Seed with graph inputs (keep full N-D shape)
        for name, arr in inputs.items():
            arr = np.asarray(arr, dtype=np.float32)
            tensors[name] = TensorInfo(
                name=name, shape=arr.shape,
                state=TensorState.CPU, cpu_data=arr,
            )

        # Seed small initializers as CPU tensors (scalars, biases, shape tensors)
        for name, arr in self.init_map.items():
            if arr.ndim >= 2:
                continue
            tensors[name] = TensorInfo(
                name=name, shape=arr.shape,
                state=TensorState.CPU,
                cpu_data=arr.astype(np.float32),
            )

        # Execute nodes with batched NPU submission
        batch = SubmitBatch(dev, self._pool)
        for node in self.nodes:
            self._exec_node(dev, tensors, node, batch)
        batch.flush()  # flush any remaining NPU ops

        # Free remaining buffers after final flush
        self._free_all_intermediate(tensors, inputs)

        # Gather outputs
        results = {}
        for name in self.output_names:
            info = tensors[name]
            if info.state == TensorState.NPU:
                M, N = _as_2d(info.shape)
                data_2d = _gather_from_npu(dev, info.npu_buf, M, N,
                                           info.npu_C, info.npu_Mp)
                results[name] = data_2d.reshape(info.shape)
            else:
                results[name] = info.cpu_data

        # Return intermediate NPU buffers to pool
        for info in tensors.values():
            if info.npu_buf is not None and info.name not in inputs:
                try:
                    self._pool.put(info.npu_buf)
                except Exception:
                    pass

        # Return dynamic weight cache to pool
        for wbufs in self._dyn_weight_cache.values():
            for wbuf in wbufs:
                try:
                    self._pool.put(wbuf)
                except Exception:
                    pass
        self._dyn_weight_cache = {}

        return results

    def _exec_node(self, dev, tensors, node, batch):
        """Dispatch a single ONNX node to NPU or CPU.

        NPU ops are added to *batch* for deferred submission.  CPU ops
        flush the batch first (they need NPU results materialized).
        """
        op = node.op_type
        pool = self._pool

        # CPU ops need NPU data materialized first
        cpu_ops = {'LayerNormalization', 'Softmax', 'Reshape',
                   'Transpose', 'Split', 'Concat'}
        if op in cpu_ops:
            batch.flush()
            # After flush, free buffers whose last consumer was a previous node
            # (CPU ops have completed, so their input buffers are safe to free)
            self._free_consumed_up_to(node, tensors, pool)

        if op == 'MatMul':
            if node.input[1] not in self.init_map:
                # Dynamic matmul needs _ensure_cpu — flush first
                batch.flush()
            _exec_matmul(dev, tensors, node, self.init_map,
                         self._weight_bufs, self._dyn_weight_cache,
                         pool=pool,
                         batch=batch if node.input[1] in self.init_map
                         else None)

        elif op == 'Add':
            _exec_add(dev, tensors, node, self.init_map, self._bias_bufs,
                      pool=pool, batch=batch)

        elif op == 'Mul':
            kind = _classify_mul(node, self.init_map, tensors)
            if kind == 'scalar':
                result = _exec_mul_scalar(dev, tensors, node, self.init_map,
                                          pool=pool, batch=batch)
                if result is None:
                    batch.flush()
                    self._exec_mul_cpu(dev, tensors, node)
            elif kind == 'ew_mul':
                _exec_ew_mul_npu(dev, tensors, node, self.init_map,
                                  pool=pool, batch=batch)
            else:
                batch.flush()
                self._exec_mul_cpu(dev, tensors, node)

        elif op == 'LayerNormalization':
            _exec_layer_norm_cpu(dev, tensors, node, self.init_map)

        elif op == 'Sigmoid':
            _exec_sigmoid_npu(dev, tensors, node, self.init_map,
                              pool=pool,
                              lut_uploaded=self._sigmoid_lut_uploaded,
                              sigmoid_wbufs=self._sigmoid_wbufs,
                              batch=batch)

        elif op == 'Softmax':
            _exec_softmax_cpu(dev, tensors, node, self.init_map)

        elif op == 'Reshape':
            _exec_reshape_cpu(dev, tensors, node, self.init_map)

        elif op == 'Transpose':
            _exec_transpose_cpu(dev, tensors, node, self.init_map)

        elif op == 'Split':
            _exec_split_cpu(dev, tensors, node, self.init_map)

        elif op == 'Concat':
            _exec_concat_cpu(dev, tensors, node, self.init_map)

        else:
            raise NotImplementedError(f"Unsupported ONNX op: {op}")

    def _free_consumed_up_to(self, node, tensors, pool):
        """Free buffers whose last consumer is before or at this node.

        Called after batch.flush() to free buffers that are no longer needed.
        """
        for tensor_name, info in list(tensors.items()):
            if info.npu_buf is not None:
                # Check if this tensor's last consumer is before current node
                last_consumers = self._liveness.get_last_consumer_nodes(tensor_name)
                if last_consumers:
                    last_consumer = last_consumers[-1]
                    # Find position of last consumer
                    try:
                        last_idx = self.nodes.index(last_consumer)
                        curr_idx = self.nodes.index(node)
                        if last_idx < curr_idx:
                            pool.put(info.npu_buf)
                            info.npu_buf = None
                    except ValueError:
                        pass  # Node not in list (shouldn't happen)

    def _free_all_intermediate(self, tensors, inputs):
        """Free all intermediate NPU buffers after execution completes."""
        for info in tensors.values():
            # Don't free output buffers or input buffers
            if info.npu_buf is not None and info.name not in inputs and info.name not in self.output_names:
                try:
                    self._pool.put(info.npu_buf)
                except Exception:
                    pass
                info.npu_buf = None

    def _exec_mul_cpu(self, dev, tensors, node):
        """Fallback: Mul on CPU.

        For scalar × tensor, multiplies in float32 with the scalar rounded
        to FP16 precision (avoids expensive array-wide FP16 conversion).
        For tensor × tensor, uses full FP16 path for NPU semantics matching.
        """
        a_info = tensors[node.input[0]]
        a = _ensure_cpu(dev, a_info)

        b_name = node.input[1]
        if b_name in self.init_map:
            b = self.init_map[b_name].astype(np.float32)
        else:
            b = _ensure_cpu(dev, tensors[b_name])

        # Scalar × tensor: just cast scalar to FP16 precision, keep array in FP32
        if b.size == 1:
            result = a * float(np.float16(b.flat[0]))
        elif a.size == 1:
            result = float(np.float16(a.flat[0])) * b
        else:
            # Tensor × tensor: full FP16 path
            a16 = a.astype(np.float16)
            b16 = b.astype(np.float16)
            result = (a16 * b16).astype(np.float32)
        tensors[node.output[0]] = TensorInfo(
            name=node.output[0], shape=result.shape,
            state=TensorState.CPU, cpu_data=result,
        )

    def free(self):
        """Release all DMA buffers."""
        for buf in self._alloc_bufs:
            try:
                self.dev.free(buf)
            except Exception:
                pass
        self._alloc_bufs.clear()
        for buf in self._weight_bufs.values():
            try:
                self.dev.free(buf)
            except Exception:
                pass
        self._weight_bufs.clear()
        for buf in self._bias_bufs.values():
            try:
                self.dev.free(buf)
            except Exception:
                pass
        self._bias_bufs.clear()
        self._pool.free_all()
