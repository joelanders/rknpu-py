# SPDX-License-Identifier: GPL-3.0-or-later
"""Test NPU PC task chaining with progressive matmul subgraphs.

Each test allocates DMA buffers, builds regcmd blobs directly, creates
multiple RknpuTask structs (one per chained task), chains them via
patch_pc_chain, submits once with num_tasks=N, and compares output to
numpy reference.

Key insight from kernel driver analysis: the kernel writes
subcore_task[core].task_number to the hardware's PC_TASK_CONTROL register.
With task_number=1, the hardware only executes one task regardless of PC
chain links. For chaining, we need task_number=N AND N task structs.
"""
import ctypes
import numpy as np

from rknpu.device import Device, RknpuTask, MEM_TASK
from rknpu.regcmd import (
    REGCMD_COUNT, REGCFG_AMOUNT,
    TASK_ENABLE_MASK, TASK_INT_MASK, TASK_INT_CLEAR,
    gen_matmul_fp16, patch_pc_chain, pad_m,
)
from rknpu.layout import feature_index, weight_index_fp16
from rknpu.compute import align_up


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TASK_SIZE = ctypes.sizeof(RknpuTask)  # 40 bytes
REGCMD_BYTES = REGCMD_COUNT * 8       # 112 * 8 = 896 bytes per task


def fill_tasks(task_buf, regcmd_dma_addrs):
    """Write N CNA+DPU task structs into task_buf.

    Parameters
    ----------
    task_buf : Buffer
        DMA buffer allocated with MEM_TASK, at least
        len(regcmd_dma_addrs) * sizeof(RknpuTask) bytes.
    regcmd_dma_addrs : list of int
        DMA address of each task's regcmd blob.
    """
    for i, addr in enumerate(regcmd_dma_addrs):
        t = RknpuTask()
        t.enable_mask = TASK_ENABLE_MASK
        t.int_mask = TASK_INT_MASK
        t.int_clear = TASK_INT_CLEAR
        t.regcfg_amount = REGCFG_AMOUNT
        t.regcmd_addr = addr
        task_buf.write_bytes(bytes(t), offset=i * TASK_SIZE)


def scatter_tile(buf, offset, A_tile, K, K_aligned):
    """Scatter one FP32 M-tile into NPU FP16 feature layout at buf+offset.

    A_tile : numpy float32 array, shape [M_tile, K]
    offset : byte offset into buf's mmap
    """
    M = A_tile.shape[0]
    Mp = pad_m(M)
    C2 = 8  # FP16

    n_elems = Mp * K_aligned
    fp16_view = np.frombuffer(buf._mmap, dtype=np.float16,
                              count=n_elems, offset=offset)
    fp16_view[:] = 0

    m_vals = np.arange(M, dtype=np.intp).reshape(M, 1)
    k_vals = np.arange(K, dtype=np.intp).reshape(1, K)
    dst_idx = feature_index(K_aligned, Mp, 1, C2, k_vals + 1, m_vals + 1, 1)
    fp16_view[dst_idx.ravel()] = A_tile.astype(np.float16).ravel()


def gather_tile(buf, offset, M_tile, N_tile, N_aligned):
    """Gather one output tile from NPU FP32 feature layout.

    Returns numpy float32 array, shape [M_tile, N_tile].
    """
    Mp = pad_m(M_tile)
    C2 = 4  # FP32

    n_elems = Mp * N_aligned
    fp32_view = np.frombuffer(buf._mmap, dtype=np.float32,
                              count=n_elems, offset=offset)

    m_vals = np.arange(M_tile, dtype=np.intp).reshape(M_tile, 1)
    n_vals = np.arange(N_tile, dtype=np.intp).reshape(1, N_tile)
    src_idx = feature_index(N_aligned, Mp, 1, C2, n_vals + 1, m_vals + 1, 1)
    return fp32_view[src_idx.ravel()].reshape(M_tile, N_tile)


def pack_weights(dev, W_f32, K, N):
    """Pack FP32 weights into a DMA buffer in NPU tiled FP16 layout."""
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)
    buf_size = K_aligned * N_aligned * 2
    buf = dev.alloc(buf_size)
    dst = buf.as_np(np.float16, count=K_aligned * N_aligned)
    dst[:] = 0

    n_vals = np.arange(N, dtype=np.intp).reshape(N, 1)
    k_vals = np.arange(K, dtype=np.intp).reshape(1, K)
    dst_idx = weight_index_fp16(K_aligned, n_vals + 1, k_vals + 1)
    src_flat = W_f32.astype(np.float16).ravel()
    # Weight layout: src is [K, N] row-major, index as k*N + n
    src_idx = k_vals * N + n_vals  # [N, K]
    dst[dst_idx.ravel()] = src_flat[src_idx.ravel()]

    dev.sync_to_device(buf)
    return buf


# ---------------------------------------------------------------------------
# Test 1: Two identical tasks chained
# ---------------------------------------------------------------------------

def test_two_identical_chained(dev):
    """Chain two identical matmul tasks, each writing to its own output buf."""
    M, K, N = 4, 64, 32
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)
    Mp = pad_m(M)
    n_tasks = 2

    np.random.seed(42)
    A = np.random.randn(M, K).astype(np.float32)
    W = np.random.randn(K, N).astype(np.float32)
    ref = A.astype(np.float16).astype(np.float32) @ W.astype(np.float16).astype(np.float32)

    # Allocate buffers
    input_size = Mp * K_aligned * 2
    output_tile_size = Mp * N_aligned * 4
    weight_buf = pack_weights(dev, W, K, N)
    input_buf = dev.alloc(input_size)
    output_buf0 = dev.alloc(output_tile_size)
    output_buf1 = dev.alloc(output_tile_size)
    regcmd_buf = dev.alloc(REGCMD_BYTES * n_tasks)
    task_buf = dev.alloc(TASK_SIZE * n_tasks, MEM_TASK)

    try:
        # Scatter input
        scatter_tile(input_buf, 0, A, K, K_aligned)
        dev.sync_to_device(input_buf)

        # Generate regcmd blob 0 -> output_buf0
        ops0 = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                             count=REGCMD_COUNT, offset=0)
        gen_matmul_fp16(ops0, M, K_aligned, N_aligned,
                        input_buf.dma_addr, weight_buf.dma_addr,
                        output_buf0.dma_addr)

        # Generate regcmd blob 1 -> output_buf1
        ops1 = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                             count=REGCMD_COUNT, offset=REGCMD_BYTES)
        gen_matmul_fp16(ops1, M, K_aligned, N_aligned,
                        input_buf.dma_addr, weight_buf.dma_addr,
                        output_buf1.dma_addr)

        # Chain: task 0 -> task 1
        patch_pc_chain(ops0, regcmd_buf.dma_addr + REGCMD_BYTES)

        # Zero output bufs
        output_buf0.zero()
        output_buf1.zero()

        # Sync everything
        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(output_buf0)
        dev.sync_to_device(output_buf1)

        # Fill N task structs
        regcmd_addrs = [regcmd_buf.dma_addr + i * REGCMD_BYTES
                        for i in range(n_tasks)]
        fill_tasks(task_buf, regcmd_addrs)
        dev.sync_to_device(task_buf)

        # Single submit with num_tasks=2
        dev.submit(task_buf, 0x1, num_tasks=n_tasks)

        # Read results
        dev.sync_from_device(output_buf0)
        dev.sync_from_device(output_buf1)

        result0 = gather_tile(output_buf0, 0, M, N, N_aligned)
        result1 = gather_tile(output_buf1, 0, M, N, N_aligned)

        err0 = np.max(np.abs(result0 - ref))
        err1 = np.max(np.abs(result1 - ref))
        max_err = max(err0, err1)
        passed = max_err < 0.05
        return passed, max_err
    finally:
        dev.free(weight_buf)
        dev.free(input_buf)
        dev.free(output_buf0)
        dev.free(output_buf1)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# Test 2: M-tile chaining (3 tiles)
# ---------------------------------------------------------------------------

def test_m_tile_chaining(dev):
    """Chain 3 M-tiles: M=12, K=64, N=32, M_tile=4."""
    M, K, N, M_tile = 12, 64, 32, 4
    K_aligned = align_up(K, 32)
    N_aligned = align_up(N, 16)
    Mp_tile = pad_m(M_tile)
    n_tasks = M // M_tile  # 3

    np.random.seed(43)
    A = np.random.randn(M, K).astype(np.float32)
    W = np.random.randn(K, N).astype(np.float32)
    ref = A.astype(np.float16).astype(np.float32) @ W.astype(np.float16).astype(np.float32)

    # Buffer sizes
    input_tile_bytes = Mp_tile * K_aligned * 2
    output_tile_bytes = Mp_tile * N_aligned * 4

    weight_buf = pack_weights(dev, W, K, N)
    input_buf = dev.alloc(input_tile_bytes * n_tasks)
    output_buf = dev.alloc(output_tile_bytes * n_tasks)
    regcmd_buf = dev.alloc(REGCMD_BYTES * n_tasks)
    task_buf = dev.alloc(TASK_SIZE * n_tasks, MEM_TASK)

    try:
        # Scatter each M-tile into its region of input_buf
        for t in range(n_tasks):
            m_start = t * M_tile
            A_tile = A[m_start:m_start + M_tile]
            scatter_tile(input_buf, t * input_tile_bytes, A_tile, K, K_aligned)
        dev.sync_to_device(input_buf)

        # Generate regcmd for each tile
        for t in range(n_tasks):
            ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT, offset=t * REGCMD_BYTES)
            in_dma = input_buf.dma_addr + t * input_tile_bytes
            out_dma = output_buf.dma_addr + t * output_tile_bytes
            gen_matmul_fp16(ops, M_tile, K_aligned, N_aligned,
                            in_dma, weight_buf.dma_addr, out_dma)

        # Chain: task 0 -> 1 -> 2 (last unchained)
        for t in range(n_tasks - 1):
            ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT, offset=t * REGCMD_BYTES)
            patch_pc_chain(ops, regcmd_buf.dma_addr + (t + 1) * REGCMD_BYTES)

        # Zero output
        output_buf.zero()

        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(output_buf)

        # Fill task structs and submit
        regcmd_addrs = [regcmd_buf.dma_addr + t * REGCMD_BYTES
                        for t in range(n_tasks)]
        fill_tasks(task_buf, regcmd_addrs)
        dev.sync_to_device(task_buf)

        dev.submit(task_buf, 0x1, num_tasks=n_tasks)

        dev.sync_from_device(output_buf)

        # Gather all tiles
        result = np.zeros((M, N), dtype=np.float32)
        for t in range(n_tasks):
            m_start = t * M_tile
            tile = gather_tile(output_buf, t * output_tile_bytes,
                               M_tile, N, N_aligned)
            result[m_start:m_start + M_tile] = tile

        max_err = np.max(np.abs(result - ref))
        passed = max_err < 0.05
        return passed, max_err
    finally:
        dev.free(weight_buf)
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# Test 3: N-tile chaining (3 tiles)
# ---------------------------------------------------------------------------

def test_n_tile_chaining(dev):
    """Chain 3 N-tiles: M=4, K=32, N=48, N_tile=16."""
    M, K, N_total, N_tile = 4, 32, 48, 16
    K_aligned = align_up(K, 32)
    Mp = pad_m(M)
    n_tasks = N_total // N_tile  # 3

    np.random.seed(44)
    A = np.random.randn(M, K).astype(np.float32)
    W = np.random.randn(K, N_total).astype(np.float32)
    ref = A.astype(np.float16).astype(np.float32) @ W.astype(np.float16).astype(np.float32)

    # Each N-tile is already aligned to 16
    N_tile_aligned = align_up(N_tile, 16)  # 16
    output_tile_bytes = Mp * N_tile_aligned * 4
    input_bytes = Mp * K_aligned * 2

    weight_buf = pack_weights(dev, W, K, N_total)
    input_buf = dev.alloc(input_bytes)
    output_buf = dev.alloc(output_tile_bytes * n_tasks)
    regcmd_buf = dev.alloc(REGCMD_BYTES * n_tasks)
    task_buf = dev.alloc(TASK_SIZE * n_tasks, MEM_TASK)

    try:
        # Scatter input (same for all N-tiles)
        scatter_tile(input_buf, 0, A, K, K_aligned)
        dev.sync_to_device(input_buf)

        # Generate regcmd for each N-tile
        for t in range(n_tasks):
            ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT, offset=t * REGCMD_BYTES)
            n_off = t * N_tile
            w_off = int(weight_index_fp16(K_aligned, n_off + 1, 1)) * 2
            out_dma = output_buf.dma_addr + t * output_tile_bytes
            gen_matmul_fp16(ops, M, K_aligned, N_tile_aligned,
                            input_buf.dma_addr,
                            weight_buf.dma_addr + w_off,
                            out_dma)

        # Chain: task 0 -> 1 -> 2
        for t in range(n_tasks - 1):
            ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT, offset=t * REGCMD_BYTES)
            patch_pc_chain(ops, regcmd_buf.dma_addr + (t + 1) * REGCMD_BYTES)

        output_buf.zero()

        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(output_buf)

        # Fill task structs and submit
        regcmd_addrs = [regcmd_buf.dma_addr + t * REGCMD_BYTES
                        for t in range(n_tasks)]
        fill_tasks(task_buf, regcmd_addrs)
        dev.sync_to_device(task_buf)

        dev.submit(task_buf, 0x1, num_tasks=n_tasks)

        dev.sync_from_device(output_buf)

        # Gather from each N-tile region
        result = np.zeros((M, N_total), dtype=np.float32)
        for t in range(n_tasks):
            n_off = t * N_tile
            tile = gather_tile(output_buf, t * output_tile_bytes,
                               M, N_tile, N_tile_aligned)
            result[:, n_off:n_off + N_tile] = tile

        max_err = np.max(np.abs(result - ref))
        passed = max_err < 0.05
        return passed, max_err
    finally:
        dev.free(weight_buf)
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# Test 4: Combined M+N tile chaining (6 tiles)
# ---------------------------------------------------------------------------

def test_mn_tile_chaining(dev):
    """Chain 2x3=6 tiles: M=8, K=32, N=48, M_tile=4, N_tile=16."""
    M, K, N_total = 8, 32, 48
    M_tile, N_tile = 4, 16
    K_aligned = align_up(K, 32)
    N_tile_aligned = align_up(N_tile, 16)  # 16
    Mp_tile = pad_m(M_tile)  # 4

    n_m_tiles = M // M_tile          # 2
    n_n_tiles = N_total // N_tile    # 3
    n_tasks = n_m_tiles * n_n_tiles  # 6

    np.random.seed(45)
    A = np.random.randn(M, K).astype(np.float32)
    W = np.random.randn(K, N_total).astype(np.float32)
    ref = A.astype(np.float16).astype(np.float32) @ W.astype(np.float16).astype(np.float32)

    input_tile_bytes = Mp_tile * K_aligned * 2
    output_tile_bytes = Mp_tile * N_tile_aligned * 4

    weight_buf = pack_weights(dev, W, K, N_total)
    input_buf = dev.alloc(input_tile_bytes * n_m_tiles)
    output_buf = dev.alloc(output_tile_bytes * n_tasks)
    regcmd_buf = dev.alloc(REGCMD_BYTES * n_tasks)
    task_buf = dev.alloc(TASK_SIZE * n_tasks, MEM_TASK)

    try:
        # Scatter each M-tile
        for mt in range(n_m_tiles):
            m_start = mt * M_tile
            A_tile = A[m_start:m_start + M_tile]
            scatter_tile(input_buf, mt * input_tile_bytes, A_tile, K, K_aligned)
        dev.sync_to_device(input_buf)

        # Generate regcmds: tile order is all N-tiles for M-tile 0, then M-tile 1
        task_idx = 0
        for mt in range(n_m_tiles):
            for nt in range(n_n_tiles):
                ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                    count=REGCMD_COUNT,
                                    offset=task_idx * REGCMD_BYTES)
                in_dma = input_buf.dma_addr + mt * input_tile_bytes
                n_off = nt * N_tile
                w_off = int(weight_index_fp16(K_aligned, n_off + 1, 1)) * 2
                out_dma = output_buf.dma_addr + task_idx * output_tile_bytes
                gen_matmul_fp16(ops, M_tile, K_aligned, N_tile_aligned,
                                in_dma, weight_buf.dma_addr + w_off, out_dma)
                task_idx += 1

        # Chain all sequentially: 0->1->2->3->4->5 (last unchained)
        for t in range(n_tasks - 1):
            ops = np.frombuffer(regcmd_buf._mmap, dtype=np.uint64,
                                count=REGCMD_COUNT, offset=t * REGCMD_BYTES)
            patch_pc_chain(ops, regcmd_buf.dma_addr + (t + 1) * REGCMD_BYTES)

        output_buf.zero()

        dev.sync_to_device(regcmd_buf)
        dev.sync_to_device(output_buf)

        # Fill task structs and submit
        regcmd_addrs = [regcmd_buf.dma_addr + t * REGCMD_BYTES
                        for t in range(n_tasks)]
        fill_tasks(task_buf, regcmd_addrs)
        dev.sync_to_device(task_buf)

        dev.submit(task_buf, 0x1, num_tasks=n_tasks)

        dev.sync_from_device(output_buf)

        # Gather: reconstruct full [M, N_total]
        result = np.zeros((M, N_total), dtype=np.float32)
        task_idx = 0
        for mt in range(n_m_tiles):
            m_start = mt * M_tile
            for nt in range(n_n_tiles):
                n_off = nt * N_tile
                tile = gather_tile(output_buf, task_idx * output_tile_bytes,
                                   M_tile, N_tile, N_tile_aligned)
                result[m_start:m_start + M_tile, n_off:n_off + N_tile] = tile
                task_idx += 1

        max_err = np.max(np.abs(result - ref))
        passed = max_err < 0.05
        return passed, max_err
    finally:
        dev.free(weight_buf)
        dev.free(input_buf)
        dev.free(output_buf)
        dev.free(regcmd_buf)
        dev.free(task_buf)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    dev = Device()
    tests = [
        ("Test 1: Two identical tasks chained", test_two_identical_chained),
        ("Test 2: M-tile chaining (3 tiles)", test_m_tile_chaining),
        ("Test 3: N-tile chaining (3 tiles)", test_n_tile_chaining),
        ("Test 4: Combined M+N tile chaining (6 tiles)", test_mn_tile_chaining),
    ]

    results = []
    for name, fn in tests:
        try:
            passed, max_err = fn(dev)
            status = "PASS" if passed else "FAIL"
            results.append((name, status, max_err))
            print(f"{status}: {name}  (max_err={max_err:.6f})")
        except Exception as e:
            results.append((name, "ERROR", str(e)))
            print(f"ERROR: {name}  ({e})")

    dev.close()

    print("\n--- Summary ---")
    all_pass = True
    for name, status, info in results:
        if status == "PASS":
            print(f"  {status}: {name}  (max_err={info:.6f})")
        else:
            print(f"  {status}: {name}  ({info})")
            all_pass = False

    if all_pass:
        print("\nAll tests passed!")
    else:
        print("\nSome tests failed.")
