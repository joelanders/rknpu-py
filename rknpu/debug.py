# SPDX-License-Identifier: GPL-3.0-or-later
"""Debug instrumentation for rknpu-py.

Set environment variable RKNPU_DEBUG=1 to enable verbose logging of all
NPU operations including buffers, RegCmds, Tasks, and ioctls.
"""
import os
import numpy as np
import struct

# Global debug flag
DEBUG = os.environ.get("RKNPU_DEBUG", "0") != "0"

# Global dry-run flag (MOCK mode - don't touch hardware)
DRY_RUN = os.environ.get("RKNPU_DRY_RUN", "0") != "0"

# Colors for terminal output (only when DEBUG is enabled)
if DEBUG:
    COLORS = {
        'header': '\033[95m',
        'okblue': '\033[94m',
        'okcyan': '\033[96m',
        'okgreen': '\033[92m',
        'warning': '\033[93m',
        'fail': '\033[91m',
        'endc': '\033[0m',
        'bold': '\033[1m',
    }
else:
    COLORS = {k: '' for k in ['header', 'okblue', 'okcyan', 'okgreen', 'warning', 'fail', 'endc', 'bold']}


def log_section(title):
    if DEBUG:
        print(f"\n{COLORS['header']}{COLORS['bold']}{'='*70}{COLORS['endc']}")
        print(f"{COLORS['header']}{COLORS['bold']}{title}{COLORS['endc']}")
        print(f"{COLORS['header']}{COLORS['bold']}{'='*70}{COLORS['endc']}")


def log_alloc(buf):
    """Log buffer allocation."""
    if DEBUG:
        print(f"\n{COLORS['okblue']}[ALLOC]{COLORS['endc']} "
              f"size={buf.size:,} bytes, "
              f"dma_addr=0x{buf.dma_addr:08x}, "
              f"handle={buf.handle}, "
              f"obj_addr=0x{buf.obj_addr:08x}")


def log_sync_to_device(buf, label=""):
    """Log sync_to_device with buffer contents."""
    if DEBUG:
        print(f"\n{COLORS['okcyan']}[SYNC_TO_DEVICE]{COLORS['endc']} "
              f"dma_addr=0x{buf.dma_addr:08x}, size={buf.size:,} bytes "
              f"{label}")
        # Show first few bytes as hex
        data = bytes(buf._mmap[:min(64, buf.size)])
        hex_str = ' '.join(f'{b:02x}' for b in data)
        print(f"  First {min(64, buf.size)} bytes: {hex_str}")
        if buf.size > 64:
            print(f"  ... ({buf.size - 64} more bytes)")


def log_sync_from_device(buf, label=""):
    """Log sync_from_device with buffer contents."""
    if DEBUG:
        print(f"\n{COLORS['okcyan']}[SYNC_FROM_DEVICE]{COLORS['endc']} "
              f"dma_addr=0x{buf.dma_addr:08x}, size={buf.size:,} bytes "
              f"{label}")
        # Show first few bytes as hex
        data = bytes(buf._mmap[:min(64, buf.size)])
        hex_str = ' '.join(f'{b:02x}' for b in data)
        print(f"  First {min(64, buf.size)} bytes: {hex_str}")
        if buf.size > 64:
            print(f"  ... ({buf.size - 64} more bytes)")


def log_submit(submit_struct, task_buf_bytes, core_mask):
    """Log task submission with full struct details."""
    if DEBUG:
        print(f"\n{COLORS['okgreen']}[SUBMIT]{COLORS['endc']} "
              f"core_mask=0x{core_mask:x}")
        print("  RknpuSubmit:")
        print(f"    flags: 0x{submit_struct.flags:08x}")
        print(f"    timeout: {submit_struct.timeout} ms")
        print(f"    task_start: {submit_struct.task_start}")
        print(f"    task_number: {submit_struct.task_number}")
        print(f"    task_obj_addr: 0x{submit_struct.task_obj_addr:08x}")
        print(f"    task_base_addr: 0x{submit_struct.task_base_addr:08x}")
        print(f"    core_mask: 0x{submit_struct.core_mask:x}")

        # Show subcore task distribution
        print("  Subcore tasks:")
        for i in range(5):
            st = submit_struct.subcore_task[i]
            if st.task_number > 0:
                print(f"    core {i}: start={st.task_start}, number={st.task_number}")

        # Show task buffer contents
        print(f"  Task buffer bytes ({len(task_buf_bytes)} bytes):")
        _print_hexdump(task_buf_bytes, max_bytes=256)


def log_regcmd(regcmd_buf, label="", count=None):
    """Log RegCmd buffer contents as uint64 words."""
    if DEBUG:
        try:
            ops = regcmd_buf.as_np(np.uint64, count=count or (regcmd_buf.size // 8))
            # Make a copy to avoid issues with read-only memory views
            ops_copy = np.array(ops, dtype=np.uint64, copy=True)
        except Exception as e:
            print(f"\n{COLORS['warning']}[REGCMD]{COLORS['endc']} "
                  f"{label} (error reading: {e})")
            return
        print(f"\n{COLORS['warning']}[REGCMD]{COLORS['endc']} "
              f"{label} ({len(ops_copy)} uint64 words)")
        _print_regcmd_ops(ops_copy, max_ops=64)


def log_numpy_array(arr, label, show_all=False):
    """Log numpy array with shape and dtype info."""
    if DEBUG:
        print(f"\n{COLORS['okcyan']}[ARRAY]{COLORS['endc']} {label}")
        print(f"  shape: {arr.shape}, dtype: {arr.dtype}")
        if show_all or arr.size <= 32:
            print(f"  data: {arr}")
        else:
            print(f"  first 16: {arr.ravel()[:16]}")
            print(f"  last 16: {arr.ravel()[-16:]}")


def log_reset():
    """Log NPU reset."""
    if DEBUG:
        print(f"\n{COLORS['fail']}[RESET]{COLORS['endc']} NPU reset triggered")


def _print_hexdump(data, max_bytes=256):
    """Print data in hexdump format."""
    n = min(len(data), max_bytes)
    for offset in range(0, n, 16):
        chunk = data[offset:offset+16]
        hex_bytes = ' '.join(f'{b:02x}' for b in chunk)
        ascii_repr = ''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)
        print(f"    {offset:04x}: {hex_bytes:<48} |{ascii_repr}|")
    if len(data) > max_bytes:
        print(f"    ... ({len(data) - max_bytes} more bytes)")


def _print_regcmd_ops(ops, max_ops=64):
    """Print RegCmd uint64 words in a readable format."""
    n = min(len(ops), max_ops)
    for i in range(n):
        op = ops[i]
        # Convert to Python int for bitwise operations
        op_int = int(op)
        # Parse as two 32-bit words
        lo = op_int & 0xffffffff
        hi = (op_int >> 32) & 0xffffffff
        print(f"    [{i:3d}] 0x{op_int:016x}  (hi=0x{hi:08x}, lo=0x{lo:08x})")
    if len(ops) > max_ops:
        print(f"    ... ({len(ops) - max_ops} more ops)")


def log_task_struct(task_bytes, label=""):
    """Log RknpuTask struct bytes."""
    if DEBUG:
        print(f"\n{COLORS['bold']}[TASK_STRUCT]{COLORS['endc']} {label}")
        # RknpuTask struct has 9 fields:
        # flags, op_idx, enable_mask, int_mask, int_clear, int_status,
        # regcfg_amount, regcfg_offset, regcmd_addr (uint64)
        # Total: 8 * uint32 + uint64 = 32 + 8 = 40 bytes
        if len(task_bytes) >= 40:
            # Parse the struct fields manually
            # Format: 8 uint32s + 1 uint64 (as two uint32s)
            fields = struct.unpack("<IIIIIIIII", task_bytes[:36])
            # Get regcmd_addr as uint64 (little-endian)
            regcmd_addr = struct.unpack("<Q", task_bytes[32:40])[0]
            print(f"  flags: 0x{fields[0]:08x}")
            print(f"  op_idx: {fields[1]}")
            print(f"  enable_mask: 0x{fields[2]:08x}")
            print(f"  int_mask: 0x{fields[3]:08x}")
            print(f"  int_clear: 0x{fields[4]:08x}")
            print(f"  int_status: 0x{fields[5]:08x}")
            print(f"  regcfg_amount: {fields[6]}")
            print(f"  regcfg_offset: {fields[7]}")
            print(f"  regcmd_addr: 0x{regcmd_addr:08x}")
        _print_hexdump(task_bytes, max_bytes=64)


def log_input_output(input_arr, output_arr, label=""):
    """Log input and output arrays side by side."""
    if DEBUG:
        print(f"\n{COLORS['bold']}[INPUT/OUTPUT]{COLORS['endc']} {label}")
        log_numpy_array(input_arr, "Input")
        log_numpy_array(output_arr, "Output")
