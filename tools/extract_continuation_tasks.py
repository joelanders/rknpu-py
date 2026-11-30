#!/usr/bin/env python3
"""
Extract and decode 12-register continuation tasks from RKNN-Lite traces.

Usage:
    python extract_continuation_tasks.py /path/to/trace.log
"""
import sys
import struct
import re
from pathlib import Path

def parse_trace(trace_path):
    """Parse trace log and extract task information."""
    tasks = []
    current_submit = None
    submit_tasks = []

    with open(trace_path, 'r') as f:
        for line in f:
            # Detect SUBMIT
            if "======== SUBMIT #" in line:
                if current_submit is not None and submit_tasks:
                    tasks.append({
                        'submit_num': current_submit,
                        'tasks': submit_tasks,
                    })

                m = re.search(r'SUBMIT #(\d+)', line)
                current_submit = int(m.group(1)) if m else 0
                submit_tasks = []

            # Detect Task entries
            elif "Task[" in line and "regcfg_amount=" in line:
                m = re.search(
                    r'Task\[(\d+)\]: flags=(?:0x[0-9a-fA-F]+)\s+op_idx=(\d+)\s+'
                    r'enable=(?:0x[0-9a-fA-F]+)\s+int_mask=(?:0x[0-9a-fA-F]+)\s+'
                    r'regcfg_amount=(\d+)\s+regcmd=(?:0x[0-9a-fA-F]+)',
                    line
                )
                if m:
                    task_idx = int(m.group(1))
                    op_idx = int(m.group(2))
                    regcfg_amount = int(m.group(3))
                    submit_tasks.append({
                        'idx': task_idx,
                        'op_idx': op_idx,
                        'regcfg_amount': regcfg_amount,
                    })

    # Last submit
    if current_submit is not None and submit_tasks:
        tasks.append({
            'submit_num': current_submit,
            'tasks': submit_tasks,
        })

    return tasks


def find_continuation_tasks(tasks, buffers_dir):
    """Find tasks with regcfg_amount=12 (potential continuations)."""
    continuations = []

    for submit in tasks:
        for task in submit['tasks']:
            if task['regcfg_amount'] == 12:
                continuations.append(task)

    return continuations


def decode_task_binary(buffers_dir, task_idx, submit_num):
    """Decode the binary register commands for a task."""
    # Look for the binary file
    pattern = f"regcmd_s{submit_num}_t{task_idx}.bin"
    bin_path = Path(buffers_dir) / pattern

    if not bin_path.exists():
        return None

    with open(bin_path, 'rb') as f:
        data = f.read()

    # Decode register commands
    cmds = []
    for i in range(0, len(data), 8):
        val = struct.unpack('<Q', data[i:i+8])[0]
        op = (val >> 48) & 0xFFFF
        reg = val & 0xFFFF
        value = (val >> 16) & 0xFFFFFFFF

        block_names = {
            0x0101: "PC",
            0x0201: "CNA",
            0x0801: "CORE",
            0x1001: "DPU",
            0x2001: "DPU_RDMA",
            0x4001: "PPU",
            0x8001: "PPU_RDMA",
        }
        block = block_names.get(op, f"UNK(0x{op:04x})")

        cmds.append({
            'index': i // 8,
            'block': block,
            'op': op,
            'reg': reg,
            'value': value,
        })

    return cmds


def analyze_continuation_pattern(cmds):
    """Analyze the pattern of continuation commands."""
    if not cmds:
        return None

    analysis = {
        'count': len(cmds),
        'blocks': set(),
        'registers': {},
        'unique_patterns': [],
    }

    # Count blocks
    for cmd in cmds:
        analysis['blocks'].add(cmd['block'])

        reg = cmd['reg']
        if reg not in analysis['registers']:
            analysis['registers'][reg] = []
        analysis['registers'][reg].append(cmd['value'])

    # Find patterns
    for reg, values in sorted(analysis['registers'].items()):
        if len(values) > 1:
            analysis['unique_patterns'].append({
                'reg': reg,
                'count': len(values),
                'values': values[:5],  # First 5
            })

    return analysis


def main(trace_path, buffers_dir=None):
    """Main extraction function."""
    trace_path = Path(trace_path)

    if buffers_dir is None:
        # Assume buffers are in the same directory as trace
        buffers_dir = trace_path.parent / "buffers"
    else:
        buffers_dir = Path(buffers_dir)

    print(f"=== Analyzing {trace_path} ===")
    print(f"Buffers: {buffers_dir}")
    print()

    # Parse trace
    tasks = parse_trace(trace_path)
    print(f"Found {len(tasks)} SUBMITs")

    # Find continuation tasks
    continuations = find_continuation_tasks(tasks, buffers_dir)
    print(f"Found {len(continuations)} tasks with regcfg_amount=12")
    print()

    if not continuations:
        print("No continuation tasks found!")
        return

    # Decode first few continuations
    print("=== Decoding Continuation Tasks ===\n")

    for i, task in enumerate(continuations[:5]):
        print(f"--- Task {task['idx']} (op_idx={task['op_idx']}) ---")

        # Find submit number from trace context
        # (This is simplified - would need to track submit context better)
        for submit in tasks:
            if any(t['idx'] == task['idx'] for t in submit['tasks']):
                submit_num = submit['submit_num']
                break
        else:
            submit_num = 0

        cmds = decode_task_binary(buffers_dir, task['idx'], submit_num)

        if cmds is None:
            print("  Binary file not found")
            continue

        analysis = analyze_continuation_pattern(cmds)

        print(f"  Commands: {analysis['count']}")
        print(f"  Blocks: {', '.join(sorted(analysis['blocks']))}")

        if analysis['unique_patterns']:
            print("  Registers with multiple values:")
            for p in analysis['unique_patterns']:
                print(f"    reg=0x{p['reg']:04x}: {p['count']} values")

        print("\n  Command details:")
        for cmd in cmds:
            print(f"    [{cmd['index']:2d}] {cmd['block']:12s} reg=0x{cmd['reg']:04x} value=0x{cmd['value']:08x}")

        print()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python extract_continuation_tasks.py <trace.log> [buffers_dir]")
        sys.exit(1)

    trace_path = sys.argv[1]
    buffers_dir = sys.argv[2] if len(sys.argv) > 2 else None

    main(trace_path, buffers_dir)
