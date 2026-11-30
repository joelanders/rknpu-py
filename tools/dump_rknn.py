#!/usr/bin/env python3
"""
Dump .rknn file format to understand register command structure.

Usage:
    python dump_rknn.py path/to/model.rknn
"""
import sys
import struct

def dump_rknn(path):
    """Dump RKNN file structure."""
    with open(path, 'rb') as f:
        data = f.read()

    print(f"=== RKNN File: {path} ===")
    print(f"Total size: {len(data)} bytes ({len(data)/1024:.1f} KB)")
    print()

    # Check for magic/header
    print("First 64 bytes (header):")
    for i in range(0, min(64, len(data)), 16):
        hex_str = ' '.join(f'{b:02x}' for b in data[i:i+16])
        ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in data[i:i+16])
        print(f"  {i:04x}: {hex_str:48s} {ascii_str}")

    print()

    # Search for task structures (40 bytes each)
    # Look for patterns that might be register commands
    print("\nSearching for register command patterns...")

    # Register command format: (op << 48) | (value << 16) | reg
    # Look for sequences of 64-bit values with high bits set (op field)

    found_sequences = []
    for i in range(0, len(data) - 8*10, 8):
        # Check if next 10 values look like register commands
        valid_count = 0
        cmds = []
        for j in range(10):
            if i + j*8 + 8 > len(data):
                break
            val = struct.unpack('<Q', data[i + j*8:i + j*8 + 8])[0]
            op = (val >> 48) & 0xFFFF
            reg = val & 0xFFFF

            # Check if op looks valid (common block IDs)
            valid_ops = [0x0101, 0x0201, 0x0801, 0x1001, 0x2001, 0x4001, 0x8001]

            if op in valid_ops or op == 0:
                valid_count += 1
                cmds.append((op, reg, val))

        if valid_count >= 5:
            found_sequences.append((i, cmds))

    print(f"Found {len(found_sequences)} potential register command sequences")

    if found_sequences:
        print("\nFirst sequence:")
        offset, cmds = found_sequences[0]
        print(f"  Offset: 0x{offset:x}")
        for j, (op, reg, val) in enumerate(cmds[:10]):
            print(f"  [{j}] op=0x{op:04x} reg=0x{reg:04x} val=0x{val:016x}")

    # Look for the specific continuation pattern (all at 0x4104)
    print("\n\nSearching for continuation pattern (0x4104 repeated)...")

    for i in range(0, len(data) - 8*12, 8):
        all_4104 = True
        values = []
        for j in range(12):
            val = struct.unpack('<Q', data[i + j*8:i + j*8 + 8])[0]
            reg = val & 0xFFFF
            values.append(val)
            if reg != 0x4104:  # DPU_LUT_ACCESS_DATA
                all_4104 = False
                break

        if all_4104:
            print(f"\nFound continuation pattern at offset 0x{i:x}:")
            for j, val in enumerate(values[:12]):
                print(f"  [{j:2d}] 0x{val:016x}")

            # Try to decode as LUT entries
            print("\n  Decoded as LUT entries:")
            for j, val in enumerate(values[:12]):
                entry = val & 0xFFFFFFFF
                if entry & 0x80000000:  # Sign bit
                    entry = entry - 0x100000000
                print(f"    [{j:2d}] {entry:11d} (0x{entry:08x})")

            break  # Just show first one

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python dump_rknn.py <model.rknn>")
        sys.exit(1)

    dump_rknn(sys.argv[1])
