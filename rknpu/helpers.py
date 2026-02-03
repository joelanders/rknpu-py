# SPDX-License-Identifier: GPL-3.0-or-later
"""C type helpers for working with ioctl structs and memory-mapped hardware.

Adapted from tinygrad's runtime/support/c.py. Provides:
  - ioctl wrappers for Linux DRM ioctls
  - Struct/Field classes for defining C structs with explicit byte offsets
  - Byte manipulation utilities (mv, i2b, b2i)
  - Arithmetic helpers (ceildiv, align_up)
"""
import ctypes
import fcntl
import functools
import sys

from ctypes import _SimpleCData
from _ctypes import Array as _CArray


# ---------------------------------------------------------------------------
# Arithmetic helpers
# ---------------------------------------------------------------------------

def ceildiv(a, b):
    """Ceiling integer division: ceildiv(7, 4) == 2."""
    return (a + b - 1) // b


def align_up(val, align):
    """Round *val* up to the next multiple of *align*."""
    return ceildiv(val, align) * align


# ---------------------------------------------------------------------------
# Byte / memoryview helpers
# ---------------------------------------------------------------------------

def i2b(value, size):
    """Convert an int to *size* bytes in system byte order."""
    return value.to_bytes(size, sys.byteorder)


def b2i(data):
    """Convert bytes to an int in system byte order."""
    return int.from_bytes(data, sys.byteorder)


def mv(struct_instance):
    """Return a writable ``memoryview`` over a ctypes struct's raw bytes."""
    return memoryview(struct_instance).cast("B")


# ---------------------------------------------------------------------------
# ioctl helpers
# ---------------------------------------------------------------------------

def do_ioctl(direction, base, nr, struct_type, fd, *args, payload=None, **kwargs):
    """Execute a Linux ioctl and return the (possibly mutated) struct.

    Parameters
    ----------
    direction : int
        0 = none, 1 = write, 2 = read, 3 = read/write.
    base : int
        ioctl base (e.g. ``ord('d')`` for DRM).
    nr : int
        ioctl command number.
    struct_type : ctypes.Structure subclass
        The struct type to allocate (unless *payload* is given).
    fd : int
        Open file descriptor.
    payload : ctypes.Structure instance, optional
        Pre-built struct to use instead of constructing one.
    """
    out = payload or struct_type(*args, **kwargs)
    cmd = (direction << 30) | (ctypes.sizeof(out) << 16) | (base << 8) | nr
    ret = fcntl.ioctl(fd, cmd, out)
    if ret != 0:
        raise RuntimeError(f"ioctl returned {ret}")
    return out


def iowr(base, nr, struct_type):
    """Return a callable that performs a read/write ioctl (``_IOWR``)."""
    if isinstance(base, str):
        base = ord(base)
    return functools.partial(do_ioctl, 3, base, nr, struct_type)


def iow(base, nr, struct_type):
    """Return a callable that performs a write-only ioctl (``_IOW``)."""
    if isinstance(base, str):
        base = ord(base)
    return functools.partial(do_ioctl, 1, base, nr, struct_type)


def ior(base, nr, struct_type):
    """Return a callable that performs a read-only ioctl (``_IOR``)."""
    if isinstance(base, str):
        base = ord(base)
    return functools.partial(do_ioctl, 2, base, nr, struct_type)


# ---------------------------------------------------------------------------
# Struct / Field — define C structs with explicit byte offsets
# ---------------------------------------------------------------------------

class Struct(ctypes.Structure):
    """Base class for C structs backed by a flat byte array.

    Subclasses should set ``_fields_ = [('_mem_', ctypes.c_byte * SIZE)]``
    and attach :class:`Field` descriptors for each logical field.  The
    ``_real_fields_`` list tracks ``(name, type, offset, ...)`` tuples so
    that positional / keyword construction works.
    """

    def __init__(self, *args, **kwargs):
        ctypes.Structure.__init__(self)
        self._objects_ = {}
        for field_name, value in zip(
            (f[0] for f in self._real_fields_), args
        ):
            setattr(self, field_name, value)
        for name, value in kwargs.items():
            setattr(self, name, value)


class Field(property):
    """Property descriptor for accessing a typed field inside a :class:`Struct`.

    Supports both regular typed fields and bit-fields (sub-byte fields).

    Parameters
    ----------
    typ : ctypes type
        The ctypes type of the field (ignored for bit-fields).
    offset : int
        Byte offset within the struct's ``_mem_`` array.
    bit_width : int, optional
        If set, this is a bit-field of *bit_width* bits.
    bit_off : int, optional
        Bit offset within the byte(s) starting at *offset*.
    """

    def __init__(self, typ, offset, bit_width=None, bit_off=0):
        self.offset = offset

        if bit_width is not None:
            byte_size = ceildiv(bit_width + bit_off, 8)
            sl = slice(offset, offset + byte_size)
            mask = (1 << bit_width) - 1
            clear_mask = ~(mask << bit_off)

            def getter(self_):
                return (b2i(mv(self_)[sl]) >> bit_off) & mask

            def setter(self_, value):
                old = b2i(mv(self_)[sl])
                new_val = (old & clear_mask) | ((value & mask) << bit_off)
                mv(self_)[sl] = i2b(new_val, byte_size)

            super().__init__(getter, setter)
        else:
            sl = slice(offset, offset + ctypes.sizeof(typ))

            def _set_with_ref(convert):
                def wrapper(self_, value):
                    if hasattr(value, "_objects") and hasattr(self_, "_objects_"):
                        self_._objects_[offset] = {
                            "_self_": value,
                            **(value._objects or {}),
                        }
                    raw = value if isinstance(value, typ) else convert(value)
                    mv(self_)[sl] = bytes(raw)
                return wrapper

            if issubclass(typ, _CArray):
                if typ._type_ is ctypes.c_char:
                    def getter(self_):
                        return typ.from_buffer(mv(self_)[sl]).value
                else:
                    def getter(self_):
                        return typ.from_buffer(mv(self_)[sl])
                super().__init__(getter, _set_with_ref(lambda v: typ(*v)))
            else:
                def getter(self_):
                    inst = typ.from_buffer(mv(self_)[sl])
                    return inst.value if isinstance(inst, _SimpleCData) else inst
                super().__init__(getter, _set_with_ref(typ))


def make_struct(size, fields):
    """Dynamically create a :class:`Struct` subclass.

    Parameters
    ----------
    size : int
        Total struct size in bytes.
    fields : list of tuples
        Each tuple is ``(name, ctypes_type, offset)`` or
        ``(name, ctypes_type, offset, bit_width, bit_off)``.

    Returns
    -------
    type
        A new :class:`Struct` subclass.
    """
    cls = type(
        "CStruct",
        (Struct,),
        {
            "_fields_": [("_mem_", ctypes.c_byte * size)],
            "_real_fields_": [],
        },
    )
    for field_def in fields:
        name = field_def[0]
        args = field_def[1:]
        setattr(cls, name, Field(*args))
        cls._real_fields_.append(field_def)
    return cls
