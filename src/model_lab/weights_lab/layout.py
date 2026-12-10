from __future__ import annotations

import ctypes
import fcntl
import math
import os
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType

MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
FICLONE = 0x40049409
COPY_BYTES = 64 * 1024 * 1024
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
STRING, ARRAY, UINT32 = 8, 9, 4

Q = GGMLQuantizationType


class LayoutError(ValueError):
    pass


def n_bytes(dims: tuple[int, ...], qtype: GGMLQuantizationType) -> int:
    """The bytes a tensor of these GGUF dims takes in qtype; dims[0] is the row."""
    block, size = GGML_QUANT_SIZES[qtype]
    if not dims or dims[0] % block:
        raise LayoutError(
            f"rows of {dims[0] if dims else 0} are not whole {qtype.name} blocks"
        )
    return math.prod(dims) // block * size


def _pad(n: int, alignment: int) -> int:
    return -n % alignment


@dataclass(frozen=True)
class Info:
    name: str
    dims: tuple[int, ...]
    qtype: GGMLQuantizationType
    offset: int
    at: int

    @property
    def n_bytes(self) -> int:
        return n_bytes(self.dims, self.qtype)


@dataclass(frozen=True)
class Layout:
    """Where a GGUF file keeps its tensors: the data start, the alignment, and each
    tensor's info, whose type and offset fields sit at `at` and `at + 4`."""

    alignment: int
    data_start: int
    infos: tuple[Info, ...]
    size: int

    @classmethod
    def read(cls, path: Path | str) -> Layout:
        with open(path, "rb") as f:
            return cls._parse(f, os.fstat(f.fileno()).st_size)

    @classmethod
    def _parse(cls, f: BinaryIO, size: int) -> Layout:
        def take(n: int) -> bytes:
            data = f.read(n)
            if len(data) != n:
                raise LayoutError("the GGUF header runs past the end of the file")
            return data

        def u32() -> int:
            return int(struct.unpack("<I", take(4))[0])

        def u64() -> int:
            return int(struct.unpack("<Q", take(8))[0])

        def string() -> bytes:
            return take(u64())

        def skip(vtype: int) -> None:
            if vtype == STRING:
                f.seek(u64(), os.SEEK_CUR)
            elif vtype == ARRAY:
                etype, count = u32(), u64()
                if etype in SCALAR:
                    f.seek(SCALAR[etype] * count, os.SEEK_CUR)
                else:
                    for _ in range(count):
                        skip(etype)
            elif vtype in SCALAR:
                f.seek(SCALAR[vtype], os.SEEK_CUR)
            else:
                raise LayoutError(f"unknown GGUF value type {vtype}")

        if take(4) != MAGIC:
            raise LayoutError("not a GGUF file")
        if u32() != 3:
            raise LayoutError("only GGUF version 3 is supported")
        n_tensors, n_kv = u64(), u64()
        alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key = string()
            vtype = u32()
            if key == b"general.alignment" and vtype == UINT32:
                alignment = u32()
            else:
                skip(vtype)
        if alignment <= 0 or alignment % 8:
            raise LayoutError(f"alignment {alignment} is not a positive multiple of 8")
        infos = []
        for _ in range(n_tensors):
            name = string().decode()
            dims = tuple(u64() for _ in range(u32()))
            at = f.tell()
            raw_type, offset = u32(), u64()
            try:
                qtype = Q(raw_type)
            except ValueError:
                raise LayoutError(f"{name} has unknown type {raw_type}") from None
            infos.append(Info(name, dims, qtype, offset, at))
        end = f.tell()
        data_start = end + _pad(end, alignment)
        layout = cls(alignment, data_start, tuple(infos), size)
        for i in layout.infos:
            if data_start + i.offset + i.n_bytes > size:
                raise LayoutError(f"{i.name} runs past the end of the file")
        return layout

    def by_name(self) -> dict[str, Info]:
        return {i.name: i for i in self.infos}

    def packed(
        self, types: Mapping[str, GGMLQuantizationType] | None = None
    ) -> tuple[dict[str, int], int]:
        """Each tensor's data offset and the file size when the tensors, retyped by
        types, are written in info order, each padded to the alignment."""
        types = types or {}
        unknown = set(types) - {i.name for i in self.infos}
        if unknown:
            raise LayoutError(f"no tensor {sorted(unknown)[0]}")
        offsets: dict[str, int] = {}
        at = 0
        for i in self.infos:
            offsets[i.name] = at
            n = n_bytes(i.dims, types.get(i.name, i.qtype))
            at += n + _pad(n, self.alignment)
        return offsets, self.data_start + at

    def check_canonical(self, f: BinaryIO | None = None) -> None:
        """Refuse a file a rewrite would not reproduce: tensors out of order, gaps,
        or (given the file) padding that is not zero."""
        offsets, size = self.packed()
        for i in self.infos:
            if offsets[i.name] != i.offset:
                raise LayoutError(
                    f"{i.name} is at {i.offset}, a packed file puts it at "
                    f"{offsets[i.name]}; a rewrite would not round-trip"
                )
        if size != self.size:
            raise LayoutError(
                f"the file is {self.size} bytes, a packed file is {size}; "
                "a rewrite would not round-trip"
            )
        if f is None:
            return
        for start, stop in self._pads():
            f.seek(start)
            if any(f.read(stop - start)):
                raise LayoutError(f"padding at {start} is not zero")

    def _pads(self) -> list[tuple[int, int]]:
        gaps = []
        header_end = self.infos[-1].at + 12 if self.infos else self.data_start
        gaps.append((header_end, self.data_start))
        for i in self.infos:
            stop = self.data_start + i.offset + i.n_bytes
            gaps.append((stop, stop + _pad(i.n_bytes, self.alignment)))
        return [(a, b) for a, b in gaps if b > a]


@dataclass(frozen=True)
class Replacement:
    qtype: GGMLQuantizationType
    fd: int
    offset: int


_libc = ctypes.CDLL(None, use_errno=True)
_libc.copy_file_range.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_size_t,
    ctypes.c_uint,
]
_libc.copy_file_range.restype = ctypes.c_ssize_t


def _copy_kernel(src: int, src_at: int, dst: int, dst_at: int, n: int) -> int:
    off_in, off_out = ctypes.c_int64(src_at), ctypes.c_int64(dst_at)
    done = int(
        _libc.copy_file_range(
            src, ctypes.byref(off_in), dst, ctypes.byref(off_out), n, 0
        )
    )
    if done < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return done


def copy_range(src: int, src_at: int, dst: int, dst_at: int, n: int) -> None:
    """Copy n bytes between descriptors in the kernel (copy_file_range), which
    shares extents where the filesystem can, or through memory where it cannot."""
    while n > 0:
        k = min(n, COPY_BYTES)
        try:
            done = _copy_kernel(src, src_at, dst, dst_at, k)
        except OSError:
            done = _copy_slow(src, src_at, dst, dst_at, k)
        if done <= 0:
            raise OSError(f"copy stopped with {n} bytes left")
        src_at, dst_at, n = src_at + done, dst_at + done, n - done


def _copy_slow(src: int, src_at: int, dst: int, dst_at: int, n: int) -> int:
    data = os.pread(src, n, src_at)
    write_all(dst, data, dst_at)
    return len(data)


def write_all(fd: int, data: bytes, at: int) -> None:
    view = memoryview(data)
    while view:
        done = os.pwrite(fd, view, at)
        if done <= 0:
            raise OSError(f"write stopped with {len(view)} bytes left")
        view, at = view[done:], at + done


def clone(src: int, dst: int) -> bool:
    """Make dst a copy of src, as a reflink when possible; True if cloned."""
    try:
        fcntl.ioctl(dst, FICLONE, src)
        return True
    except OSError:
        pass
    need = os.fstat(src).st_size
    vfs = os.fstatvfs(dst)
    free = vfs.f_bavail * vfs.f_frsize
    if free < need:
        raise OSError(f"no room for a snapshot: {free:,} bytes free, it needs {need:,}")
    restore(src, dst)
    return False


def restore(src: int, dst: int) -> None:
    """Make dst hold exactly src's bytes."""
    size = os.fstat(src).st_size
    copy_range(src, 0, dst, 0, size)
    os.ftruncate(dst, size)
    os.fsync(dst)


def rewrite(
    dst: int, src: int, old: Layout, replacements: Mapping[str, Replacement]
) -> tuple[Layout, dict[str, int]]:
    """Write into dst the file src holds (laid out as old) with some tensors replaced,
    retyped and repacked, and return the new layout and each replaced tensor's
    absolute data offset.

    It reads only src, never dst, so running it again after an interruption gives
    the same file. Tensors whose place and bytes do not change are not rewritten.
    """
    types = {name: r.qtype for name, r in replacements.items()}
    offsets, size = old.packed(types)
    header = bytearray(os.pread(src, old.data_start, 0))
    infos = []
    for i in old.infos:
        q = types.get(i.name, i.qtype)
        struct.pack_into("<IQ", header, i.at, int(q), offsets[i.name])
        infos.append(Info(i.name, i.dims, q, offsets[i.name], i.at))
    if size > os.fstat(dst).st_size:
        os.ftruncate(dst, size)
    write_all(dst, bytes(header), 0)
    placed = {}
    for i, new in zip(old.infos, infos, strict=True):
        at = old.data_start + new.offset
        n = new.n_bytes
        r = replacements.get(i.name)
        if r is not None:
            copy_range(r.fd, r.offset, dst, at, n)
            placed[i.name] = at
        elif new.offset != i.offset:
            copy_range(src, old.data_start + i.offset, dst, at, n)
        else:
            continue
        pad = _pad(n, old.alignment)
        if pad:
            write_all(dst, bytes(pad), at + n)
    os.ftruncate(dst, size)
    os.fsync(dst)
    return Layout(old.alignment, old.data_start, tuple(infos), size), placed
