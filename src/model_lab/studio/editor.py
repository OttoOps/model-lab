from __future__ import annotations

import os
from typing import BinaryIO

from .jsonl_index import LineIndex, invalidate

_COPY_CHUNK = 1 << 20


def _copy_range(src: BinaryIO, dst: BinaryIO, start: int, end: int | None) -> None:
    src.seek(start)
    remaining = None if end is None else end - start
    while remaining is None or remaining > 0:
        n = _COPY_CHUNK if remaining is None else min(_COPY_CHUNK, remaining)
        buf = src.read(n)
        if not buf:
            break
        dst.write(buf)
        if remaining is not None:
            remaining -= len(buf)


def splice_write(index: LineIndex, line_no: int, new_line: bytes | None) -> None:
    if index.is_gz:
        raise ValueError("gz files are read-only")
    path = index.path
    span = index.spans[line_no]
    tmp = f"{path}.tmp.{os.getpid()}"
    bak_tmp = f"{path}.tmp.{os.getpid()}.bak"
    try:
        with open(path, "rb") as src, open(tmp, "wb") as dst:
            src.seek(span.offset + span.length - 1)
            had_newline = src.read(1) == b"\n"
            _copy_range(src, dst, 0, span.offset)
            if new_line is not None:
                dst.write(new_line + (b"\n" if had_newline else b""))
            _copy_range(src, dst, span.offset + span.length, None)
            dst.flush()
            os.fsync(dst.fileno())
        os.link(path, bak_tmp)
        os.replace(bak_tmp, path + ".bak")
        os.replace(tmp, path)
    finally:
        for leftover in (tmp, bak_tmp):
            if os.path.exists(leftover):
                os.remove(leftover)
    invalidate(path)


def restore_backup(path: str) -> None:
    bak = path + ".bak"
    if not os.path.exists(bak):
        raise FileNotFoundError(bak)
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        os.link(path, tmp)
        os.replace(bak, path)
        os.replace(tmp, bak)
    finally:
        if os.path.exists(tmp) and os.path.exists(bak):
            os.remove(tmp)
    invalidate(path)
