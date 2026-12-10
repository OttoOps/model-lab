from __future__ import annotations

import gzip
import os
import threading
from dataclasses import dataclass
from typing import BinaryIO


@dataclass(frozen=True)
class LineSpan:
    offset: int
    length: int


@dataclass(frozen=True)
class FileStat:
    mtime_ns: int
    size: int


def _stat(path: str) -> FileStat:
    st = os.stat(path)
    return FileStat(st.st_mtime_ns, st.st_size)


class LineIndex:
    """Byte offsets of non-blank lines; offsets are in decompressed space for .gz."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.is_gz = path.endswith(".gz")
        self.stat = _stat(path)
        self.spans: list[LineSpan] = []
        self._scan()

    def _open(self) -> BinaryIO:
        if self.is_gz:
            return gzip.open(self.path, "rb")  # type: ignore[return-value]
        return open(self.path, "rb")

    def _scan(self) -> None:
        offset = 0
        with self._open() as f:
            for line in f:
                if line.strip():
                    self.spans.append(LineSpan(offset, len(line)))
                offset += len(line)

    def __len__(self) -> int:
        return len(self.spans)

    def read_line(self, i: int) -> bytes:
        span = self.spans[i]
        with self._open() as f:
            f.seek(span.offset)
            return f.read(span.length).rstrip(b"\r\n")


_cache: dict[str, LineIndex] = {}
_lock = threading.Lock()


def get_index(path: str) -> LineIndex:
    real = os.path.realpath(path)
    with _lock:
        idx = _cache.get(real)
        if idx is not None and idx.stat == _stat(real):
            return idx
        idx = LineIndex(real)
        _cache[real] = idx
        return idx


def invalidate(path: str) -> None:
    with _lock:
        _cache.pop(os.path.realpath(path), None)
