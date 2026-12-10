from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import numpy as np
import numpy.typing as npt

SPEC_MAGIC = b"WLTAPSP2"
RECORD_MAGIC = b"WLTAPRC1"
GREEDY_MAGIC = b"WLTAPGR1"
TOKENIZE_MAGIC = b"WLTAPTK1"
TOKENS_MAGIC = b"WLTAPTO1"

FLAG_GREEDY = 1
FLAG_REF = 2

RECORD_FIELDS: list[tuple[str, str]] = [
    ("seq", "<u4"),
    ("pos", "<u4"),
    ("target", "<i4"),
    ("logp", "<f4"),
    ("top1", "<i4"),
    ("logp_top1", "<f4"),
    ("top2", "<i4"),
    ("logp_top2", "<f4"),
    ("entropy", "<f4"),
    ("kl_ref_new", "<f4"),
    ("kl_new_ref", "<f4"),
    ("logp_ref_target", "<f4"),
    ("ref_top1", "<i4"),
]

Piece = tuple[str, bool]
Records = npt.NDArray[np.void]


class TapFormatError(ValueError):
    pass


Range = tuple[int, int]


@dataclass(frozen=True)
class TapSeq:
    """Positions in each half-open range are scored against the next token."""

    tokens: tuple[int, ...]
    ranges: tuple[Range, ...]
    greedy: bool = False
    ref: bool = False

    def __post_init__(self) -> None:
        if not self.tokens:
            raise ValueError("empty sequence")
        prev = 0
        for b, e in self.ranges:
            if not prev <= b <= e <= len(self.tokens) - 1:
                raise ValueError(
                    f"score ranges {self.ranges} do not fit {len(self.tokens)} tokens"
                )
            prev = e

    @classmethod
    def span(
        cls,
        tokens: Sequence[int],
        begin: int,
        end: int,
        *,
        greedy: bool = False,
        ref: bool = False,
    ) -> TapSeq:
        return cls(tuple(tokens), ((begin, end),), greedy, ref)

    @property
    def n_scored(self) -> int:
        return sum(e - b for b, e in self.ranges)


def write_tokenize_request(path: Path, docs: Sequence[Sequence[Piece]]) -> None:
    parts = [TOKENIZE_MAGIC, struct.pack("<I", len(docs))]
    for doc in docs:
        parts.append(struct.pack("<I", len(doc)))
        for text, special in doc:
            raw = text.encode()
            parts.append(struct.pack("<BI", int(special), len(raw)))
            parts.append(raw)
    path.write_bytes(b"".join(parts))


def read_tokens(path: Path) -> list[list[int]]:
    data = path.read_bytes()
    if data[:8] != TOKENS_MAGIC:
        raise TapFormatError(f"{path} is not a tap token file")
    (n_docs,) = struct.unpack_from("<I", data, 8)
    off = 12
    docs: list[list[int]] = []
    for _ in range(n_docs):
        (n,) = struct.unpack_from("<I", data, off)
        off += 4
        docs.append(np.frombuffer(data, "<i4", n, off).astype(int).tolist())
        off += 4 * n
    if off != len(data):
        raise TapFormatError(f"{path}: {len(data) - off} trailing bytes")
    return docs


def spec_bytes(seqs: Sequence[TapSeq], watch: Sequence[int], greedy_n: int) -> bytes:
    parts = [
        SPEC_MAGIC,
        struct.pack("<II", len(seqs), len(watch)),
        struct.pack(f"<{len(watch)}i", *watch),
        struct.pack("<I", greedy_n),
    ]
    for s in seqs:
        flags = (FLAG_GREEDY if s.greedy else 0) | (FLAG_REF if s.ref else 0)
        parts.append(struct.pack("<III", len(s.tokens), len(s.ranges), flags))
        parts.append(struct.pack(f"<{2 * len(s.ranges)}I", *chain(*s.ranges)))
        parts.append(np.asarray(s.tokens, dtype="<i4").tobytes())
    return b"".join(parts)


def record_dtype(n_watch: int) -> np.dtype[np.void]:
    fields: list[tuple[str, str] | tuple[str, str, tuple[int]]] = list(RECORD_FIELDS)
    if n_watch:
        fields.append(("watch", "<f4", (n_watch,)))
    return np.dtype(fields)


def read_records(path: Path) -> tuple[list[int], Records]:
    with path.open("rb") as fh:
        head = fh.read(16)
        if head[:8] != RECORD_MAGIC:
            raise TapFormatError(f"{path} is not a tap record file")
        n_watch, size = struct.unpack("<II", head[8:16])
        watch = list(struct.unpack(f"<{n_watch}i", fh.read(4 * n_watch)))
        dtype = record_dtype(n_watch)
        if dtype.itemsize != size:
            raise TapFormatError(
                f"{path}: record size {size}, expected {dtype.itemsize}"
            )
        body = fh.read()
    if len(body) % size:
        raise TapFormatError(f"{path}: truncated record")
    return watch, np.frombuffer(body, dtype)


def read_greedy(path: Path) -> dict[int, list[int]]:
    data = path.read_bytes()
    if data[:8] != GREEDY_MAGIC:
        raise TapFormatError(f"{path} is not a tap greedy file")
    (n,) = struct.unpack_from("<I", data, 8)
    step = 4 + 4 * n
    body = data[12:]
    if len(body) % step:
        raise TapFormatError(f"{path}: truncated greedy record")
    out: dict[int, list[int]] = {}
    for off in range(0, len(body), step):
        (seq,) = struct.unpack_from("<I", body, off)
        out[seq] = np.frombuffer(body, "<i4", n, off + 4).astype(int).tolist()
    return out


def ref_block_bytes(n_vocab: int) -> int:
    return 2 * (2 * ((n_vocab + 1) // 2) + 4)


def perplexity_ref_offset(path: Path) -> tuple[int, int, int, int]:
    with path.open("rb") as fh:
        head = fh.read(20)
    if head[:8] != b"_logits_":
        raise TapFormatError(f"{path} is not a llama-perplexity logits file")
    n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", head[8:20])
    return n_ctx, n_vocab, n_chunk, 20 + 4 * n_ctx * n_chunk


def perplexity_ref_tokens(path: Path) -> list[list[int]]:
    n_ctx, _, n_chunk, _ = perplexity_ref_offset(path)
    with path.open("rb") as fh:
        fh.seek(20)
        flat = np.frombuffer(fh.read(4 * n_ctx * n_chunk), "<i4")
    return [
        flat[i * n_ctx : (i + 1) * n_ctx].astype(int).tolist() for i in range(n_chunk)
    ]
