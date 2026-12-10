from __future__ import annotations

import contextlib
import fcntl
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import wl_kquant
from gguf import quants as gguf_quants
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
from numpy.typing import NDArray

from model_lab.weights_lab import kquant, layout
from model_lab.weights_lab.bytemap import build_bytemap
from model_lab.weights_lab.gguf_io import (
    CHUNK_WEIGHTS,
    ShardSet,
    Tensor,
    _copy_id,
    _index,
    _signals_held,
)
from model_lab.weights_lab.hashing import (
    CHUNK_BYTES,
    DEFAULT_CACHE,
    FileChangedError,
    HashCache,
    sha256_file,
)
from model_lab.weights_lab.layout import Layout, Replacement
from model_lab.weights_lab.profiles import PROFILES, Profile

SCHEMA_VERSION = 2
DEFAULT_PROFILE = "serve-262k"
COPY_BYTES = 64 * 1024 * 1024
LOCK = ".lock"
FROZEN_RE = re.compile(r"(^|\.)ssm_a$|(^|\.)ssm_dt\.bias$")
STOCK_RE = re.compile(r"^per_layer_token_embd\.")
ENTRY_RE = re.compile(r"^(\d+)-[a-z0-9-]+$")
ENGRAM = "per_layer_token_embd.weight"
FLOATS = (GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16)
D_AT = {kquant.Q4_K: 0, kquant.Q5_K: 0, kquant.Q6_K: 208, kquant.Q8_0: 0}
DMIN_AT = {kquant.Q4_K: 2, kquant.Q5_K: 2}
DEQUANT_BYTES = 1 << 22
SNAPSHOTS = "snapshots.json"
UNCHECKED = frozenset({GGMLQuantizationType.NVFP4})
F32 = GGMLQuantizationType.F32
COST_KEYS = (
    "bytes_per_token",
    "gpu_bytes_per_token",
    "cpu_bytes_per_token",
    "gpu_resident_bytes",
    "cpu_resident_bytes",
    "tensor_bytes",
    "file_bytes",
)

Manifest = dict[str, Any]
Stamp = tuple[int, int, int]


class EditRefused(ValueError):
    pass


def _int(value: object, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer):
        raise EditRefused(f"{what} must be an integer, not {value!r}")
    return int(value)


@dataclass(frozen=True)
class BlockChange:
    """New field values for one block; fields left out keep their bytes.

    Codes are stored codes, as `kquant.Blocks` holds them: Q4_K 0..15, Q5_K 0..31,
    Q6_K 0..63 (dequantized as code - 32), Q8_0 -128..127.
    """

    block: int
    d: float | None = None
    dmin: float | None = None
    scales: Mapping[int, int] = field(default_factory=dict)
    mins: Mapping[int, int] = field(default_factory=dict)
    codes: Mapping[int, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"block": int(self.block)}
        if self.d is not None:
            out["d"] = float(self.d)
        if self.dmin is not None:
            out["dmin"] = float(self.dmin)
        for name in ("scales", "mins", "codes"):
            values: Mapping[int, int] = getattr(self, name)
            if values:
                out[name] = {str(int(k)): int(v) for k, v in sorted(values.items())}
        return out


@dataclass(frozen=True)
class LowRank:
    """The delta alpha * a @ b for one matrix: a is (rows, r), b is (r, cols)."""

    a: NDArray[Any]
    b: NDArray[Any]
    alpha: float = 1.0

    @classmethod
    def direction(cls, u: NDArray[Any], v: NDArray[Any], alpha: float) -> LowRank:
        """The rank-1 delta alpha * outer(u, v)."""
        return cls(np.asarray(u).reshape(-1, 1), np.asarray(v).reshape(1, -1), alpha)

    @property
    def rank(self) -> int:
        return int(np.asarray(self.a).shape[1])

    def rows(self, start: int, stop: int) -> NDArray[np.float64]:
        a = np.asarray(self.a, dtype=np.float64)[start:stop]
        out: NDArray[np.float64] = self.alpha * (a @ np.asarray(self.b, np.float64))
        return out


@dataclass(frozen=True)
class _Chunk:
    tensor: str
    start: int
    old: NDArray[np.uint8]
    new: NDArray[np.uint8]


@dataclass
class _Region:
    tensor: str
    file: str
    start: int
    stop: int
    offset: int
    blob_offset: int
    n_bytes: int = 0
    original: Any = field(default_factory=hashlib.sha256)
    edited: Any = field(default_factory=hashlib.sha256)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tensor": self.tensor,
            "file": self.file,
            "blocks": [self.start, self.stop],
            "offset": self.offset,
            "n_bytes": self.n_bytes,
            "blob_offset": self.blob_offset,
            "original_sha256": self.original.hexdigest(),
            "edited_sha256": self.edited.hexdigest(),
        }


def set_sha256(files: Mapping[str, str]) -> str:
    """One hash for a set of files: sha256 of its sorted "name sha256" lines."""
    lines = "".join(f"{name} {files[name]}\n" for name in sorted(files))
    return hashlib.sha256(lines.encode()).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha(data: bytes | NDArray[Any]) -> str:
    return hashlib.sha256(memoryview(np.ascontiguousarray(data))).hexdigest()


def _f16(raw: NDArray[np.uint8], at: int) -> NDArray[np.float16]:
    return np.ascontiguousarray(raw[:, at : at + 2]).view(np.float16).reshape(-1)


def _to_f16(values: NDArray[Any] | float, what: str) -> NDArray[np.float16]:
    given = np.asarray(values).reshape(-1)
    if given.dtype.kind not in "fiu":
        raise EditRefused(f"{what} must be real numbers, not {given.dtype}")
    if not np.isfinite(given).all():
        raise EditRefused(f"{what} is not finite")
    if (given < 0).any():
        raise EditRefused(f"{what} is negative; negative d and dmin are not supported")
    with np.errstate(over="ignore", under="ignore"):
        out = given.astype(np.float64).astype(np.float16)
    _check_scale(out, what)
    return out


def _check_scale(values: NDArray[np.float16], what: str) -> None:
    if not np.isfinite(values).all():
        raise EditRefused(f"{what} is not finite as fp16")
    if (values < 0).any():
        raise EditRefused(f"{what} is negative; negative d and dmin are not supported")


def _guard_scales(
    qtype: GGMLQuantizationType, old: NDArray[Any], new: NDArray[Any]
) -> None:
    """Refuse a changed d or dmin that is negative or not finite."""
    for name, at in (("d", D_AT.get(qtype)), ("dmin", DMIN_AT.get(qtype))):
        if at is None:
            continue
        before, after = _f16(old, at), _f16(new, at)
        changed = before.view(np.uint16) != after.view(np.uint16)
        _check_scale(after[changed], name)


def _check_finite(value: object, where: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise EditRefused(f"{where} is {value}; the delta overflows float64")
    if isinstance(value, Mapping):
        for k, v in value.items():
            _check_finite(v, f"{where}.{k}")


def _private(path: Path) -> BinaryIO:
    """Create path as a new owner-only file, whatever the umask."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)
    return os.fdopen(fd, "wb")


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    with _private(tmp) as raw, io.TextIOWrapper(raw) as f:
        f.write(json.dumps(data, indent=1, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _seq(name: str) -> int | None:
    m = ENTRY_RE.match(name.split(".")[0])
    return int(m.group(1)) if m else None


def _stamp(st: os.stat_result) -> Stamp:
    return st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _totals(paths: Sequence[Path], profile: Profile) -> dict[str, int]:
    totals = build_bytemap(paths, profile).totals()
    return {k: totals[k] for k in COST_KEYS}


def cost_record(
    profile: Profile, before: Mapping[str, int], after: Mapping[str, int]
) -> dict[str, Any]:
    """The change on the Pareto cost axes between two byte-map totals."""
    delta = {k: after[k] - before[k] for k in COST_KEYS}
    return {
        "profile": profile.name,
        "delta_bytes_per_token": delta["bytes_per_token"],
        "delta_vram_bytes": delta["gpu_resident_bytes"],
        "delta": delta,
        "after": dict(after),
    }


def price(
    paths: Sequence[Path], profile: Profile, types: Mapping[str, str]
) -> tuple[dict[str, int], dict[str, int]]:
    """Byte-map totals of a model before and after retyping some of its tensors,
    from the file headers alone: each changed file is repacked as a rewrite would
    write it, so the sizes, offsets and per-token reads are exact."""
    bm = build_bytemap(paths, profile)
    changes: dict[str, dict[str, GGMLQuantizationType]] = defaultdict(dict)
    for r in bm.tensors:
        if r.name in types and types[r.name] != r.ggml_type:
            changes[r.file][r.name] = GGMLQuantizationType[types[r.name]]
    offsets: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for file, retyped in changes.items():
        lay = Layout.read(file)
        lay.check_canonical()
        packed, sizes[file] = lay.packed(retyped)
        offsets |= {n: lay.data_start + at for n, at in packed.items()}
    after = bm.retyped(types, offsets, sizes).totals()
    before = bm.totals()
    return {k: before[k] for k in COST_KEYS}, {k: after[k] for k in COST_KEYS}


class Editor:
    """Zero-byte edits to a working copy, each with a manifest and a revert.

    Every edit keeps each tensor's type and byte size. Each change to the file, an
    edit or a revert, is journaled first: a pending entry under log_dir holds the
    bytes to write, the bytes that undo them, and how to recover, synced to disk
    before the file is touched. The change then writes the file, hashes it, prices
    itself with the byte map, and publishes the entry as `NNNN-<kind>/manifest.json`
    with one rename. An edit refused part way leaves the file untouched. `revert`
    undoes the latest edit still applied and checks that the files hash to that
    edit's parent again. A change that fails after it started writing leaves its
    pending entry, and the editor refuses further changes until `recover()`.

    One editor holds the log and the working copy at a time (flock on both), the
    log is bound to the working copy's inodes, and every change first checks that
    the files still hash to the log's head.

    `extra` lists files that complete the model for the byte map but are not edited,
    such as the engram table passed to the server with `--shard`.
    """

    def __init__(
        self,
        shards: ShardSet,
        log_dir: Path,
        *,
        extra: Sequence[Path] = (),
        profile: str | Profile = DEFAULT_PROFILE,
        hash_cache: Path = DEFAULT_CACHE,
    ) -> None:
        if not shards.writable or not shards.maps:
            raise PermissionError("edits need an open working copy")
        if shards.editor is not None:
            raise EditRefused("this working copy already has an editor")
        self.shards = shards
        self.extra = tuple(Path(p) for p in extra)
        self.hash_cache = Path(hash_cache)
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        parent = self.log_dir.parent.stat()
        if parent.st_uid not in (0, os.getuid()) or (
            parent.st_mode & 0o022 and not parent.st_mode & stat.S_ISVTX
        ):
            raise PermissionError(
                f"{self.log_dir.parent} lets other users rename the log; "
                "put the log in a directory only you can write to"
            )
        st = os.lstat(self.log_dir)
        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"{self.log_dir} is not a directory")
        self.log_id = (st.st_dev, st.st_ino)
        mode = st.st_mode & 0o777
        if mode & 0o077:
            raise PermissionError(
                f"{self.log_dir} is mode {mode:o}; the log holds weight bytes, "
                "so it must be private (0700)"
            )
        self.files = {p.name: p for p in shards.paths}
        if len(self.files) != len(shards.paths):
            raise ValueError("two working-copy files share a name")
        self.ids = {
            p.name: [int(v) for v in ident]
            for p, ident in zip(shards.paths, shards.ids, strict=True)
        }
        self._locks: list[int] = []
        self._converted: list[int] = []
        try:
            self._lock(self.log_dir / LOCK, os.O_RDWR | os.O_CREAT)
            self._lock_shards()
            self.head: dict[str, str] = {}
            self.stamps: dict[str, Stamp] = {}
            self._rehash(set(self.files))
            self.entries = self._load()
            self.pending = self._pending()
            for p in self.pending:
                meta = p / "pending.json"
                if (
                    meta.exists()
                    and json.loads(meta.read_text())["working_copy"] != self.ids
                ):
                    raise ValueError(f"{p} belongs to another working copy")
            if self.entries:
                last = self.entries[-1]
                if last.get("working_copy") != self.ids:
                    raise ValueError(f"{self.log_dir} belongs to another working copy")
                if not self.pending and last["sha256"] != set_sha256(self.head):
                    raise ValueError(
                        f"{self.log_dir} ends at {last['id']}, whose files do not "
                        "match the working copy"
                    )
                recorded = [e["path"] for e in last.get("extra", [])]
                given = [str(p.resolve()) for p in self.extra]
                if "extra" in last and recorded != given:
                    raise ValueError(
                        f"{self.log_dir} ends at {last['id']}, which serves the "
                        f"model with {recorded}, not {given}; open it with that extra"
                    )
            self._check_foreign_snapshots()
            self._sweep_snapshots()
        except BaseException:
            self._unlock()
            raise
        shards.editor = self
        self._last_cost: dict[str, int] | None = None

    @classmethod
    def working_copy(
        cls,
        sources: Sequence[Path],
        work_dir: Path,
        log_dir: Path,
        *,
        extra: Sequence[Path] = (),
        profile: str | Profile = DEFAULT_PROFILE,
        hash_cache: Path = DEFAULT_CACHE,
    ) -> Editor:
        shards = ShardSet.working_copy(sources, work_dir)
        try:
            return cls(
                shards, log_dir, extra=extra, profile=profile, hash_cache=hash_cache
            )
        except BaseException:
            shards.remove()
            raise

    def __enter__(self) -> Editor:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.shards.close()
        finally:
            self._unlock()

    def _lock(self, path: Path, flags: int) -> None:
        fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
        self._locks.append(fd)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EditRefused(f"another editor holds {path}") from None

    def _unlock(self) -> None:
        while self._locks:
            os.close(self._locks.pop())
        if self.shards.editor is self:
            self.shards.editor = None
        if not self._shared(self._converted):
            self.shards.close()

    def _shared(self, fds: list[int]) -> bool:
        """Put each fd back to a shared lock. flock changes a lock by dropping it
        first, so another writer can take the file in between; then this fails."""
        ok = True
        while fds:
            fd = fds.pop()
            if fd not in self.shards.lock_fds:
                continue
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except OSError:
                ok = False
        return ok

    def _lock_shards(self) -> None:
        """Turn the set's shared locks exclusive, which fails while any other
        writable open of the same files, earlier or later, holds its shared lock."""
        if len(self.shards.lock_fds) != len(self.shards.paths):
            raise PermissionError("the working copy holds no locks")
        for path, fd in zip(self.shards.paths, self.shards.lock_fds, strict=True):
            self._converted.append(fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if self._shared(self._converted):
                    raise EditRefused(f"{path} is open for writing elsewhere") from None
                self.shards.close()
                raise EditRefused(
                    f"{path} is open for writing elsewhere, and this working copy "
                    "lost its lock, so it is closed"
                ) from None

    def _load(self) -> list[Manifest]:
        entries = []
        leftovers = []
        for d in self.log_dir.iterdir():
            if d.is_dir() and not d.is_symlink() and ENTRY_RE.match(d.name):
                m = d / "manifest.json"
                if m.exists():
                    entries.append(json.loads(m.read_text()))
                    leftovers += [d / "pending.json", d / "new.bin"]
        if any(p.exists() for p in leftovers):
            _fsync_dir(self.log_dir)
            for p in leftovers:
                p.unlink(missing_ok=True)
        return sorted(entries, key=lambda e: _seq(e["id"]) or 0)

    def _pending(self) -> list[Path]:
        found = [
            d
            for d in self.log_dir.iterdir()
            if d.name.endswith(".pending")
            and _seq(d.name) is not None
            and not d.is_symlink()
        ]
        return sorted(found, key=lambda d: _seq(d.name) or 0)

    @property
    def applied(self) -> list[Manifest]:
        """The edits still applied, oldest first."""
        stack: list[Manifest] = []
        for e in self.entries:
            if e["kind"] == "revert":
                stack.pop()
            else:
                stack.append(e)
        return stack

    def _next_id(self, kind: str) -> str:
        seqs = [s for d in self.log_dir.iterdir() if (s := _seq(d.name)) is not None]
        return f"{max(seqs, default=0) + 1:04d}-{kind}"

    def _hash(self, name: str) -> tuple[str, Stamp]:
        """Hash a working-copy file through a descriptor checked to be the file the
        set opened, so a path swapped in under the same name is refused."""
        path = self.files[name]
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as f:
            if [int(v) for v in _copy_id(fd)] != self.ids[name]:
                raise EditRefused(f"{path} is no longer the file the editor opened")
            before = _stamp(os.fstat(fd))
            digest = hashlib.sha256()
            while chunk := f.read(CHUNK_BYTES):
                digest.update(chunk)
            if _stamp(os.fstat(fd)) != before:
                raise FileChangedError(f"{path} changed while it was hashed")
        return digest.hexdigest(), before

    def _rehash(self, names: set[str]) -> dict[str, str]:
        for n in names:
            self.head[n], self.stamps[n] = self._hash(n)
        return dict(self.head)

    def _check_open(self) -> None:
        if self.shards.editor is not self:
            raise EditRefused("this editor is closed")
        st = os.lstat(self.log_dir)
        if not stat.S_ISDIR(st.st_mode) or (st.st_dev, st.st_ino) != self.log_id:
            raise EditRefused(f"{self.log_dir} was replaced after the editor opened it")

    def _check_ready(self) -> None:
        self._check_open()
        self.pending = self._pending()
        if self.pending:
            raise EditRefused(
                f"{self.pending[0]} is an unfinished change; call recover() first"
            )
        for name, path in self.files.items():
            if _stamp(os.stat(path, follow_symlinks=False)) == self.stamps[name]:
                continue
            digest, stamp = self._hash(name)
            if digest != self.head[name]:
                raise EditRefused(f"{path} changed outside this editor")
            self.stamps[name] = stamp

    def _tensor(
        self, name: str, types: Sequence[GGMLQuantizationType] | None
    ) -> Tensor:
        self._check_open()
        if FROZEN_RE.search(name):
            raise EditRefused(
                f"{name} is not editable (ssm_a and ssm_dt.bias stay stock)"
            )
        if STOCK_RE.search(name):
            raise EditRefused(
                f"{name} is not editable: ADR-0009 keeps the engram table stock"
            )
        t = self.shards.tensor(name)
        if types is not None and t.qtype not in types:
            allowed = ", ".join(q.name for q in types)
            raise EditRefused(f"{name} is {t.qtype.name}; this edit takes {allowed}")
        return t

    def _cost(self, cached: bool = False) -> dict[str, int]:
        if cached and self._last_cost is not None:
            return self._last_cost
        self._last_cost = _totals([*self.shards.paths, *self.extra], self.profile)
        return self._last_cost

    def _cost_record(
        self, before: dict[str, int], after: dict[str, int]
    ) -> dict[str, Any]:
        return cost_record(self.profile, before, after)

    def price(self, types: Mapping[str, str]) -> dict[str, Any]:
        """What retyping these tensors would cost, priced from the headers before
        any bytes are written."""
        before, after = price([*self.shards.paths, *self.extra], self.profile, types)
        return self._cost_record(before, after)

    def _profile_key(self) -> str:
        return hashlib.sha256(repr(self.profile).encode()).hexdigest()

    def _extra_record(self) -> list[dict[str, Any]]:
        return [
            {"path": str(p.resolve()), "size": p.stat().st_size} for p in self.extra
        ]

    def _site(self, t: Tensor, start: int, stop: int, **more: Any) -> dict[str, Any]:
        return {
            "tensor": t.raw.name,
            "type": t.qtype.name,
            "file": self.shards.paths[t.shard].name,
            "blocks": [start, stop],
            **more,
        }

    def _base(self, eid: str, kind: str) -> Manifest:
        return {
            "schema_version": SCHEMA_VERSION,
            "generator": "model_lab.weights_lab.edits",
            "id": eid,
            "kind": kind,
            "created": _now(),
        }

    def _journal(self, pending: Path, manifest: Manifest, recover: Manifest) -> None:
        manifest["working_copy"] = self.ids
        manifest["parent_files"] = dict(self.head)
        _write_json(pending / "pending.json", {**manifest, "recover": recover})
        _fsync_dir(pending)
        _fsync_dir(self.log_dir)

    def _apply(
        self,
        kind: str,
        site: dict[str, Any],
        parameters: dict[str, Any],
        chunks: Iterator[_Chunk],
        report: Callable[[], dict[str, Any]],
        params_npz: Mapping[str, NDArray[Any]] | None = None,
        *,
        guard: bool = True,
        blobs: Mapping[str, bytes] | None = None,
        more: Mapping[str, Any] | None = None,
    ) -> Manifest:
        self._check_ready()
        before = self._cost(cached=True)
        eid = self._next_id(kind)
        pending = self.log_dir / f"{eid}.pending"
        pending.mkdir(mode=0o700)
        regions: list[_Region] = []
        changed_bytes = changed_blocks = 0
        orig_sha, new_sha = hashlib.sha256(), hashlib.sha256()
        try:
            with (
                _private(pending / "original.bin") as orig,
                _private(pending / "new.bin") as new,
            ):
                for c in chunks:
                    t = self.shards.tensor(c.tensor)
                    if guard:
                        _guard_scales(t.qtype, c.old, c.new)
                    diff = c.old != c.new
                    if not diff.any():
                        continue
                    changed_bytes += int(diff.sum())
                    changed_blocks += int(diff.any(axis=1).sum())
                    stop = c.start + c.old.shape[0]
                    last = regions[-1] if regions else None
                    if last is None or last.tensor != c.tensor or last.stop != c.start:
                        last = _Region(
                            tensor=c.tensor,
                            file=self.shards.paths[t.shard].name,
                            start=c.start,
                            stop=c.start,
                            offset=t.raw.data_offset + c.start * t.type_size,
                            blob_offset=orig.tell(),
                        )
                        regions.append(last)
                    old = memoryview(np.ascontiguousarray(c.old))
                    edited = memoryview(np.ascontiguousarray(c.new))
                    last.stop = stop
                    last.n_bytes += c.old.nbytes
                    for h in (last.original, orig_sha):
                        h.update(old)
                    for h in (last.edited, new_sha):
                        h.update(edited)
                    orig.write(old)
                    new.write(edited)
                for f in (orig, new):
                    f.flush()
                    os.fsync(f.fileno())
            artifacts = {"original.bin": orig_sha.hexdigest()}
            if params_npz is not None:
                with _private(pending / "params.npz") as f:
                    np.savez(f, allow_pickle=False, **params_npz)
                artifacts["params.npz"] = sha256_file(pending / "params.npz")
            artifacts |= self._write_blobs(pending, blobs)
            results = report()
            _check_finite(results, "report")
            manifest = self._base(eid, kind) | {
                "site": site,
                "parameters": parameters,
                "report": results,
                "bytes_changed": changed_bytes,
                "blocks_changed": changed_blocks,
                "regions": [r.as_dict() for r in regions],
                "parent": self.applied[-1]["id"] if self.applied else None,
                "parent_sha256": set_sha256(self.head),
                "artifacts": artifacts,
                **(more or {}),
            }
            self._journal(
                pending,
                manifest,
                {
                    "action": "rollback",
                    "kind": "regions",
                    "blob": f"{eid}.pending/original.bin",
                    "blob_sha256": artifacts["original.bin"],
                    "expect": manifest["parent_sha256"],
                },
            )
        except BaseException:
            shutil.rmtree(pending, ignore_errors=True)
            raise
        written = manifest["regions"]
        blob, blob_sha = pending / "new.bin", new_sha.hexdigest()
        return self._commit(
            pending,
            manifest,
            lambda: self._write_regions(written, blob, blob_sha),
            before,
            None,
        )

    def _write_blobs(
        self, pending: Path, blobs: Mapping[str, bytes] | None
    ) -> dict[str, str]:
        out = {}
        for name, data in (blobs or {}).items():
            with _private(pending / name) as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            out[name] = hashlib.sha256(data).hexdigest()
        return out

    def _write_regions(
        self, regions: Sequence[Mapping[str, Any]], blob: Path, blob_sha: str
    ) -> set[str]:
        self._copy_blob(regions, blob, blob_sha)
        return {r["file"] for r in regions}

    def _commit(
        self,
        pending: Path,
        manifest: Manifest,
        write: Callable[[], set[str]],
        before: dict[str, int],
        expect: str | None,
    ) -> Manifest:
        """Make the change with write, which returns the files it changed, and
        publish the entry. The pending entry stays registered until the rename that
        publishes it."""
        self.pending = [pending]
        with _signals_held():
            files = self._rehash(write())
            digest = set_sha256(files)
            if expect is not None and digest != expect:
                raise RuntimeError(
                    f"{manifest['id']} left the files at {digest}, not {expect}"
                )
            parent = manifest.pop("parent_files")
            manifest["files"] = [
                {"name": n, "parent_sha256": parent[n], "sha256": files[n]}
                for n in sorted(files)
            ]
            manifest["sha256"] = digest
            manifest["extra"] = self._extra_record()
            manifest["cost"] = self._cost_record(before, self._cost())
            _write_json(pending / "manifest.json", manifest)
            _fsync_dir(pending)
            final = self.log_dir / manifest["id"]
            pending.rename(final)
            self.pending = []
            self.entries.append(manifest)
            _fsync_dir(self.log_dir)
            for leftover in ("pending.json", "new.bin"):
                (final / leftover).unlink(missing_ok=True)
        return manifest

    def _copy_blob(
        self, regions: Sequence[Mapping[str, Any]], blob: Path, blob_sha: str
    ) -> None:
        """Check the whole blob and every region's extent, then write the regions."""
        with blob.open("rb") as src:
            self._copy_from(regions, src, blob, blob_sha)
        self.shards.flush()

    def _copy_from(
        self,
        regions: Sequence[Mapping[str, Any]],
        src: BinaryIO,
        blob: Path,
        blob_sha: str,
    ) -> None:
        size = os.fstat(src.fileno()).st_size
        for r in regions:
            start, stop = r["blocks"]
            t = self.shards.tensor(r["tensor"])
            n, at = r["n_bytes"], r["blob_offset"]
            if not 0 <= start <= stop <= t.n_blocks:
                raise EditRefused(f"{r['tensor']} has no blocks {start}:{stop}")
            if n != (stop - start) * t.type_size or not 0 <= at <= at + n <= size:
                raise EditRefused(f"{blob} does not hold {r['tensor']} {start}:{stop}")
        digest = hashlib.sha256()
        while chunk := src.read(CHUNK_BYTES):
            digest.update(chunk)
        if digest.hexdigest() != blob_sha:
            raise EditRefused(f"{blob} is damaged: its sha256 does not match")
        for r in regions:
            start, stop = r["blocks"]
            t = self.shards.tensor(r["tensor"])
            step = max(1, COPY_BYTES // t.type_size)
            src.seek(r["blob_offset"])
            for b in range(start, stop, step):
                k = min(step, stop - b)
                data = src.read(k * t.type_size)
                self.shards.write_blocks(r["tensor"], b, data)

    def block(self, tensor: str, changes: Sequence[BlockChange]) -> Manifest:
        """Set d, dmin, sub-block scales and mins, and codes of chosen blocks."""
        t = self._tensor(tensor, kquant.SUPPORTED)
        blocks = [_int(c.block, "block") for c in changes]
        if not changes or len(set(blocks)) != len(blocks):
            raise EditRefused("give each block once, at least one")
        for b in blocks:
            if not 0 <= b < t.n_blocks:
                raise EditRefused(f"block {b} outside 0:{t.n_blocks}")
        ordered = sorted(changes, key=lambda c: int(c.block))

        def chunks() -> Iterator[_Chunk]:
            for c in ordered:
                b = int(c.block)
                old = self.shards.read_blocks(tensor, b, b + 1)
                yield _Chunk(tensor, b, old, _change_block(t, old, c))

        site = self._site(t, int(ordered[0].block), int(ordered[-1].block) + 1)
        params = {"changes": [c.as_dict() for c in ordered]}
        return self._apply("block", site, params, chunks(), lambda: {})

    def tune_scales(
        self,
        tensor: str,
        start: int,
        d: NDArray[Any] | None = None,
        dmin: NDArray[Any] | None = None,
    ) -> Manifest:
        """Set the fp16 super-block d (and dmin) of blocks start.. with every code,
        sub-block scale and min fixed. This is the update an optimizer calls."""
        t = self._tensor(tensor, kquant.SUPPORTED)
        start = _int(start, "start")
        if d is None and dmin is None:
            raise EditRefused("give d, dmin or both")
        if dmin is not None and t.qtype not in DMIN_AT:
            raise EditRefused(f"{t.qtype.name} has no dmin")
        d16 = None if d is None else _to_f16(d, "d")
        dmin16 = None if dmin is None else _to_f16(dmin, "dmin")
        lengths = {len(a) for a in (d16, dmin16) if a is not None}
        if len(lengths) != 1:
            raise EditRefused("d and dmin must cover the same blocks")
        n = lengths.pop()
        if not 0 <= start <= start + n <= t.n_blocks or n == 0:
            raise EditRefused(f"blocks {start}:{start + n} outside 0:{t.n_blocks}")
        stats: dict[str, float] = {"old": 0.0, "change": 0.0}
        step = max(1, CHUNK_WEIGHTS // t.block_size)

        def chunks() -> Iterator[_Chunk]:
            for b in range(start, start + n, step):
                k = min(step, start + n - b)
                old = self.shards.read_blocks(tensor, b, b + k)
                new = old.copy()
                for at, values in (
                    (D_AT[t.qtype], d16),
                    (DMIN_AT.get(t.qtype), dmin16),
                ):
                    if values is not None and at is not None:
                        part = values[b - start : b - start + k]
                        new[:, at : at + 2] = part.view(np.uint8).reshape(k, 2)
                w = self.shards.read_dequantized_blocks(tensor, b, b + k).astype(
                    np.float64
                )
                w_new = wl_kquant.dequantize(new.reshape(-1), int(t.qtype)).astype(
                    np.float64
                )
                stats["old"] += float(np.dot(w, w))
                stats["change"] += float(np.dot(w_new - w, w_new - w))
                yield _Chunk(tensor, b, old, new)

        def report() -> dict[str, Any]:
            old = stats["old"] ** 0.5
            change = stats["change"] ** 0.5
            return {
                "value_change_l2": change,
                "relative_value_change": change / old if old else None,
            }

        arrays = {k: v for k, v in (("d", d16), ("dmin", dmin16)) if v is not None}
        params = {
            "start": start,
            "n_blocks": n,
            "fields": sorted(arrays),
            **{f"{k}_sha256": _sha(v) for k, v in arrays.items()},
        }
        site = self._site(t, start, start + n)
        return self._apply("scale-tune", site, params, chunks(), report, arrays)

    def set_f32(self, tensor: str, values: NDArray[Any], start: int = 0) -> Manifest:
        """Set elements start.. of an F32 tensor, such as a router (`ffn_gate_inp`)
        or a norm, in the file's flat order."""
        t = self._tensor(tensor, (F32,))
        start = _int(start, "start")
        v = np.asarray(values, dtype=np.float32).reshape(-1)
        if not np.isfinite(v).all():
            raise EditRefused("values must be finite")
        n = v.size
        if n == 0 or not 0 <= start <= start + n <= t.n_blocks:
            raise EditRefused(f"elements {start}:{start + n} outside 0:{t.n_blocks}")
        old = self.shards.read_blocks(tensor, start, start + n)
        new = np.ascontiguousarray(v.astype("<f4")).view(np.uint8).reshape(n, 4)
        before = old.view("<f4").reshape(-1).astype(np.float64)
        change = v.astype(np.float64) - before

        def report() -> dict[str, Any]:
            norm = float(np.linalg.norm(before))
            l2 = float(np.linalg.norm(change))
            return {
                "value_change_l2": l2,
                "relative_value_change": l2 / norm if norm else None,
                "max_abs_change": float(np.abs(change).max()),
                "elements_changed": int((change != 0).sum()),
            }

        params = {"start": start, "n": n, "values_sha256": _sha(v)}
        site = self._site(t, start, start + n)
        chunk = _Chunk(tensor, start, old, new)
        return self._apply("f32", site, params, iter([chunk]), report, {"values": v})

    def fold(self, tensor: str, delta: LowRank, expert: int | None = None) -> Manifest:
        """Add a low-rank or direction delta to one matrix and re-encode it on the
        tensor's existing grid, scales fixed.

        The matrix is the whole tensor when it is 2-D, or one expert's slice of a 3-D
        expert tensor. The report gives how much of the delta survived rounding:
        `surviving_fraction` is <applied, intended> / |intended|^2, and
        `residual_fraction` is |applied - intended| / |intended|.
        """
        t = self._tensor(tensor, kquant.SUPPORTED)
        expert = None if expert is None else _int(expert, "expert")
        shape = tuple(reversed(t.raw.shape))
        if len(shape) == 3:
            if expert is None or not 0 <= expert < shape[0]:
                raise EditRefused(f"{tensor} has {shape[0]} experts; name one")
            rows, cols = shape[1], shape[2]
            base = expert * rows * cols // t.block_size
        elif len(shape) == 2:
            if expert is not None:
                raise EditRefused(f"{tensor} is not an expert tensor")
            rows, cols = shape
            base = 0
        else:
            raise EditRefused(f"{tensor} has shape {shape}; fold takes 2-D or 3-D")
        a = np.asarray(delta.a)
        b = np.asarray(delta.b)
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rows or b.shape[1] != cols:
            raise EditRefused(
                f"delta is {a.shape} @ {b.shape}; the matrix is {(rows, cols)}"
            )
        if a.shape[1] != b.shape[0]:
            raise EditRefused(f"delta factors {a.shape} and {b.shape} do not chain")
        if not (
            np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(delta.alpha)
        ):
            raise EditRefused("delta must be finite")
        per_row = cols // t.block_size
        step = max(1, CHUNK_WEIGHTS // cols)
        stats = dict.fromkeys(
            ("dot", "intended", "applied", "residual", "weights"), 0.0
        )

        def chunks() -> Iterator[_Chunk]:
            for r0 in range(0, rows, step):
                r1 = min(r0 + step, rows)
                start = base + r0 * per_row
                stop = base + r1 * per_row
                old = self.shards.read_blocks(tensor, start, stop)
                w = self.shards.read_dequantized_blocks(tensor, start, stop)
                w64 = w.astype(np.float64).reshape(r1 - r0, cols)
                dw = delta.rows(r0, r1)
                new = wl_kquant.requantize(
                    old.reshape(-1), int(t.qtype), (w64 + dw).reshape(-1)
                )
                applied = (
                    wl_kquant.dequantize(new, int(t.qtype))
                    .astype(np.float64)
                    .reshape(w64.shape)
                    - w64
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    stats["dot"] += float(np.sum(applied * dw))
                    stats["intended"] += float(np.sum(dw * dw))
                    stats["applied"] += float(np.sum(applied * applied))
                    stats["residual"] += float(np.sum((applied - dw) ** 2))
                stats["weights"] += int(np.count_nonzero(applied))
                yield _Chunk(tensor, start, old, new.reshape(old.shape))

        def report() -> dict[str, Any]:
            intended = stats["intended"]
            if intended == 0:
                raise EditRefused("the delta is zero")
            return {
                "intended_l2": intended**0.5,
                "applied_l2": stats["applied"] ** 0.5,
                "surviving_fraction": stats["dot"] / intended,
                "residual_fraction": (stats["residual"] / intended) ** 0.5,
                "weights_changed": int(stats["weights"]),
                "weights": rows * cols,
            }

        site = self._site(
            t, base, base + rows * per_row, expert=expert, matrix=[rows, cols]
        )
        params: dict[str, Any] = {"rank": int(a.shape[1]), "alpha": float(delta.alpha)}
        arrays = {
            "a": a.astype(np.float64),
            "b": b.astype(np.float64),
            "alpha": np.array(delta.alpha, dtype=np.float64),
        }
        params["delta_sha256"] = _sha(
            np.concatenate([arrays["a"].ravel(), arrays["b"].ravel()])
        )
        return self._apply("fold", site, params, chunks(), report, arrays)

    def revert(self, edit_id: str | None = None) -> Manifest:
        """Undo the latest edit still applied and check the files hash to its parent."""
        self._check_ready()
        applied = self.applied
        if not applied:
            raise EditRefused("no edit to revert")
        top = applied[-1]
        if edit_id is not None and edit_id != top["id"]:
            raise EditRefused(
                f"{edit_id} is not the latest applied edit; revert {top['id']} first"
            )
        if top["sha256"] != set_sha256(self.head):
            raise EditRefused(f"the working copy no longer matches {top['id']}")
        if top["kind"] == "shard-swap":
            return self._revert_swap(top)
        if top.get("tensors"):
            self._check_tensors(top["tensors"], "edited_sha256")
        else:
            self._check_regions(top["regions"], "edited_sha256")
        blob = self.log_dir / top["id"] / "original.bin"
        blob_sha = top["artifacts"]["original.bin"]
        if sha256_file(blob) != blob_sha:
            raise EditRefused(f"{blob} is damaged: its sha256 does not match")
        before = self._cost(cached=True)
        eid = self._next_id("revert")
        pending = self.log_dir / f"{eid}.pending"
        pending.mkdir(mode=0o700)
        manifest = self._base(eid, "revert") | {
            "reverts": top["id"],
            "bytes_changed": top["bytes_changed"],
            "blocks_changed": top["blocks_changed"],
            "regions": top["regions"],
            "parent": top["id"],
            "parent_sha256": set_sha256(self.head),
        }
        rec: dict[str, Any] = {
            "action": "finish",
            "kind": "regions",
            "before": before,
            "profile": self._profile_key(),
            "blob": f"{top['id']}/original.bin",
            "blob_sha256": blob_sha,
            "expect": top["parent_sha256"],
        }
        snapshots: list[dict[str, Any]] = []
        try:
            if top.get("tensors"):
                manifest["tensors"] = top["tensors"]
                snapshots = self._snapshots(pending, top["tensors"])
                rec |= {
                    "kind": "resize",
                    "snapshots": snapshots,
                    "replacements": [
                        {
                            "file": t["file"],
                            "tensor": t["tensor"],
                            "type": t["type"],
                            "blob_offset": t["blob_offset"],
                        }
                        for t in top["tensors"]
                    ],
                }
            self._journal(pending, manifest, rec)
        except BaseException:
            self._drop_snapshots(snapshots)
            shutil.rmtree(pending, ignore_errors=True)
            raise
        return self._finish(pending, manifest, rec, before)

    def _finish(
        self,
        pending: Path,
        manifest: Manifest,
        rec: Mapping[str, Any],
        before: dict[str, int],
    ) -> Manifest:
        """Publish a journaled change by redoing it from its journal."""
        kind = rec.get("kind", "regions")
        expect = rec.get("expect")
        write: Callable[[], set[str]]
        if kind == "swap":
            extra = tuple(Path(p) for p in rec["extra_after"])

            def write() -> set[str]:
                self.extra = extra
                return set()

        else:
            blob = self.log_dir / rec["blob"]
            if kind == "resize":
                reps = rec["replacements"]
                snaps = rec["snapshots"]

                def write() -> set[str]:
                    return self._write_resized(snaps, reps, blob, rec["blob_sha256"])

            else:
                regions = manifest["regions"]

                def write() -> set[str]:
                    return self._write_regions(regions, blob, rec["blob_sha256"])

        out = self._commit(pending, manifest, write, before, expect)
        self._drop_snapshots(rec.get("snapshots", []), self.log_dir / out["id"])
        return out

    def _check_regions(self, regions: Sequence[Mapping[str, Any]], key: str) -> None:
        for r in regions:
            start, stop = r["blocks"]
            step = max(1, COPY_BYTES // self.shards.tensor(r["tensor"]).type_size)
            digest = hashlib.sha256()
            for b in range(start, stop, step):
                part = self.shards.read_blocks(r["tensor"], b, min(b + step, stop))
                digest.update(memoryview(part))
            if digest.hexdigest() != r[key]:
                raise EditRefused(
                    f"{r['tensor']} blocks {start}:{stop} changed since the edit"
                )

    def _check_tensors(self, tensors: Sequence[Mapping[str, Any]], key: str) -> None:
        for t in tensors:
            if self._tensor_sha(self.shards, t["tensor"]) != t[key]:
                raise EditRefused(f"{t['tensor']} changed since the edit")

    @staticmethod
    def _tensor_sha(shards: ShardSet, name: str) -> str:
        digest = hashlib.sha256()
        for part in _parts(shards, name):
            digest.update(memoryview(part))
        return digest.hexdigest()

    def recover(self) -> list[Path]:
        """Settle changes that stopped part way, newest first.

        An edit is rolled back and the entry is set aside as `<id>.abandoned`: its
        original bytes go back over every region, a retyping edit's file comes back
        from the snapshot taken before it, and an engram swap is dropped. A revert is
        finished and published. Each step rewrites whole regions or whole files from
        the journal, so it is safe to repeat after a second interruption.
        """
        self._check_open()
        done = []
        for p in reversed(self._pending()):
            meta = p / "pending.json"
            if meta.exists():
                manifest = json.loads(meta.read_text())
                if manifest["working_copy"] != self.ids:
                    raise EditRefused(f"{p.name} belongs to another working copy")
                rec = manifest.pop("recover")
                if rec["action"] == "finish":
                    if rec.get("profile", self._profile_key()) != self._profile_key():
                        raise EditRefused(
                            f"{p.name} was priced under another profile; recover it "
                            "with the profile it was made under"
                        )
                    before = rec.get("before") or self._cost(cached=True)
                    self._finish(p, manifest, rec, before)
                    done.append(self.log_dir / manifest["id"])
                    continue
                self.pending = [p]
                self._roll_back(manifest, rec)
            target = p.with_suffix(".abandoned")
            p.rename(target)
            _fsync_dir(self.log_dir)
            self._drop_stray(target)
            done.append(target)
        self.pending = []
        return done

    def _roll_back(self, manifest: Manifest, rec: Mapping[str, Any]) -> None:
        kind = rec.get("kind", "regions")
        if kind == "swap":
            self.extra = tuple(Path(p) for p in rec["extra_before"])
            self._last_cost = None
            return
        if kind == "resize":
            changed = set()
            for snap in rec["snapshots"]:
                src = self._open_snapshot(snap)
                try:
                    i = self._shard_of(snap["file"])
                    layout.restore(src, self.shards.fd(i))
                    self.shards.reload(i)
                finally:
                    os.close(src)
                changed.add(snap["file"])
        else:
            blob = self.log_dir / rec["blob"]
            self._copy_blob(manifest["regions"], blob, rec["blob_sha256"])
            changed = {r["file"] for r in manifest["regions"]}
        if set_sha256(self._rehash(changed)) != rec["expect"]:
            raise RuntimeError(
                f"recovering {manifest['id']} did not restore its parent"
            )
        self._last_cost = None

    def graft(
        self, donor: Path | Sequence[Path], tensors: str | Sequence[str]
    ) -> Manifest:
        """Copy whole tensors from a donor GGUF, such as a requantization from BF16.

        A tensor may change type, which changes the file's size: the file is then
        rewritten in place from a snapshot taken first (a reflink where the
        filesystem allows), with every later tensor moved. The donor's tensors must
        have the same shapes.
        """
        names = [tensors] if isinstance(tensors, str) else list(tensors)
        return self._graft(donor, names, "graft", {}, None)

    def _graft(
        self,
        donor: Path | Sequence[Path] | ShardSet,
        names: Sequence[str],
        kind: str,
        params: dict[str, Any],
        blobs: Mapping[str, bytes] | None,
    ) -> Manifest:
        if not names or len(set(names)) != len(names):
            raise EditRefused("give each tensor once, at least one")
        if isinstance(donor, ShardSet):
            opened: contextlib.AbstractContextManager[ShardSet] = (
                contextlib.nullcontext(donor)
            )
        else:
            opened = _locked_donor(
                [Path(donor)]
                if isinstance(donor, str | Path)
                else [Path(p) for p in donor]
            )
        with opened as src:
            paths = src.paths
            pairs = [(self._tensor(n, None), self._donor(src, n)) for n in names]
            pairs.sort(key=lambda p: (p[0].shard, p[0].raw.data_offset))
            site = {
                "tensors": [
                    {
                        "tensor": t.raw.name,
                        "file": self.shards.paths[t.shard].name,
                        "shape": list(t.raw.shape),
                        "type": t.qtype.name,
                        "new_type": d.qtype.name,
                    }
                    for t, d in pairs
                ],
                "donor": {
                    "files": [
                        {"path": str(p.resolve()), "size": p.stat().st_size}
                        for p in paths
                    ],
                    "tensor_sha256": {
                        t.raw.name: self._tensor_sha(src, t.raw.name) for t, _ in pairs
                    },
                },
            }
            types = {t.raw.name: d.qtype.name for t, d in pairs}
            self._check_room(sum(t.raw.n_bytes + d.raw.n_bytes for t, d in pairs))
            if all(t.qtype == d.qtype for t, d in pairs):
                more = {"price": self.price(types)}
                return self._apply(
                    kind,
                    site,
                    params,
                    self._graft_chunks(src, pairs),
                    lambda: {},
                    guard=False,
                    blobs=blobs,
                    more=more,
                )
            return self._apply_resize(kind, site, params, src, pairs, types, blobs)

    def _donor(self, src: ShardSet, name: str) -> Tensor:
        t = self.shards.tensor(name)
        try:
            d = src.tensor(name)
        except KeyError:
            raise EditRefused(f"the donor has no {name}") from None
        if d.raw.shape != t.raw.shape:
            raise EditRefused(
                f"{name} is {list(t.raw.shape)} here, {list(d.raw.shape)} in the donor"
            )
        for part in _parts(src, name):
            _check_donor(d.qtype, part, name)
        return d

    def _graft_chunks(
        self, src: ShardSet, pairs: Sequence[tuple[Tensor, Tensor]]
    ) -> Iterator[_Chunk]:
        for t, _ in pairs:
            name = t.raw.name
            step = max(1, COPY_BYTES // t.type_size)
            for b in range(0, t.n_blocks, step):
                k = min(step, t.n_blocks - b)
                old = self.shards.read_blocks(name, b, b + k)
                yield _Chunk(name, b, old, src.read_blocks(name, b, b + k))

    def _check_room(self, n: int) -> None:
        vfs = os.statvfs(self.log_dir)
        free = vfs.f_bavail * vfs.f_frsize
        if free < n:
            raise EditRefused(
                f"{self.log_dir} has {free:,} bytes free; the journal needs {n:,}"
            )

    def _apply_resize(
        self,
        kind: str,
        site: dict[str, Any],
        params: dict[str, Any],
        src: ShardSet,
        pairs: Sequence[tuple[Tensor, Tensor]],
        types: Mapping[str, str],
        blobs: Mapping[str, bytes] | None,
    ) -> Manifest:
        self._check_ready()
        before = self._cost(cached=True)
        quote = self.price(types)
        eid = self._next_id(kind)
        pending = self.log_dir / f"{eid}.pending"
        pending.mkdir(mode=0o700)
        snapshots: list[dict[str, Any]] = []
        try:
            new_at = self._packed(types)
            records: list[dict[str, Any]] = []
            orig_sha, new_sha = hashlib.sha256(), hashlib.sha256()
            with (
                _private(pending / "original.bin") as orig,
                _private(pending / "new.bin") as new,
            ):
                for t, d in pairs:
                    name = t.raw.name
                    rec: dict[str, Any] = {
                        "tensor": name,
                        "file": self.shards.paths[t.shard].name,
                        "shape": list(t.raw.shape),
                        "type": t.qtype.name,
                        "new_type": d.qtype.name,
                        "n_bytes": t.raw.n_bytes,
                        "new_n_bytes": d.raw.n_bytes,
                        "offset": t.raw.data_offset,
                        "new_offset": new_at[name],
                        "blob_offset": orig.tell(),
                        "new_blob_offset": new.tell(),
                    }
                    for shards, f, total, key in (
                        (self.shards, orig, orig_sha, "original_sha256"),
                        (src, new, new_sha, "edited_sha256"),
                    ):
                        digest = hashlib.sha256()
                        for part in _parts(shards, name):
                            view = memoryview(np.ascontiguousarray(part))
                            for h in (digest, total):
                                h.update(view)
                            f.write(view)
                        rec[key] = digest.hexdigest()
                    records.append(rec)
                for f in (orig, new):
                    f.flush()
                    os.fsync(f.fileno())
            artifacts = {"original.bin": orig_sha.hexdigest()}
            artifacts |= self._write_blobs(pending, blobs)
            snapshots = self._snapshots(pending, records)
            manifest = self._base(eid, kind) | {
                "site": site,
                "parameters": params,
                "report": {},
                "bytes_changed": sum(r["new_n_bytes"] for r in records),
                "blocks_changed": sum(d.raw.n_bytes // d.type_size for _, d in pairs),
                "regions": [],
                "tensors": records,
                "parent": self.applied[-1]["id"] if self.applied else None,
                "parent_sha256": set_sha256(self.head),
                "artifacts": artifacts,
                "price": quote,
            }
            reps = [
                {
                    "file": r["file"],
                    "tensor": r["tensor"],
                    "type": r["new_type"],
                    "blob_offset": r["new_blob_offset"],
                }
                for r in records
            ]
            self._journal(
                pending,
                manifest,
                {
                    "action": "rollback",
                    "kind": "resize",
                    "snapshots": snapshots,
                    "expect": manifest["parent_sha256"],
                },
            )
        except BaseException:
            self._drop_snapshots(snapshots)
            shutil.rmtree(pending, ignore_errors=True)
            raise
        blob, blob_sha = pending / "new.bin", new_sha.hexdigest()
        out = self._commit(
            pending,
            manifest,
            lambda: self._write_resized(snapshots, reps, blob, blob_sha),
            before,
            None,
        )
        self._drop_snapshots(snapshots, self.log_dir / out["id"])
        return out

    def _shard_of(self, file: str) -> int:
        for i, p in enumerate(self.shards.paths):
            if p.name == file:
                return i
        raise EditRefused(f"no working-copy file {file}")

    def _packed(self, types: Mapping[str, str]) -> dict[str, int]:
        """Each retyped tensor's absolute data offset once its file is repacked."""
        out: dict[str, int] = {}
        by_file: dict[int, dict[str, GGMLQuantizationType]] = defaultdict(dict)
        for name, q in types.items():
            by_file[self.shards.tensor(name).shard][name] = GGMLQuantizationType[q]
        for i, changes in by_file.items():
            fd = self.shards.fd(i)
            lay = Layout.read(f"/proc/self/fd/{fd}")
            with open(f"/proc/self/fd/{fd}", "rb") as f:
                try:
                    lay.check_canonical(f)
                except layout.LayoutError as e:
                    raise EditRefused(f"{self.shards.paths[i].name}: {e}") from None
            packed, _ = lay.packed(changes)
            out |= {n: lay.data_start + packed[n] for n in changes}
        return out

    def _snapshots(
        self, pending: Path, tensors: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Copy each file the change rewrites next to it, as a reflink where the
        filesystem allows, before anything is journaled. Each snapshot's identity
        goes into the pending entry before any bytes go into the snapshot, so
        nothing is ever deleted by its name alone."""
        eid = pending.name.removesuffix(".pending")
        self.shards.flush()
        made: list[dict[str, Any]] = []
        try:
            for file in dict.fromkeys(t["file"] for t in tensors):
                path = self.files[file]
                name = f".{eid}.{file}.snapshot"
                dir_fd = os.open(
                    path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                )
                try:
                    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
                    fd = os.open(name, flags, 0o600, dir_fd=dir_fd)
                    snap = {"file": file, "snapshot": name, "id": list(_copy_id(fd))}
                    made.append(snap)
                    try:
                        _write_json(pending / SNAPSHOTS, {"snapshots": made})
                        _fsync_dir(pending)
                        _fsync_dir(self.log_dir)
                        snap["cloned"] = layout.clone(
                            self.shards.fd(self._shard_of(file)), fd
                        )
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
        except BaseException:
            self._drop_snapshots(made)
            raise
        return made

    def _open_snapshot(self, snap: Mapping[str, Any]) -> int:
        path = self.files[snap["file"]].parent / snap["snapshot"]
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        if list(_copy_id(fd)) != snap["id"]:
            os.close(fd)
            raise EditRefused(f"{path} is not the snapshot the journal took")
        return fd

    def _drop_snapshots(
        self, snapshots: Sequence[Mapping[str, Any]], entry: Path | None = None
    ) -> None:
        """Delete the snapshots that are still the files the journal took, then
        the entry's record of them."""
        for snap in snapshots:
            path = self.files[snap["file"]].parent / snap["snapshot"]
            try:
                fd = self._open_snapshot(snap)
            except (FileNotFoundError, EditRefused):
                continue
            os.close(fd)
            path.unlink()
        if entry is not None:
            (entry / SNAPSHOTS).unlink(missing_ok=True)

    def _drop_stray(self, entry: Path) -> None:
        """Delete the snapshots entry recorded taking."""
        record = entry / SNAPSHOTS
        if record.exists():
            self._drop_snapshots(json.loads(record.read_text())["snapshots"], entry)

    def _check_foreign_snapshots(self) -> None:
        """Refuse a working copy that holds another log's unsettled change: a
        whole-file restore of it would erase anything edited here meanwhile."""
        mine = {
            snap["snapshot"]
            for d in self.log_dir.iterdir()
            if (d / SNAPSHOTS).exists()
            for snap in json.loads((d / SNAPSHOTS).read_text())["snapshots"]
        }
        for file, path in self.files.items():
            for p in path.parent.glob(f".*.{glob.escape(file)}.snapshot"):
                if p.name not in mine:
                    raise EditRefused(
                        f"{p} holds another log's unsettled change to {file}; settle "
                        "it from that log (restore_snapshots, then recover) first"
                    )

    def _sweep_snapshots(self) -> None:
        """Delete the snapshots of this log's published and abandoned changes."""
        for d in self.log_dir.iterdir():
            if not d.name.endswith(".pending") and _seq(d.name) is not None:
                self._drop_stray(d)

    def _write_resized(
        self,
        snapshots: Sequence[Mapping[str, Any]],
        replacements: Sequence[Mapping[str, Any]],
        blob: Path,
        blob_sha: str,
    ) -> set[str]:
        """Rewrite each snapshotted file with its tensors replaced from blob."""
        if sha256_file(blob) != blob_sha:
            raise EditRefused(f"{blob} is damaged: its sha256 does not match")
        bfd = os.open(blob, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            for snap in snapshots:
                src = self._open_snapshot(snap)
                try:
                    old = Layout.read(f"/proc/self/fd/{src}")
                    old.check_canonical()
                    reps = {
                        r["tensor"]: Replacement(
                            GGMLQuantizationType[r["type"]], bfd, r["blob_offset"]
                        )
                        for r in replacements
                        if r["file"] == snap["file"]
                    }
                    i = self._shard_of(snap["file"])
                    layout.rewrite(self.shards.fd(i), src, old, reps)
                    self.shards.reload(i)
                finally:
                    os.close(src)
        finally:
            os.close(bfd)
        return {s["file"] for s in snapshots}

    def requant(
        self, plan: Path | Mapping[str, Any], donor: Path | Sequence[Path]
    ) -> Manifest:
        """Graft a requant plan's target tensors from the file its command wrote.

        The donor must hold each target in the type the plan gives it, so a tensor
        llama-quantize fell back on, or a donor from another plan, is refused.
        """
        if isinstance(plan, Mapping):
            data = dict(plan)
            raw = (json.dumps(data, indent=1, sort_keys=True) + "\n").encode()
        else:
            raw = Path(plan).read_bytes()
            data = json.loads(raw)
        if data.get("generator") != "model_lab.weights_lab.requant":
            raise EditRefused("not a requant plan")
        if data["profile"] != self.profile.name:
            raise EditRefused(
                f"the plan is priced under {data['profile']}, this editor under "
                f"{self.profile.name}"
            )
        paths = (
            [Path(donor)] if isinstance(donor, str | Path) else [Path(p) for p in donor]
        )
        wrote = Path(data["output"]["path"]).resolve()
        if [p.resolve() for p in paths] != [wrote]:
            raise EditRefused(
                f"the plan's donor is the file its command wrote, {wrote}"
            )
        quote = self.price({n: data["types"][n] for n in data["targets"]})
        if quote != data["cost"]:
            raise EditRefused(
                "this working copy prices the plan differently from the plan; "
                "plan it again against this copy"
            )
        params = {
            "plan_sha256": hashlib.sha256(raw).hexdigest(),
            "changes": data["changes"],
            "imatrix": data["imatrix"],
            "source": data["source"],
            "command": data["command"],
        }
        with _locked_donor(paths) as src:
            for name in data["targets"]:
                want = data["types"][name]
                try:
                    got = src.tensor(name).qtype.name
                except KeyError:
                    raise EditRefused(f"the donor has no {name}") from None
                if got != want:
                    raise EditRefused(
                        f"the donor holds {name} as {got}; the plan wants {want}"
                    )
            return self._graft(
                src, data["targets"], "requant", params, {"plan.json": raw}
            )

    def swap_shard(self, new: Path) -> Manifest:
        """Serve the engram table from another file, such as the IQ4_NL shard 2 or
        the BF16 shard 3, in place of the one in `extra`. Nothing in the working
        copy changes; the cost is the byte map with the other table."""
        self._check_ready()
        new = Path(new)
        k, _ = self._engram()
        old = self.extra[k]
        old_type = _engram_type(old)
        new_type = _engram_type(new)
        if new.resolve() == old.resolve():
            raise EditRefused(f"{new} already serves the engram table")
        shape_old = _index(old, str(old))[0].shape
        shape_new = _index(new, str(new))[0].shape
        if shape_old != shape_new:
            raise EditRefused(
                f"{new} holds a {list(shape_new)} table, not {list(shape_old)}"
            )
        cache = HashCache(self.hash_cache)
        after = list(self.extra)
        after[k] = new
        quote = self._cost_record(
            self._cost(cached=True),
            _totals([*self.shards.paths, *after], self.profile),
        )
        site = {
            "tensor": ENGRAM,
            "role": "engram",
            "from": _file_record(old, old_type, cache),
            "to": _file_record(new, new_type, cache),
        }
        return self._swap("shard-swap", site, after, quote, {})

    def _swap(
        self,
        kind: str,
        site: dict[str, Any],
        after: Sequence[Path],
        quote: dict[str, Any] | None,
        more: dict[str, Any],
    ) -> Manifest:
        before = self._cost(cached=True)
        eid = self._next_id(kind)
        pending = self.log_dir / f"{eid}.pending"
        pending.mkdir(mode=0o700)
        manifest = self._base(eid, kind) | {
            "site": site,
            "parameters": {},
            "report": {},
            "bytes_changed": 0,
            "blocks_changed": 0,
            "regions": [],
            "parent": self.applied[-1]["id"] if self.applied else None,
            "parent_sha256": set_sha256(self.head),
            **({"price": quote} if quote is not None else {}),
            **more,
        }
        rec = {
            "action": "finish" if kind == "revert" else "rollback",
            "kind": "swap",
            "extra_before": [str(p) for p in self.extra],
            "extra_after": [str(p) for p in after],
            "expect": manifest["parent_sha256"],
            "before": before,
            "profile": self._profile_key(),
        }
        try:
            self._journal(pending, manifest, rec)
        except BaseException:
            shutil.rmtree(pending, ignore_errors=True)
            raise
        return self._finish(pending, manifest, rec, before)

    def _revert_swap(self, top: Manifest) -> Manifest:
        k, _ = self._engram()
        to, back = top["site"]["to"], top["site"]["from"]
        if str(self.extra[k].resolve()) != to["path"]:
            raise EditRefused(f"the engram table is no longer served from {to['path']}")
        path = Path(back["path"])
        if HashCache(self.hash_cache).sha256(path) != back["sha256"]:
            raise EditRefused(f"{path} no longer has the sha256 {top['id']} recorded")
        after = list(self.extra)
        after[k] = path
        more = {
            "reverts": top["id"],
            "parent": top["id"],
        }
        out = self._swap("revert", {}, after, None, more)
        return out

    def _engram(self) -> tuple[int, str]:
        found = [
            (k, t.ggml_type)
            for k, p in enumerate(self.extra)
            for t in _index(p, str(p))
            if t.name == ENGRAM
        ]
        if len(found) != 1:
            raise EditRefused("extra must hold the engram table exactly once")
        return found[0]


@contextlib.contextmanager
def _locked_donor(paths: Sequence[Path]) -> Iterator[ShardSet]:
    """Open a donor under a shared lock on each file, held until the graft is
    done, so no editor can rewrite it in between."""
    fds: list[int] = []
    try:
        for p in paths:
            fds.append(os.open(p, os.O_RDONLY | os.O_NOFOLLOW))
            try:
                fcntl.flock(fds[-1], fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                raise EditRefused(f"the donor {p} is being edited") from None
        with ShardSet(paths) as src:
            yield src
    finally:
        for fd in fds:
            os.close(fd)


def restore_snapshots(log_dir: Path, paths: Sequence[Path]) -> list[str]:
    """Put back, from its snapshot, each working-copy file a retyping change stopped
    part way through rewriting, so the copy indexes again and `Editor.recover()`
    can settle the change. It reads no tensor table, so it works on a file whose
    table is half written, and it writes only the files the log's pending entries
    name, when they and their snapshots are the files the journal recorded."""
    by_name = {Path(p).name: Path(p) for p in paths}
    lock = os.open(Path(log_dir) / LOCK, os.O_RDWR | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise EditRefused(f"an editor holds {log_dir}") from None
        put_back = []
        for d in sorted(Path(log_dir).glob("*.pending")):
            meta = d / "pending.json"
            if not meta.exists():
                continue
            manifest = json.loads(meta.read_text())
            for snap in manifest["recover"].get("snapshots", []):
                path = by_name[snap["file"]]
                src = os.open(
                    path.parent / snap["snapshot"], os.O_RDONLY | os.O_NOFOLLOW
                )
                try:
                    if list(_copy_id(src)) != snap["id"]:
                        raise EditRefused(f"{snap['snapshot']} is not the snapshot")
                    dst = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
                    try:
                        try:
                            fcntl.flock(dst, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            raise EditRefused(f"{path} is open elsewhere") from None
                        want = manifest["working_copy"][snap["file"]]
                        if [int(v) for v in _copy_id(dst)] != want:
                            raise EditRefused(f"{path} is not the copy {d.name} edits")
                        layout.restore(src, dst)
                    finally:
                        os.close(dst)
                finally:
                    os.close(src)
                put_back.append(snap["file"])
        return put_back
    finally:
        os.close(lock)


def _parts(shards: ShardSet, name: str) -> Iterator[NDArray[np.uint8]]:
    t = shards.tensor(name)
    step = max(1, COPY_BYTES // t.type_size)
    for b in range(0, t.n_blocks, step):
        yield shards.read_blocks(name, b, min(b + step, t.n_blocks))


def _check_donor(
    qtype: GGMLQuantizationType, raw: NDArray[np.uint8], name: str
) -> None:
    """Refuse donor bytes whose scales or values are not finite, which would load
    silently without --check-tensors."""
    if qtype in FLOATS:
        dtype = {"F32": "<f4", "F16": "<f2"}.get(qtype.name)
        flat = np.ascontiguousarray(raw).reshape(-1)
        if dtype is None:
            values = (flat.view("<u2").astype(np.uint32) << 16).view("<f4")
        else:
            values = flat.view(dtype)
        if not np.isfinite(values).all():
            raise EditRefused(f"the donor's {name} holds values that are not finite")
        return
    if qtype in D_AT:
        for at in (D_AT[qtype], DMIN_AT.get(qtype)):
            if at is not None and not np.isfinite(_f16(raw, at)).all():
                raise EditRefused(
                    f"the donor's {name} holds scales that are not finite"
                )
        return
    flat = np.ascontiguousarray(raw).reshape(-1)
    if (
        qtype == GGMLQuantizationType.MXFP4
        and (flat.reshape(-1, 17)[:, 0] == 0xFF).any()
    ):
        raise EditRefused(f"the donor's {name} holds scales that are not finite")
    if qtype in UNCHECKED:
        raise EditRefused(f"no check for a {qtype.name} donor")
    step = (
        max(1, DEQUANT_BYTES // GGML_QUANT_SIZES[qtype][1]) * GGML_QUANT_SIZES[qtype][1]
    )
    for at in range(0, flat.size, step):
        try:
            values = gguf_quants.dequantize(flat[at : at + step], qtype)
        except NotImplementedError:
            raise EditRefused(f"no check for a {qtype.name} donor") from None
        if not np.isfinite(values).all():
            raise EditRefused(f"the donor's {name} holds values that are not finite")


def _engram_type(path: Path) -> str:
    tensors = _index(path, str(path))
    if [t.name for t in tensors] != [ENGRAM]:
        raise EditRefused(f"{path} must hold only {ENGRAM}")
    return tensors[0].ggml_type


def _file_record(path: Path, ggml_type: str, cache: HashCache) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "sha256": cache.sha256(path),
        "type": ggml_type,
    }


def _change_block(
    t: Tensor, old: NDArray[np.uint8], c: BlockChange
) -> NDArray[np.uint8]:
    q = t.qtype
    blk = kquant.unpack(old, q)
    has_min = q in DMIN_AT
    if c.dmin is not None and not has_min:
        raise EditRefused(f"{q.name} has no dmin")
    if c.mins and not has_min:
        raise EditRefused(f"{q.name} has no sub-block mins")
    if c.scales and q == kquant.Q8_0:
        raise EditRefused("Q8_0 has no sub-block scales")
    d = blk.d if c.d is None else _to_f16(c.d, "d")
    dmin = blk.dmin if c.dmin is None else _to_f16(c.dmin, "dmin")
    fields: dict[str, Any] = {"d": d, "dmin": dmin}
    for name, size in (
        ("scales", kquant.N_SCALES.get(q, 0)),
        ("mins", 8),
        ("codes", t.block_size),
    ):
        changes: Mapping[int, int] = getattr(c, name)
        if not changes:
            continue
        current = getattr(blk, name)
        updated = np.array(current, dtype=np.int64)
        for i, v in changes.items():
            i = _int(i, f"{name} index")
            if not 0 <= i < size:
                raise EditRefused(f"{name} index {i} outside 0:{size}")
            updated[0, i] = _int(v, f"{name}[{i}]")
        fields[name] = updated
    try:
        return kquant.pack(replace(blk, **fields))
    except ValueError as e:
        raise EditRefused(str(e)) from None
