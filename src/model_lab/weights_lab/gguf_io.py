from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import weakref
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import wl_kquant
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType
from gguf.quants import dequantize
from numpy.typing import NDArray

from model_lab.weights_lab import kquant
from model_lab.weights_lab.bytemap import RawTensor
from model_lab.weights_lab.hashing import HashCache, sha256_file
from model_lab.weights_lab.manifest import DEFAULT_MANIFEST, load_manifest

FICLONE = 0x40049409
FS_IOC_GETVERSION = 0x80087601
CHUNK_WEIGHTS = 1 << 21
DEFAULT_JOBS = 4
MARKER = ".weights-lab-working-copy"


class ProtectedFileError(PermissionError):
    pass


@dataclass(frozen=True)
class Tensor:
    raw: RawTensor
    shard: int
    index: int
    qtype: GGMLQuantizationType

    @property
    def block_size(self) -> int:
        return GGML_QUANT_SIZES[self.qtype][0]

    @property
    def type_size(self) -> int:
        return GGML_QUANT_SIZES[self.qtype][1]

    @property
    def n_blocks(self) -> int:
        return self.raw.n_bytes // self.type_size


FileId = tuple[int, int]
CopyId = tuple[int, int, int]


def _generation(fd: int) -> int:
    buf = bytearray(8)
    try:
        fcntl.ioctl(fd, FS_IOC_GETVERSION, buf)
    except OSError:
        return 0
    return int.from_bytes(buf[:4], sys.byteorder)


def _copy_id(fd: int) -> CopyId:
    st = os.fstat(fd)
    return st.st_dev, st.st_ino, _generation(fd)


def file_id(path: Path) -> FileId:
    st = path.stat()
    return st.st_dev, st.st_ino


def protected_ids(manifest: Path = DEFAULT_MANIFEST) -> set[FileId]:
    if not manifest.exists():
        return set()
    files = (f.path for m in load_manifest(manifest).models for f in m.files)
    return {file_id(p) for p in files if p.exists()}


def _marker_ids(directory: Path) -> dict[str, tuple[int, ...]]:
    try:
        fd = os.open(directory / MARKER, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return {}
    with os.fdopen(fd, "rb") as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return {}
        files = json.loads(f.read())["files"]
    return {str(name): tuple(int(v) for v in ident) for name, ident in files.items()}


def _entry_id(dir_fd: int, name: str) -> CopyId | None:
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        return st.st_dev, st.st_ino, -1
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=dir_fd)
    except OSError:
        return st.st_dev, st.st_ino, -1
    try:
        return _copy_id(fd)
    finally:
        os.close(fd)


def _create(dir_fd: int | None, name: str | Path, created: dict[str, CopyId]) -> int:
    fd = os.open(
        name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=dir_fd
    )
    created[Path(name).name] = _copy_id(fd)
    return fd


def remove_working_copy(
    run: Path, run_id: CopyId, created: Mapping[str, CopyId]
) -> list[Path]:
    """Delete the files a working copy created, then its directory; return what is left.

    An entry goes only while it is still the file or directory that was created,
    looked up through descriptors of the run directory and its parent. Linux cannot
    unlink by descriptor, so the check and the unlink are two steps; the directory is
    owner-only, so only its owner can race them.
    """
    try:
        parent = os.open(run.parent, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        return []
    left: list[Path] = []
    try:
        entry = _entry_id(parent, run.name)
        if entry is None:
            return []
        if entry != run_id:
            return [run]
        fd = os.open(
            run.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent
        )
        try:
            if _copy_id(fd) != run_id:
                return [run]
            for name, ident in created.items():
                try:
                    current = _entry_id(fd, name)
                    if current is None:
                        continue
                    if current != ident:
                        left.append(run / name)
                        continue
                    os.unlink(name, dir_fd=fd)
                except OSError:
                    left.append(run / name)
        finally:
            os.close(fd)
        if not left and _entry_id(parent, run.name) == run_id:
            try:
                os.rmdir(run.name, dir_fd=parent)
            except OSError:
                left.append(run)
        elif not left:
            left.append(run)
    finally:
        os.close(parent)
    return left


def _open_writable(path: Path, protected: set[FileId]) -> int:
    """Open a working copy without following links and check the open file itself."""
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        ident = _copy_id(fd)
        if _marker_ids(path.parent).get(path.name) != ident:
            raise ProtectedFileError(f"{path} is not a working copy")
        if ident[:2] in protected:
            raise ProtectedFileError(f"{path} is a pinned or source file")
        if st.st_nlink != 1:
            raise ProtectedFileError(f"{path} has {st.st_nlink} hard links")
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ProtectedFileError(f"{path} is held by an editor") from None
    except BaseException:
        os.close(fd)
        raise
    return fd


def _index(path: Path | str, label: str) -> list[RawTensor]:
    """The tensor table of one GGUF file, read by the Rust index, which keeps none of
    the metadata values."""
    data_offset, rows = wl_kquant.gguf_index(path)
    size = os.stat(path).st_size
    tensors = []
    for name, ggml_type, dims, offset in rows:
        try:
            qtype = GGMLQuantizationType(ggml_type)
        except ValueError:
            raise ValueError(f"{name} has unknown type {ggml_type}") from None
        block_size, type_size = GGML_QUANT_SIZES[qtype]
        if block_size > 1 and (not dims or dims[0] % block_size):
            raise ValueError(f"{name}: rows are not whole {qtype.name} blocks")
        n_bytes = math.prod(dims) * type_size // block_size
        start = data_offset + offset
        if start + n_bytes > size:
            raise ValueError(f"{label}: {name} runs past the end of the file")
        tensors.append(
            RawTensor(
                name=name,
                file=label,
                ggml_type=qtype.name,
                shape=tuple(int(d) for d in dims),
                data_offset=start,
                n_bytes=n_bytes,
            )
        )
    return tensors


Opened = tuple[list[RawTensor], np.memmap[Any, np.dtype[np.uint8]], tuple[int, ...]]


def _open(path: Path, writable: bool, protected: set[FileId], fds: list[int]) -> Opened:
    """Open one file; a writable open keeps its descriptor, and so its shared lock,
    in fds until the set closes."""
    if not writable:
        ident = file_id(path)
        return _index(path, str(path)), np.memmap(path, np.uint8, "r"), ident
    fd = _open_writable(path, protected)
    fds.append(fd)
    via = f"/proc/self/fd/{fd}"
    mapped = np.memmap(via, np.uint8, "r+")
    return _index(via, str(path)), mapped, _copy_id(fd)


class ShardSet:
    """The GGUF files of one model, opened together and indexed by tensor name.

    A writable open accepts only the working copies `working_copy` made, and never
    a file the manifest pins or one of the copy's sources, by inode. It holds a
    shared flock on each file until it closes, which an editor's exclusive lock
    excludes.
    """

    def __init__(
        self,
        paths: Sequence[Path],
        *,
        writable: bool = False,
        protected: set[FileId] | None = None,
    ) -> None:
        if not paths:
            raise ValueError("no GGUF files given")
        self.paths = tuple(Path(p) for p in paths)
        self.writable = writable
        self.cloned: tuple[bool, ...] = ()
        self.work_dir: Path | None = None
        self.work_dir_id: CopyId | None = None
        self.created: dict[str, CopyId] = {}
        self.protected = protected_ids() | (protected or set())
        self.lock_fds: list[int] = []
        self.editor: object | None = None
        weakref.finalize(self, _close_all, self.lock_fds)
        try:
            opened = [
                _open(p, writable, self.protected, self.lock_fds) for p in self.paths
            ]
            self.maps = [m for _, m, _ in opened]
            self.ids = [ident for _, _, ident in opened]
            self.tensors: dict[str, Tensor] = {}
            for i, (raws, _, _) in enumerate(opened):
                self._add(i, raws)
        except BaseException:
            self._close_fds()
            raise

    def _add(self, i: int, raws: Sequence[RawTensor]) -> None:
        for j, raw in enumerate(raws):
            if raw.name in self.tensors:
                raise ValueError(f"{raw.name} appears more than once")
            qtype = GGMLQuantizationType[raw.ggml_type]
            self.tensors[raw.name] = Tensor(raw, i, j, qtype)
        spans = sorted((t.data_offset, t.data_offset + t.n_bytes) for t in raws)
        for (_, end), (start, _) in zip(spans, spans[1:], strict=False):
            if start < end:
                raise ValueError(f"{self.paths[i]} has overlapping tensor data")

    def fd(self, i: int) -> int:
        """The descriptor a writable set holds on file i, checked to be that file."""
        if not self.writable or len(self.lock_fds) != len(self.paths):
            raise PermissionError("opened read-only or closed")
        fd = self.lock_fds[i]
        if _copy_id(fd) != self.ids[i]:
            raise ProtectedFileError(f"{self.paths[i]} is no longer the file opened")
        return fd

    def reload(self, i: int) -> None:
        """Map and index file i again after its size or tensor table changed."""
        fd = self.fd(i)
        via = f"/proc/self/fd/{fd}"
        raws = _index(via, str(self.paths[i]))
        mapped = np.memmap(via, np.uint8, "r+")
        old = self.tensors
        self.tensors = {}
        try:
            for s in range(len(self.paths)):
                if s == i:
                    self._add(i, raws)
                else:
                    self.tensors |= {n: t for n, t in old.items() if t.shard == s}
            if self.tensors.keys() != old.keys():
                raise ValueError(f"{self.paths[i]} no longer holds the same tensors")
        except BaseException:
            self.tensors = old
            raise
        self.maps[i] = mapped

    @classmethod
    def working_copy(cls, sources: Sequence[Path], work_dir: Path) -> ShardSet:
        """Copy sources into a new owner-only directory under work_dir and open it."""
        names = [Path(s).name for s in sources]
        if len(set(names)) != len(names):
            raise ValueError("two sources share a file name")
        if MARKER in names:
            raise ValueError(f"a source is named {MARKER}")
        work_dir.mkdir(parents=True, exist_ok=True)
        run = Path(tempfile.mkdtemp(prefix="wl-copy-", dir=work_dir))
        dir_fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        run_id = _copy_id(dir_fd)
        created: dict[str, CopyId] = {}
        try:
            cloned = []
            for src, name in zip(sources, names, strict=True):
                _check_cancel()
                cloned.append(
                    copy_file(Path(src), Path(name), dir_fd=dir_fd, created=created)
                )
            marker = {"files": {n: list(created[n]) for n in names}}
            with os.fdopen(_create(dir_fd, MARKER, created), "w") as f:
                f.write(json.dumps(marker))
            sources_ids = {file_id(Path(s)) for s in sources}
            shards = cls([run / n for n in names], writable=True, protected=sources_ids)
        except BaseException:
            remove_working_copy(run, run_id, created)
            raise
        finally:
            os.close(dir_fd)
        shards.cloned = tuple(cloned)
        shards.work_dir = run
        shards.work_dir_id = run_id
        shards.created = created
        return shards

    def remove(self) -> list[Path]:
        """Close the set, delete its working copy, and return what is left.

        The copy is deleted even when closing fails; that error is raised afterwards.
        """
        if self.work_dir is None or self.work_dir_id is None:
            raise ValueError("not a working copy")
        try:
            self.close()
        finally:
            left = remove_working_copy(self.work_dir, self.work_dir_id, self.created)
        return left

    def __enter__(self) -> ShardSet:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def names(self) -> list[str]:
        return list(self.tensors)

    def tensor(self, name: str) -> Tensor:
        try:
            return self.tensors[name]
        except KeyError:
            raise KeyError(f"no tensor {name}") from None

    def _span(self, t: Tensor, start: int, stop: int) -> NDArray[np.uint8]:
        if not 0 <= start <= stop <= t.n_blocks:
            raise IndexError(f"blocks {start}:{stop} outside 0:{t.n_blocks}")
        base = t.raw.data_offset
        data: NDArray[np.uint8] = self.maps[t.shard]
        return data[base + start * t.type_size : base + stop * t.type_size]

    def read_raw(self, name: str) -> NDArray[np.uint8]:
        t = self.tensor(name)
        return self.read_blocks(name, 0, t.n_blocks).reshape(-1)

    def read_blocks(self, name: str, start: int, stop: int) -> NDArray[np.uint8]:
        t = self.tensor(name)
        return np.array(self._span(t, start, stop)).reshape(-1, t.type_size)

    def read_dequantized_blocks(
        self, name: str, start: int, stop: int
    ) -> NDArray[np.float32]:
        t = self.tensor(name)
        raw = self.read_blocks(name, start, stop).reshape(-1)
        if raw.size == 0:
            return np.empty(0, dtype=np.float32)
        if t.qtype in kquant.SUPPORTED:
            return wl_kquant.dequantize(raw, int(t.qtype))
        values: NDArray[np.float32] = np.array(dequantize(raw, t.qtype), np.float32)
        return values.reshape(-1)

    def read_dequantized(
        self, name: str, out: NDArray[np.float32] | None = None
    ) -> NDArray[np.float32]:
        """The whole tensor as float32, filled block range by block range.

        Pass `out` (a disk-backed memmap, say) for a tensor too large for RAM.
        """
        t = self.tensor(name)
        shape = tuple(reversed(t.raw.shape))
        if out is None:
            out = np.empty(shape, dtype=np.float32)
        if (
            out.shape != shape
            or out.dtype != np.float32
            or not out.flags.c_contiguous
            or not out.flags.writeable
        ):
            raise ValueError(f"out must be a writable C-ordered float32 {shape}")
        flat = out.reshape(-1)
        step = max(1, CHUNK_WEIGHTS // t.block_size)
        for start in range(0, t.n_blocks, step):
            stop = min(start + step, t.n_blocks)
            flat[start * t.block_size : stop * t.block_size] = (
                self.read_dequantized_blocks(name, start, stop)
            )
        return out

    def write_raw(self, name: str, data: NDArray[Any] | bytes) -> None:
        t = self.tensor(name)
        n = self._nbytes(data)
        if n != t.raw.n_bytes:
            raise ValueError(f"{name}: {n} bytes, the tensor holds {t.raw.n_bytes}")
        self.write_blocks(name, 0, data)

    def write_blocks(self, name: str, start: int, data: NDArray[Any] | bytes) -> None:
        if not self.writable:
            raise PermissionError("opened read-only")
        t = self.tensor(name)
        n = self._nbytes(data)
        if n % t.type_size:
            raise ValueError(
                f"{n} bytes is not a whole number of {t.qtype.name} blocks"
            )
        stop = start + n // t.type_size
        span = self._span(t, start, stop)
        span[:] = np.frombuffer(memoryview(np.ascontiguousarray(data)), dtype=np.uint8)

    @staticmethod
    def _nbytes(data: NDArray[Any] | bytes) -> int:
        return len(data) if isinstance(data, bytes) else int(np.asarray(data).nbytes)

    def flush(self) -> None:
        if self.writable:
            for m in self.maps:
                m.flush()

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self.maps = []
            self._close_fds()

    def _close_fds(self) -> None:
        _close_all(self.lock_fds)


def _close_all(fds: list[int]) -> None:
    while fds:
        os.close(fds.pop())


def copy_file(
    src: Path,
    dest: Path,
    *,
    dir_fd: int | None = None,
    created: dict[str, CopyId] | None = None,
) -> bool:
    """Copy src to a new owner-only dest, as a reflink when possible; True if cloned.

    dest is relative to dir_fd when given, and its identity lands in created.
    """
    with src.open("rb") as fin:
        fd = _create(dir_fd, dest, {} if created is None else created)
        with os.fdopen(fd, "wb") as fout:
            return _copy_into(fin, fout, dest)


def _copy_into(fin: BinaryIO, fout: BinaryIO, dest: Path) -> bool:
    try:
        fcntl.ioctl(fout.fileno(), FICLONE, fin.fileno())
        return True
    except OSError:
        pass
    need = os.fstat(fin.fileno()).st_size
    vfs = os.fstatvfs(fout.fileno())
    free = vfs.f_bavail * vfs.f_frsize
    if free < need:
        raise OSError(
            f"no room for {dest}: {free:,} bytes free, the copy needs {need:,}"
        )
    while chunk := fin.read(64 * 1024 * 1024):
        _check_cancel()
        fout.write(chunk)
    return False


def roundtrip_blocks(
    raw: NDArray[np.uint8], qtype: GGMLQuantizationType, reencode: bool
) -> NDArray[np.uint8]:
    if qtype not in kquant.SUPPORTED:
        return raw
    out, _ = wl_kquant.roundtrip(
        np.ascontiguousarray(raw).reshape(-1), int(qtype), reencode
    )
    return out.reshape(-1, GGML_QUANT_SIZES[qtype][1])


@dataclass(frozen=True)
class Chunk:
    shard: int
    qtype: GGMLQuantizationType
    offset: int
    n_blocks: int
    n_bytes: int


def chunks(shards: ShardSet) -> Iterator[Chunk]:
    for t in shards.tensors.values():
        step = max(1, CHUNK_WEIGHTS // t.block_size)
        for start in range(0, t.n_blocks, step):
            n = min(step, t.n_blocks - start)
            offset = t.raw.data_offset + start * t.type_size
            yield Chunk(t.shard, t.qtype, offset, n, n * t.type_size)


def roundtrip(
    shards: ShardSet, *, reencode: bool = True, jobs: int = 1
) -> dict[str, dict[str, int]]:
    """Unpack, optionally re-encode, and pack every block, then write it in place.

    Each of `jobs` threads opens its own descriptors, checked against the files the
    set indexed, and hands chunks to the Rust codec, which reads and writes them with
    pread and pwrite without holding the GIL. SIGTERM and SIGINT are held until every
    thread has finished; one arriving meanwhile stops the threads between chunks.
    """
    if jobs < 1:
        raise ValueError(f"jobs must be at least 1, not {jobs}")
    if not shards.writable or not shards.maps:
        raise PermissionError("roundtrip needs an open working copy")
    tasks = iter(list(chunks(shards)))
    shards.flush()
    protected = shards.protected | protected_ids()
    lock = threading.Lock()
    stop = threading.Event()
    finished = threading.Event()
    running = [0]
    blocks: Counter[str] = Counter()
    changed: Counter[str] = Counter()
    errors: list[BaseException] = []

    def fail(e: BaseException) -> None:
        with lock:
            errors.append(e)
        stop.set()

    def run(fds: list[int]) -> None:
        for path, ident in zip(shards.paths, shards.ids, strict=True):
            fds.append(_open_writable(path, protected))
            if _copy_id(fds[-1]) != ident:
                raise ProtectedFileError(f"{path} is not the file the set opened")
        while not stop.is_set():
            with lock:
                c = next(tasks, None)
            if c is None:
                break
            n = wl_kquant.roundtrip_span(
                fds[c.shard], c.offset, c.n_bytes, int(c.qtype), reencode
            )
            with lock:
                blocks[c.qtype.name] += c.n_blocks
                changed[c.qtype.name] += n
        if not stop.is_set():
            for fd in fds:
                os.fsync(fd)

    def work() -> None:
        fds: list[int] = []
        try:
            try:
                run(fds)
            except BaseException as e:
                fail(e)
            for fd in fds:
                try:
                    os.close(fd)
                except OSError as e:
                    fail(e)
        finally:
            with lock:
                running[0] -= 1
                if running[0] == 0:
                    finished.set()

    with _signals_held() as held:
        with lock:
            running[0] = jobs
        for i in range(jobs):
            try:
                threading.Thread(target=work, name=f"wl-roundtrip-{i}").start()
            except BaseException as e:
                fail(e)
                with lock:
                    running[0] -= jobs - i
                    if running[0] == 0:
                        finished.set()
                break
        while not finished.wait(0.1):
            if held:
                stop.set()
    if held:
        raise InterruptedError(f"round trip stopped by signal {held[0]}")
    if errors:
        raise errors[0]
    return {q: {"blocks": blocks[q], "changed": changed[q]} for q in sorted(blocks)}


@contextmanager
def _signals_held() -> Iterator[list[int]]:
    """Record SIGTERM and SIGINT instead of acting on them, then deliver the first one
    to the previous handler on exit. Ignored signals stay ignored, and only the main
    thread can hold signals."""
    held: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield held
        return
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {
        s: h for s in signals if (h := signal.getsignal(s)) is not signal.SIG_IGN
    }
    for s in previous:
        signal.signal(s, lambda signum, frame: held.append(signum))
    try:
        yield held
    finally:
        for s, handler in previous.items():
            signal.signal(s, signal.SIG_DFL if handler is None else handler)
        if held:
            signal.raise_signal(held[0])


class _Deferred:
    active = False
    signum = 0


def _terminate(signum: int, frame: object) -> None:
    if _Deferred.active:
        _Deferred.signum = signum
        return
    raise SystemExit(128 + signum)


def _check_cancel() -> None:
    if _Deferred.signum:
        raise SystemExit(128 + _Deferred.signum)


def _raise_deferred() -> None:
    _Deferred.active = False
    _check_cancel()


def _cmd_roundtrip(args: argparse.Namespace) -> int:
    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {s: signal.getsignal(s) for s in signals}
    _Deferred.active, _Deferred.signum = True, 0
    for s in signals:
        signal.signal(s, _terminate)
    try:
        return _run_roundtrip(args)
    finally:
        _Deferred.active, _Deferred.signum = False, 0
        for s, handler in previous.items():
            signal.signal(s, signal.SIG_DFL if handler is None else handler)


def _run_roundtrip(args: argparse.Namespace) -> int:
    sources = [Path(p) for p in args.gguf]
    t0 = time.monotonic()
    shards: ShardSet | None = None
    report: dict[str, Any] = {"reencode": not args.no_reencode}
    try:
        shards = ShardSet.working_copy(sources, args.work_dir)
        _raise_deferred()
        work = shards.work_dir
        copies = shards.paths
        report["work_dir"] = str(work)
        report["reflinked"] = list(shards.cloned)
        rewrite = sum(
            p.stat().st_size for p, c in zip(copies, shards.cloned, strict=True) if c
        )
        free = shutil.disk_usage(copies[0].parent).free
        if free < rewrite:
            raise OSError(
                f"{work} has {free:,} bytes free; rewriting the reflinked copy "
                f"unshares {rewrite:,}"
            )
        report["types"] = roundtrip(
            shards, reencode=not args.no_reencode, jobs=args.jobs
        )
        shards.close()
        cache = HashCache()
        files = []
        for src, dst in zip(sources, copies, strict=True):
            stock = cache.sha256(src)
            copy = sha256_file(dst)
            files.append(
                {
                    "stock": str(src),
                    "sha256": stock,
                    "copy_sha256": copy,
                    "match": stock == copy,
                }
            )
        report["files"] = files
    finally:
        _Deferred.active = True
        try:
            if shards is not None and not args.keep:
                left = shards.remove()
                if left:
                    report["left_behind"] = [str(p) for p in left]
                    print(f"left behind: {left}", file=sys.stderr)
        finally:
            _raise_deferred()
    report["seconds"] = round(time.monotonic() - t0, 1)
    ok = all(f["match"] for f in report.get("files", [])) and bool(report.get("files"))
    report["result"] = "identical" if ok else "differs"
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


def _cmd_show(args: argparse.Namespace) -> int:
    with ShardSet([Path(p) for p in args.gguf]) as shards:
        t = shards.tensor(args.tensor)
        n = min(t.n_blocks, 8)
        head = shards.read_blocks(args.tensor, 0, n)
        values = shards.read_dequantized_blocks(args.tensor, 0, n)
        print(
            json.dumps(
                {
                    "name": t.raw.name,
                    "file": t.raw.file,
                    "type": t.qtype.name,
                    "shape": list(t.raw.shape),
                    "n_bytes": t.raw.n_bytes,
                    "blocks": t.n_blocks,
                    "raw_head": head[:1].tobytes().hex(),
                    "values_head": [float(v) for v in values[:8]],
                },
                indent=1,
            )
        )
    return 0


def _positive(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {n}")
    return n


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m model_lab.weights_lab.gguf_io",
        description="Read GGUF tensors and write their bytes back in place.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    rt = sub.add_parser(
        "roundtrip",
        help="copy a shard set, rewrite every block through the codec, compare sha256",
    )
    rt.add_argument("gguf", nargs="+", type=Path)
    rt.add_argument("--work-dir", type=Path, required=True)
    rt.add_argument("--no-reencode", action="store_true", help="unpack and pack only")
    rt.add_argument("--jobs", type=_positive, default=DEFAULT_JOBS)
    rt.add_argument("--keep", action="store_true", help="keep the working copy")
    show = sub.add_parser(
        "show", help="print one tensor's header, first block and values"
    )
    show.add_argument("gguf", nargs="+", type=Path)
    show.add_argument("--tensor", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "roundtrip":
        return _cmd_roundtrip(args)
    return _cmd_show(args)


if __name__ == "__main__":
    sys.exit(main())
