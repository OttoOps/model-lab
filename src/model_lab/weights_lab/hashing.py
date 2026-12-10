from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

CHUNK_BYTES = 64 * 1024 * 1024
DEFAULT_CACHE = Path.home() / ".cache" / "weights_lab" / "sha256.json"


class FileChangedError(RuntimeError):
    pass


@dataclass(frozen=True)
class FileStamp:
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, path: str, st: os.stat_result) -> FileStamp:
        return cls(
            path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns
        )

    @classmethod
    def of(cls, path: Path) -> FileStamp:
        resolved = path.resolve()
        return cls.from_stat(str(resolved), resolved.stat())

    def key(self) -> str:
        return "|".join(
            str(v)
            for v in (
                self.path,
                self.device,
                self.inode,
                self.size,
                self.mtime_ns,
                self.ctime_ns,
            )
        )


def sha256_file(path: Path) -> str:
    return sha256_stamped(path)[0]


def sha256_stamped(path: Path) -> tuple[str, FileStamp]:
    resolved = path.resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as fh:
        before = FileStamp.from_stat(str(resolved), os.fstat(fh.fileno()))
        while chunk := fh.read(CHUNK_BYTES):
            digest.update(chunk)
        after = FileStamp.from_stat(str(resolved), os.fstat(fh.fileno()))
    if before != after or FileStamp.of(path) != before:
        raise FileChangedError(f"{resolved} changed while it was hashed")
    return digest.hexdigest(), before


class HashCache:
    def __init__(self, cache_path: Path = DEFAULT_CACHE) -> None:
        self.cache_path = cache_path
        self._entries = self._read()

    def _read(self) -> dict[str, str]:
        if not self.cache_path.exists():
            return {}
        loaded = json.loads(self.cache_path.read_text())
        if not isinstance(loaded, dict):
            raise ValueError(f"{self.cache_path} is not a JSON object")
        return {str(k): str(v) for k, v in loaded.items()}

    def lookup(self, path: Path) -> str | None:
        return self._entries.get(FileStamp.of(path).key())

    def record(self, stamp: FileStamp, sha256: str) -> None:
        self._entries[stamp.key()] = sha256
        self._save()

    def sha256(self, path: Path) -> str:
        cached = self.lookup(path)
        if cached is not None:
            return cached
        digest, stamp = sha256_stamped(path)
        self.record(stamp, digest)
        return digest

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.with_name(self.cache_path.name + ".lock").open(
            "a"
        ) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._entries = {**self._read(), **self._entries}
            fd, tmp = tempfile.mkstemp(
                dir=self.cache_path.parent, prefix=self.cache_path.name, suffix=".tmp"
            )
            with os.fdopen(fd, "w") as out:
                out.write(json.dumps(self._entries, indent=1, sort_keys=True) + "\n")
            os.replace(tmp, self.cache_path)
