from __future__ import annotations

import hashlib
import subprocess
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from model_lab.weights_lab.hashing import HashCache
from model_lab.weights_lab.manifest import (
    GIT_SHA_RE,
    SHA256_RE,
    Manifest,
    ManifestError,
)


class SourceError(RuntimeError):
    pass


@dataclass(frozen=True)
class PinnedFile:
    path: Path
    size: int
    sha256: str


@dataclass(frozen=True)
class GitBlob:
    path: str
    blob: str


@dataclass(frozen=True)
class GitSource:
    checkout: Path
    commit: str
    paths: tuple[GitBlob, ...]


@dataclass(frozen=True)
class TarMember:
    name: str
    sha256: str


@dataclass(frozen=True)
class TarSource:
    archive: PinnedFile
    members: tuple[TarMember, ...]


@dataclass(frozen=True)
class Dataset:
    id: str
    files: tuple[PinnedFile, ...]
    git: GitSource | None
    tar: TarSource | None

    def pins(self) -> dict[str, object]:
        out: dict[str, object] = {"id": self.id}
        if self.files:
            out["files"] = [
                {"path": str(f.path), "sha256": f.sha256} for f in self.files
            ]
        if self.git:
            out["git"] = {
                "commit": self.git.commit,
                "paths": {b.path: b.blob for b in self.git.paths},
            }
        if self.tar:
            out["tar"] = {
                "sha256": self.tar.archive.sha256,
                "members": {m.name: m.sha256 for m in self.tar.members},
            }
        return out


def _map(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{where}: expected a mapping")
    return cast(Mapping[str, object], value)


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        raise ManifestError(f"{where}: expected a list")
    return value


def _text(obj: Mapping[str, object], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{where}.{key}: expected a non-empty string")
    return value


def _sha(obj: Mapping[str, object], key: str, where: str) -> str:
    value = _text(obj, key, where)
    if not SHA256_RE.fullmatch(value):
        raise ManifestError(f"{where}.{key}: not a sha256")
    return value


def _pinned_file(raw: object, where: str) -> PinnedFile:
    obj = _map(raw, where)
    size = obj.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ManifestError(f"{where}.size: expected a positive integer")
    path = Path(_text(obj, "path", where))
    if not path.is_absolute():
        raise ManifestError(f"{where}.path: must be absolute")
    return PinnedFile(path, size, _sha(obj, "sha256", where))


def parse_dataset(raw: object, where: str) -> Dataset:
    obj = _map(raw, where)
    files = tuple(
        _pinned_file(f, f"{where}.files[{i}]")
        for i, f in enumerate(_list(obj.get("files", []), f"{where}.files"))
    )
    git = None
    if obj.get("git") is not None:
        g = _map(obj["git"], f"{where}.git")
        commit = _text(g, "commit", f"{where}.git")
        if not GIT_SHA_RE.fullmatch(commit):
            raise ManifestError(f"{where}.git.commit: not a git sha")
        blobs = []
        for i, p in enumerate(_list(g.get("paths"), f"{where}.git.paths")):
            pm = _map(p, f"{where}.git.paths[{i}]")
            blob = _text(pm, "blob", f"{where}.git.paths[{i}]")
            if not GIT_SHA_RE.fullmatch(blob):
                raise ManifestError(f"{where}.git.paths[{i}].blob: not a git sha")
            blobs.append(GitBlob(_text(pm, "path", f"{where}.git.paths[{i}]"), blob))
        git = GitSource(
            Path(_text(g, "checkout", f"{where}.git")), commit, tuple(blobs)
        )
    tar = None
    if obj.get("tar") is not None:
        t = _map(obj["tar"], f"{where}.tar")
        members = []
        for i, m in enumerate(_list(t.get("members"), f"{where}.tar.members")):
            mm = _map(m, f"{where}.tar.members[{i}]")
            members.append(
                TarMember(
                    _text(mm, "name", f"{where}.tar.members[{i}]"),
                    _sha(mm, "sha256", f"{where}.tar.members[{i}]"),
                )
            )
        tar = TarSource(_pinned_file(t, f"{where}.tar"), tuple(members))
    if not (files or git or tar):
        raise ManifestError(f"{where}: needs files, git or tar")
    return Dataset(_text(obj, "id", where), files, git, tar)


def dataset(manifest: Manifest, dataset_id: str) -> Dataset:
    for i, raw in enumerate(_list(manifest.reserved["datasets"], "datasets")):
        if _map(raw, f"datasets[{i}]").get("id") == dataset_id:
            return parse_dataset(raw, f"datasets[{i}]")
    raise KeyError(f"no dataset {dataset_id!r} in manifest")


def verify_file(f: PinnedFile, cache: HashCache) -> None:
    if not f.path.is_file():
        raise SourceError(f"{f.path} is missing")
    size = f.path.stat().st_size
    if size != f.size:
        raise SourceError(f"{f.path}: {size} bytes, pinned {f.size}")
    digest = cache.sha256(f.path)
    if digest != f.sha256:
        raise SourceError(f"{f.path}: sha256 {digest}, pinned {f.sha256}")


def read_file(f: PinnedFile, cache: HashCache) -> bytes:
    verify_file(f, cache)
    data = f.path.read_bytes()
    if hashlib.sha256(data).hexdigest() != f.sha256:
        raise SourceError(f"{f.path} changed while it was read")
    return data


def read_git(src: GitSource) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for b in src.paths:
        blob = subprocess.run(
            ["git", "-C", str(src.checkout), "rev-parse", f"{src.commit}:{b.path}"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if blob != b.blob:
            raise SourceError(
                f"{b.path} at {src.commit} is blob {blob}, pinned {b.blob}"
            )
        out[b.path] = subprocess.run(
            ["git", "-C", str(src.checkout), "cat-file", "blob", blob],
            check=True,
            capture_output=True,
        ).stdout
    return out


def read_tar(src: TarSource, cache: HashCache) -> dict[str, bytes]:
    verify_file(src.archive, cache)
    wanted = {m.name: m.sha256 for m in src.members}
    out: dict[str, bytes] = {}
    with tarfile.open(src.archive.path) as tf:
        for member in tf:
            if member.name in wanted and member.isfile():
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                data = fh.read()
                if hashlib.sha256(data).hexdigest() != wanted[member.name]:
                    raise SourceError(f"{member.name}: sha256 does not match its pin")
                out[member.name] = data
    missing = sorted(set(wanted) - set(out))
    if missing:
        raise SourceError(f"{src.archive.path} lacks {missing}")
    return out


def verify(ds: Dataset, cache: HashCache, members: bool = True) -> list[str]:
    checked: list[str] = []
    for f in ds.files:
        verify_file(f, cache)
        checked.append(str(f.path))
    if ds.git:
        read_git(ds.git)
        checked += [f"{ds.git.commit[:9]}:{b.path}" for b in ds.git.paths]
    if ds.tar:
        if members:
            read_tar(ds.tar, cache)
            checked += [f"{ds.tar.archive.path.name}:{m.name}" for m in ds.tar.members]
        else:
            verify_file(ds.tar.archive, cache)
            checked.append(str(ds.tar.archive.path))
    return checked
