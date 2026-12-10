from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit

from model_lab.weights_lab.hashing import DEFAULT_CACHE, HashCache
from model_lab.weights_lab.manifest import (
    GIT_SHA_RE,
    SHA256_RE,
    Manifest,
    ManifestError,
)
from model_lab.weights_lab.tier1.env import ROOT

DATA = ROOT / "data"


class PinError(RuntimeError):
    pass


@dataclass(frozen=True)
class RemoteFile:
    path: str
    size: int
    sha256: str
    url: str | None


@dataclass(frozen=True)
class HfSource:
    repo: str
    revision: str


@dataclass(frozen=True)
class RemoteDataset:
    id: str
    hf: HfSource | None
    files: tuple[RemoteFile, ...]

    @property
    def root(self) -> Path:
        tag = self.hf.revision[:12] if self.hf else "url"
        return DATA / self.id / tag

    def local(self, path: str) -> Path:
        for f in self.files:
            if f.path == path:
                return self.root / f.path
        raise KeyError(f"{self.id} pins no file {path!r}")

    def url_for(self, f: RemoteFile) -> str:
        if f.url:
            return f.url
        assert self.hf is not None
        return f"https://huggingface.co/datasets/{self.hf.repo}/resolve/{self.hf.revision}/{f.path}"

    def pins(self) -> dict[str, object]:
        out: dict[str, object] = {
            "id": self.id,
            "files": {f.path: f.sha256 for f in self.files},
        }
        if self.hf:
            out["hf"] = {"repo": self.hf.repo, "revision": self.hf.revision}
        return out


def _map(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{where}: expected a mapping")
    return cast(Mapping[str, object], value)


def _text(obj: Mapping[str, object], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{where}.{key}: expected a non-empty string")
    return value


def parse_remote(raw: object, where: str) -> RemoteDataset:
    obj = _map(raw, where)
    hf = None
    if obj.get("hf") is not None:
        h = _map(obj["hf"], f"{where}.hf")
        rev = _text(h, "revision", f"{where}.hf")
        if not GIT_SHA_RE.fullmatch(rev):
            raise ManifestError(f"{where}.hf.revision: not a git sha")
        hf = HfSource(_text(h, "repo", f"{where}.hf"), rev)
    raw_files = obj.get("remote_files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ManifestError(f"{where}.remote_files: expected a non-empty list")
    files = []
    for i, rf in enumerate(raw_files):
        w = f"{where}.remote_files[{i}]"
        m = _map(rf, w)
        size = m.get("size")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ManifestError(f"{w}.size: expected a positive integer")
        sha = _text(m, "sha256", w)
        if not SHA256_RE.fullmatch(sha):
            raise ManifestError(f"{w}.sha256: not a sha256")
        url = m.get("url")
        if url is not None and not isinstance(url, str):
            raise ManifestError(f"{w}.url: expected a string")
        if url is None and hf is None:
            raise ManifestError(f"{w}: needs a url when the dataset has no hf source")
        path = _text(m, "path", w)
        if path.startswith("/") or ".." in Path(path).parts:
            raise ManifestError(
                f"{w}.path: must be relative and stay inside the dataset"
            )
        files.append(RemoteFile(path, size, sha, url))
    return RemoteDataset(_text(obj, "id", where), hf, tuple(files))


def remote_dataset(manifest: Manifest, dataset_id: str) -> RemoteDataset:
    entries = manifest.reserved["datasets"]
    assert isinstance(entries, list)
    for i, raw in enumerate(entries):
        if _map(raw, f"datasets[{i}]").get("id") == dataset_id:
            return parse_remote(raw, f"datasets[{i}]")
    raise KeyError(f"no dataset {dataset_id!r} in manifest")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    path = Path.home() / ".cache/huggingface/token"
    return path.read_text().strip() if path.exists() else None


class SameHostAuth(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        old, to = urlsplit(req.full_url), urlsplit(newurl)
        if new is not None and (to.scheme != "https" or to.netloc != old.netloc):
            new.remove_header("Authorization")
        return new


def _download(url: str, dest: Path, pin: RemoteFile) -> None:
    headers = {"User-Agent": "weights-lab"}
    token = _hf_token()
    if token and url.startswith("https://huggingface.co/"):
        headers["Authorization"] = f"Bearer {token}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name, suffix=".partial")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "wb") as out:
            req = urllib.request.Request(url, headers=headers)
            opener = urllib.request.build_opener(SameHostAuth)
            with opener.open(req, timeout=120) as resp:
                shutil.copyfileobj(resp, out, 1 << 24)
        _verify(tmp, pin, sha256_file(tmp))
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)


def _verify(path: Path, pin: RemoteFile, digest: str) -> None:
    size = path.stat().st_size
    if size != pin.size:
        raise PinError(f"{path}: {size} bytes, pinned {pin.size}")
    if digest != pin.sha256:
        raise PinError(f"{path}: sha256 {digest}, pinned {pin.sha256}")


def fetch(ds: RemoteDataset, only: set[str] | None = None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for f in ds.files:
        if only is not None and f.path not in only:
            continue
        dest = ds.root / f.path
        if not dest.exists():
            _download(ds.url_for(f), dest, f)
        _verify(dest, f, HashCache(DEFAULT_CACHE).sha256(dest))
        out[f.path] = dest
    return out


REPO = Path(__file__).resolve().parents[4]


TIER1_HARNESSES = {
    "tier1-evalscope": (
        "src/model_lab/weights_lab/tier1/drivers/es_driver.py",
        "src/model_lab/weights_lab/tier1/env/evalscope.in",
        "src/model_lab/weights_lab/tier1/env/evalscope.lock",
    ),
    "tier1-lm-eval": (
        "src/model_lab/weights_lab/tier1/drivers/lme_driver.py",
        "src/model_lab/weights_lab/tier1/env/lmeval.in",
        "src/model_lab/weights_lab/tier1/env/lmeval.lock",
    ),
}


def verify_harnesses(manifest: Manifest) -> None:
    entries = manifest.reserved.get("harnesses") or []
    assert isinstance(entries, list)
    by_id = {str(h.get("id")): h for h in entries}
    for hid, required in TIER1_HARNESSES.items():
        h = by_id.get(hid) or {}
        pinned = {f["path"] for f in h.get("files") or []}
        missing = sorted(set(required) - pinned)
        if missing:
            raise PinError(f"harness {hid} pins no sha256 for {', '.join(missing)}")
        for f in h["files"]:
            digest = sha256_file(REPO / f["path"])
            if digest != f["sha256"]:
                raise PinError(
                    f"{f['path']}: sha256 {digest}, {h['id']} pins {f['sha256']}"
                )
