from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import yaml

from model_lab.weights_lab.hashing import DEFAULT_CACHE, HashCache

DEFAULT_MANIFEST = Path(__file__).with_name("manifest.yaml")
SCHEMA_VERSION = 1

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")

FileRole = Literal["shard", "engram", "drafter"]
HashOrigin = Literal["local", "hf-lfs"]
FILE_ROLES: tuple[FileRole, ...] = ("shard", "engram", "drafter")
HASH_ORIGINS: tuple[HashOrigin, ...] = ("local", "hf-lfs")
RESERVED_SECTIONS = ("datasets", "harnesses", "seeds", "splits")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str | None
    path: str | None


@dataclass(frozen=True)
class ModelFile:
    path: Path
    role: FileRole
    size: int
    sha256: str
    sha256_origin: HashOrigin
    present: bool
    source: Source | None
    note: str | None


@dataclass(frozen=True)
class Model:
    id: str
    description: str
    files: tuple[ModelFile, ...]
    load: tuple[Path, ...]

    def load_files(self) -> tuple[ModelFile, ...]:
        by_path = {f.path: f for f in self.files}
        return tuple(by_path[p] for p in self.load)


@dataclass(frozen=True)
class GitPin:
    id: str
    repo: str
    branch: str | None
    commit: str
    checkout: Path | None
    note: str | None


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    models: tuple[Model, ...]
    llama_cpp: tuple[GitPin, ...]
    reserved: Mapping[str, object]

    def model(self, model_id: str) -> Model:
        for m in self.models:
            if m.id == model_id:
                return m
        raise KeyError(f"no model {model_id!r} in manifest")

    def all_files(self) -> tuple[ModelFile, ...]:
        return tuple({f.path: f for m in self.models for f in m.files}.values())


def _mapping(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"{where}: expected a mapping")
    for key in value:
        if not isinstance(key, str):
            raise ManifestError(f"{where}: key {key!r} is not a string")
    return cast(Mapping[str, object], value)


def _sequence(value: object, where: str) -> Sequence[object]:
    if not isinstance(value, list):
        raise ManifestError(f"{where}: expected a list")
    return cast(Sequence[object], value)


def _keys(
    obj: Mapping[str, object], where: str, required: set[str], optional: set[str]
) -> None:
    missing = required - obj.keys()
    if missing:
        raise ManifestError(f"{where}: missing {sorted(missing)}")
    unknown = obj.keys() - required - optional
    if unknown:
        raise ManifestError(f"{where}: unknown keys {sorted(unknown)}")


def _str(obj: Mapping[str, object], key: str, where: str) -> str:
    value = obj[key]
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{where}.{key}: expected a non-empty string")
    return value


def _opt_str(obj: Mapping[str, object], key: str, where: str) -> str | None:
    if obj.get(key) is None:
        return None
    return _str(obj, key, where)


def _match(value: str, pattern: re.Pattern[str], where: str) -> str:
    if not pattern.fullmatch(value):
        raise ManifestError(f"{where}: {value!r} does not match {pattern.pattern}")
    return value


def _abs_path(value: str, where: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        raise ManifestError(f"{where}: {value!r} must be absolute")
    return path


def _parse_source(raw: object, where: str) -> Source:
    obj = _mapping(raw, where)
    _keys(obj, where, {"repo"}, {"revision", "path"})
    revision = _opt_str(obj, "revision", where)
    if revision is not None:
        _match(revision, GIT_SHA_RE, f"{where}.revision")
    return Source(_str(obj, "repo", where), revision, _opt_str(obj, "path", where))


def _parse_file(raw: object, where: str) -> ModelFile:
    obj = _mapping(raw, where)
    _keys(
        obj,
        where,
        {"path", "role", "size", "sha256", "sha256_origin", "present"},
        {"source", "note"},
    )
    role = _str(obj, "role", where)
    if role not in FILE_ROLES:
        raise ManifestError(f"{where}.role: {role!r} not in {FILE_ROLES}")
    origin = _str(obj, "sha256_origin", where)
    if origin not in HASH_ORIGINS:
        raise ManifestError(f"{where}.sha256_origin: {origin!r} not in {HASH_ORIGINS}")
    size = obj["size"]
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ManifestError(f"{where}.size: expected a positive integer")
    present = obj["present"]
    if not isinstance(present, bool):
        raise ManifestError(f"{where}.present: expected a boolean")
    source = (
        _parse_source(obj["source"], f"{where}.source")
        if obj.get("source") is not None
        else None
    )
    if present and origin != "local":
        raise ManifestError(f"{where}: a present file is pinned by a local hash")
    if not present and (
        origin != "hf-lfs" or source is None or source.revision is None
    ):
        raise ManifestError(
            f"{where}: an absent file needs sha256_origin hf-lfs and a source revision"
        )
    return ModelFile(
        path=_abs_path(_str(obj, "path", where), f"{where}.path"),
        role=cast(FileRole, role),
        size=size,
        sha256=_match(_str(obj, "sha256", where), SHA256_RE, f"{where}.sha256"),
        sha256_origin=cast(HashOrigin, origin),
        present=present,
        source=source,
        note=_opt_str(obj, "note", where),
    )


def _parse_model(raw: object, where: str) -> Model:
    obj = _mapping(raw, where)
    _keys(obj, where, {"id", "description", "files", "load"}, set())
    model_id = _match(_str(obj, "id", where), ID_RE, f"{where}.id")
    files = tuple(
        _parse_file(f, f"{where}.files[{i}]")
        for i, f in enumerate(_sequence(obj["files"], f"{where}.files"))
    )
    if not files:
        raise ManifestError(f"{where}.files: empty")
    by_path = {f.path: f for f in files}
    if len(by_path) != len(files):
        raise ManifestError(f"{where}.files: duplicate path")
    load: list[Path] = []
    for i, raw_path in enumerate(_sequence(obj["load"], f"{where}.load")):
        if not isinstance(raw_path, str):
            raise ManifestError(f"{where}.load[{i}]: expected a path string")
        path = Path(raw_path)
        entry = by_path.get(path)
        if entry is None:
            raise ManifestError(f"{where}.load[{i}]: {raw_path} is not in files")
        if not entry.present:
            raise ManifestError(f"{where}.load[{i}]: {raw_path} is not present")
        load.append(path)
    if not load:
        raise ManifestError(f"{where}.load: empty")
    return Model(model_id, _str(obj, "description", where), files, tuple(load))


def _parse_git_pin(raw: object, where: str) -> GitPin:
    obj = _mapping(raw, where)
    _keys(obj, where, {"id", "repo", "commit"}, {"branch", "checkout", "note"})
    checkout = _opt_str(obj, "checkout", where)
    return GitPin(
        id=_match(_str(obj, "id", where), ID_RE, f"{where}.id"),
        repo=_str(obj, "repo", where),
        branch=_opt_str(obj, "branch", where),
        commit=_match(_str(obj, "commit", where), GIT_SHA_RE, f"{where}.commit"),
        checkout=_abs_path(checkout, f"{where}.checkout") if checkout else None,
        note=_opt_str(obj, "note", where),
    )


def _check_reserved(name: str, value: object) -> None:
    if name == "splits":
        _mapping(value, name)
        return
    ids: set[str] = set()
    for i, item in enumerate(_sequence(value, name)):
        entry = _mapping(item, f"{name}[{i}]")
        item_id = _match(_str(entry, "id", f"{name}[{i}]"), ID_RE, f"{name}[{i}].id")
        if item_id in ids:
            raise ManifestError(f"{name}: duplicate id {item_id!r}")
        ids.add(item_id)


def parse_manifest(raw: object) -> Manifest:
    top = _mapping(raw, "manifest")
    _keys(
        top,
        "manifest",
        {"schema_version", "models", "llama_cpp", *RESERVED_SECTIONS},
        set(),
    )
    if (
        type(top["schema_version"]) is not int
        or top["schema_version"] != SCHEMA_VERSION
    ):
        raise ManifestError(f"schema_version: expected {SCHEMA_VERSION}")
    models = tuple(
        _parse_model(m, f"models[{i}]")
        for i, m in enumerate(_sequence(top["models"], "models"))
    )
    if not models:
        raise ManifestError("models: empty")
    seen_ids: set[str] = set()
    seen_paths: dict[Path, ModelFile] = {}
    for model in models:
        if model.id in seen_ids:
            raise ManifestError(f"models: duplicate id {model.id!r}")
        seen_ids.add(model.id)
        for f in model.files:
            if seen_paths.get(f.path, f) != f:
                raise ManifestError(
                    f"models: {f.path} is pinned twice with different pins"
                )
            seen_paths[f.path] = f
    pins = tuple(
        _parse_git_pin(p, f"llama_cpp[{i}]")
        for i, p in enumerate(_sequence(top["llama_cpp"], "llama_cpp"))
    )
    if not pins:
        raise ManifestError("llama_cpp: empty")
    if len({p.id for p in pins}) != len(pins):
        raise ManifestError("llama_cpp: duplicate id")
    for name in RESERVED_SECTIONS:
        _check_reserved(name, top[name])
    return Manifest(
        SCHEMA_VERSION, models, pins, {name: top[name] for name in RESERVED_SECTIONS}
    )


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[object, object]:
        seen: set[tuple[str, str]] = set()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            key = (key_node.tag, key_node.value)
            if key in seen:
                raise ManifestError(
                    f"duplicate key {key_node.value!r} at line "
                    f"{key_node.start_mark.line + 1}"
                )
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_manifest(path: Path = DEFAULT_MANIFEST) -> Manifest:
    return manifest_from_text(path.read_text())


def manifest_from_text(text: str) -> Manifest:
    return parse_manifest(yaml.load(text, Loader=_UniqueKeyLoader))


@dataclass(frozen=True)
class FileCheck:
    file: ModelFile
    status: Literal[
        "ok", "absent", "missing", "size-mismatch", "sha256-mismatch", "unhashed"
    ]
    detail: str = ""


def verify_files(
    manifest: Manifest,
    cache: HashCache | None,
    files: Sequence[ModelFile] | None = None,
) -> list[FileCheck]:
    results: list[FileCheck] = []
    for f in files if files is not None else manifest.all_files():
        if not f.path.exists():
            if f.present:
                results.append(FileCheck(f, "missing"))
            else:
                results.append(FileCheck(f, "absent", "pinned by its HF LFS hash"))
            continue
        size = f.path.stat().st_size
        if size != f.size:
            results.append(FileCheck(f, "size-mismatch", f"{size} on disk"))
            continue
        if cache is None:
            results.append(FileCheck(f, "unhashed"))
            continue
        digest = cache.sha256(f.path)
        results.append(
            FileCheck(f, "ok")
            if digest == f.sha256
            else FileCheck(f, "sha256-mismatch", digest)
        )
    return results


FAILING = {"missing", "size-mismatch", "sha256-mismatch"}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.manifest")
    parser.add_argument("command", choices=["validate", "verify"])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--model", action="append", help="limit verify to these model ids"
    )
    parser.add_argument("--no-hash", action="store_true", help="check sizes only")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args(argv)

    try:
        manifest = load_manifest(args.manifest)
    except (ManifestError, yaml.YAMLError) as exc:
        print(f"invalid manifest: {exc}", file=sys.stderr)
        return 1
    if args.command == "validate":
        print(
            f"ok: {len(manifest.models)} models, {len(manifest.all_files())} files, "
            f"{len(manifest.llama_cpp)} llama.cpp pins"
        )
        return 0

    known = {m.id for m in manifest.models}
    unknown = sorted(set(args.model or ()) - known)
    if unknown:
        print(
            f"unknown model ids: {', '.join(unknown)} (known: "
            f"{', '.join(sorted(known))})",
            file=sys.stderr,
        )
        return 2
    files = [
        f
        for m in manifest.models
        if not args.model or m.id in args.model
        for f in m.files
    ]
    checks = verify_files(
        manifest, None if args.no_hash else HashCache(args.cache), files
    )
    for check in checks:
        print(f"{check.status:16} {check.file.path} {check.detail}".rstrip())
    return 1 if any(c.status in FAILING for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
