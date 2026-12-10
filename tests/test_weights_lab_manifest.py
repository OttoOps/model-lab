from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

from model_lab.weights_lab.hashing import FileStamp, HashCache, sha256_file
from model_lab.weights_lab.manifest import (
    DEFAULT_MANIFEST,
    ManifestError,
    load_manifest,
    main,
    parse_manifest,
    verify_files,
)

SHA_A = "a" * 64
REV = "b" * 40


def _manifest(tmp_path: Path) -> dict[str, Any]:
    present = tmp_path / "m-00001-of-00002.gguf"
    present.write_bytes(b"weights")
    return {
        "schema_version": 1,
        "models": [
            {
                "id": "m",
                "description": "test model",
                "load": [str(present)],
                "files": [
                    {
                        "path": str(present),
                        "role": "shard",
                        "size": 7,
                        "sha256": sha256_file(present),
                        "sha256_origin": "local",
                        "present": True,
                    },
                    {
                        "path": str(tmp_path / "m-00002-of-00002.gguf"),
                        "role": "engram",
                        "size": 11,
                        "sha256": SHA_A,
                        "sha256_origin": "hf-lfs",
                        "present": False,
                        "source": {
                            "repo": "org/repo",
                            "revision": REV,
                            "path": "m-00002-of-00002.gguf",
                        },
                    },
                ],
            }
        ],
        "llama_cpp": [
            {
                "id": "fork",
                "repo": "https://example.invalid/llama.cpp",
                "commit": "c" * 40,
            }
        ],
        "datasets": [],
        "harnesses": [],
        "seeds": [],
        "splits": {},
    }


def test_committed_manifest_is_valid() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST)
    files = manifest.all_files()
    assert {m.id for m in manifest.models} >= {"ud-q4_k_xl", "bf16"}
    assert all(len(f.sha256) == 64 for f in files)
    assert {p.id for p in manifest.llama_cpp} >= {"serving-fork"}
    ud = [f.path.name for f in manifest.model("ud-q4_k_xl").files]
    assert "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" in ud
    assert "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" in ud
    assert "Qwen4-35B-A3B-engram-Q8_0.gguf_file" in ud
    assert len(manifest.model("bf16").files) == 3


def test_valid_manifest_parses(tmp_path: Path) -> None:
    manifest = parse_manifest(_manifest(tmp_path))
    model = manifest.model("m")
    assert [f.path.name for f in model.load_files()] == ["m-00001-of-00002.gguf"]
    with pytest.raises(KeyError):
        manifest.model("missing")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d["models"][0]["files"][0].update(sha256="xyz"), "sha256"),
        (lambda d: d["models"][0]["files"][0].update(size=0), "size"),
        (lambda d: d["models"][0]["files"][0].update(role="weights"), "role"),
        (lambda d: d["models"][0]["files"][0].update(path="relative.gguf"), "absolute"),
        (
            lambda d: d["models"][0]["files"][0].update(sha256_origin="hf-lfs"),
            "local hash",
        ),
        (lambda d: d["models"][0]["files"][1].pop("source"), "absent file"),
        (lambda d: d["models"][0]["files"][0].update(extra=1), "unknown keys"),
        (
            lambda d: d["models"][0]["load"].append(d["models"][0]["files"][1]["path"]),
            "not present",
        ),
        (lambda d: d["models"][0]["load"].append("/nowhere.gguf"), "not in files"),
        (
            lambda d: d["models"].append(copy.deepcopy(d["models"][0])),
            "duplicate id",
        ),
        (
            lambda d: (
                d["models"].append({**copy.deepcopy(d["models"][0]), "id": "m2"})
                or d["models"][1]["files"][0].update(size=8)
            ),
            "pinned twice with different pins",
        ),
        (lambda d: d["llama_cpp"][0].update(commit="abc"), "commit"),
        (lambda d: d.pop("seeds"), "missing"),
        (lambda d: d.update(splits=[]), "splits"),
        (lambda d: d.update(datasets=[{"id": "x"}, {"id": "x"}]), "duplicate id"),
        (lambda d: d.update(schema_version=2), "schema_version"),
    ],
)
def test_invalid_manifests_are_rejected(
    tmp_path: Path, mutate: Any, message: str
) -> None:
    raw = _manifest(tmp_path)
    mutate(raw)
    with pytest.raises(ManifestError, match=message):
        parse_manifest(raw)


def test_reserved_sections_accept_later_entries(tmp_path: Path) -> None:
    raw = _manifest(tmp_path)
    raw["datasets"] = [{"id": "mmlu-pro", "revision": "r1"}]
    raw["splits"] = {"working": {"ids": [1, 2]}}
    assert parse_manifest(raw).reserved["datasets"] == [
        {"id": "mmlu-pro", "revision": "r1"}
    ]


def test_verify_files_detects_changes(tmp_path: Path) -> None:
    raw = _manifest(tmp_path)
    manifest = parse_manifest(raw)
    cache = HashCache(tmp_path / "cache.json")
    statuses = [c.status for c in verify_files(manifest, cache)]
    assert statuses == ["ok", "absent"]

    Path(raw["models"][0]["files"][0]["path"]).write_bytes(b"WEIGHTS")
    assert verify_files(manifest, cache)[0].status == "sha256-mismatch"
    Path(raw["models"][0]["files"][0]["path"]).write_bytes(b"short")
    assert verify_files(manifest, None)[0].status == "size-mismatch"


def test_hash_cache_reuses_and_invalidates(tmp_path: Path) -> None:
    target = tmp_path / "f.bin"
    target.write_bytes(b"one")
    cache_path = tmp_path / "cache.json"
    first = HashCache(cache_path).sha256(target)
    assert HashCache(cache_path).lookup(target) == first
    target.write_bytes(b"two!")
    assert HashCache(cache_path).lookup(target) is None
    assert HashCache(cache_path).sha256(target) == sha256_file(target)


def test_manifest_yaml_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(_manifest(tmp_path)))
    assert load_manifest(path).model("m").files[1].sha256 == SHA_A


def test_absent_pin_still_verifies_a_file_that_appears(tmp_path: Path) -> None:
    raw = _manifest(tmp_path)
    manifest = parse_manifest(raw)
    Path(raw["models"][0]["files"][1]["path"]).write_bytes(b"not the pinned bytes")
    assert verify_files(manifest, None)[1].status == "size-mismatch"
    Path(raw["models"][0]["files"][1]["path"]).write_bytes(b"x" * 11)
    assert (
        verify_files(manifest, HashCache(tmp_path / "c.json"))[1].status
        == "sha256-mismatch"
    )


def test_verify_rejects_unknown_model_ids(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text(yaml.safe_dump(_manifest(tmp_path)))
    assert main(["verify", "--manifest", str(path), "--no-hash", "--model", "m"]) == 0
    assert (
        main(
            [
                "verify",
                "--manifest",
                str(path),
                "--no-hash",
                "--model",
                "m",
                "--model",
                "typo",
            ]
        )
        == 2
    )


def test_duplicate_yaml_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text("schema_version: 2\n" + yaml.safe_dump(_manifest(tmp_path)))
    with pytest.raises(ManifestError, match="duplicate key"):
        load_manifest(path)


def test_hash_cache_misses_after_mtime_preserving_rewrite(tmp_path: Path) -> None:
    target = tmp_path / "f.bin"
    target.write_bytes(b"aaaa")
    cache = HashCache(tmp_path / "cache.json")
    cache.sha256(target)
    st = target.stat()
    target.write_bytes(b"bbbb")
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert cache.lookup(target) is None
    assert cache.sha256(target) == sha256_file(target)


def test_hash_cache_writers_merge(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    a, b = HashCache(cache_path), HashCache(cache_path)
    fa, fb = tmp_path / "a", tmp_path / "b"
    fa.write_bytes(b"a")
    fb.write_bytes(b"b")
    a.record(FileStamp.of(fa), "1" * 64)
    b.record(FileStamp.of(fb), "2" * 64)
    fresh = HashCache(cache_path)
    assert fresh.lookup(fa) == "1" * 64
    assert fresh.lookup(fb) == "2" * 64


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(models=[]), "models: empty"),
        (lambda d: d.update(llama_cpp=[]), "llama_cpp: empty"),
        (lambda d: d.update(schema_version=True), "schema_version"),
    ],
)
def test_empty_or_mistyped_top_level_is_rejected(
    tmp_path: Path, mutate: Any, message: str
) -> None:
    raw = _manifest(tmp_path)
    mutate(raw)
    with pytest.raises(ManifestError, match=message):
        parse_manifest(raw)


def test_malformed_yaml_is_reported_as_invalid(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text("? [bad, key]\n: 1\n")
    assert main(["validate", "--manifest", str(path)]) == 1


def test_non_string_keys_are_reported_as_invalid(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text("4: x\nunexpected: y\n")
    assert main(["validate", "--manifest", str(path)]) == 1
    with pytest.raises(ManifestError, match="not a string"):
        parse_manifest({4: "x", "unexpected": "y"})


def test_cache_path_ending_in_lock(tmp_path: Path) -> None:
    target = tmp_path / "f.bin"
    target.write_bytes(b"x")
    cache = HashCache(tmp_path / "cache.lock")
    assert cache.sha256(target) == sha256_file(target)
    assert HashCache(tmp_path / "cache.lock").lookup(target) == sha256_file(target)


def test_models_may_share_an_identical_pin(tmp_path: Path) -> None:
    raw = _manifest(tmp_path)
    raw["models"].append({**copy.deepcopy(raw["models"][0]), "id": "m2"})
    manifest = parse_manifest(raw)
    assert manifest.model("m2").load_files() == manifest.model("m").load_files()
