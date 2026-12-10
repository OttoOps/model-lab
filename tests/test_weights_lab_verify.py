from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

pytest.importorskip("gguf")

from gguf import GGUFWriter  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

from model_lab.weights_lab import speedrun, verify  # noqa: E402
from model_lab.weights_lab.edits import Editor  # noqa: E402
from model_lab.weights_lab.gguf_io import ShardSet  # noqa: E402
from model_lab.weights_lab.hashing import sha256_file  # noqa: E402
from model_lab.weights_lab.manifest import Model  # noqa: E402
from model_lab.weights_lab.prompts import BENCH2_CASES  # noqa: E402
from model_lab.weights_lab.serve import (  # noqa: E402
    SERVER_PROFILES,
    load_check_command,
    server_command,
)
from model_lab.weights_lab.verify import VerifyError  # noqa: E402

Q = GGMLQuantizationType
ARCH = "qwen4exp"
GATE = "blk.0.ffn_gate_exps.weight"
ENGRAM = "per_layer_token_embd.weight"


def _raw(qtype: Q, shape: tuple[int, ...], seed: int) -> np.ndarray:
    block, size = GGML_QUANT_SIZES[qtype]
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, (*shape[:-1], shape[-1] // block * size), np.uint8)
    blocks = raw.reshape(-1, size)
    d = rng.uniform(1e-3, 1e-2, (blocks.shape[0], 2)).astype(np.float16)
    f16 = d.view(np.uint8).reshape(-1, 4)
    if qtype == Q.Q6_K:
        blocks[:, 208:210] = f16[:, 0:2]
    elif qtype == Q.Q8_0:
        blocks[:, 0:2] = f16[:, 0:2]
    else:
        blocks[:, 0:4] = f16
    return raw


def _write(path: Path, tensors: dict[str, tuple[np.ndarray, Q]], split: bool) -> None:
    writer = GGUFWriter(path, ARCH)
    if split:
        writer.add_uint32("split.tensors.count", len(tensors) + 1)
        writer.add_uint32(f"{ARCH}.block_count", 1)
        writer.add_uint32(f"{ARCH}.expert_count", 4)
        writer.add_uint32(f"{ARCH}.expert_used_count", 2)
        writer.add_uint32(f"{ARCH}.ple.ngram_size", 3)
        writer.add_uint32(f"{ARCH}.ple.heads_per_ngram", 2)
    for name, (data, qtype) in tensors.items():
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _pin(path: Path, role: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "role": role,
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
        "sha256_origin": "local",
        "present": True,
    }


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    stock = tmp_path / "stock"
    stock.mkdir()
    shard = stock / "m-00001-of-00002.gguf"
    engram = stock / "engram-Q8_0.gguf_file"
    drafter = stock / "d.gguf"
    _write(
        shard,
        {
            GATE: (_raw(Q.Q4_K, (4, 8, 512), 1), Q.Q4_K),
            "blk.0.attn_q.weight": (_raw(Q.Q8_0, (8, 64), 2), Q.Q8_0),
            "output.weight": (_raw(Q.Q6_K, (6, 256), 4), Q.Q6_K),
        },
        split=True,
    )
    _write(engram, {ENGRAM: (_raw(Q.Q8_0, (40, 128), 3), Q.Q8_0)}, split=False)
    _write(drafter, {"blk.0.d.weight": (_raw(Q.Q8_0, (4, 64), 5), Q.Q8_0)}, split=False)
    manifest = {
        "schema_version": 1,
        "models": [
            {
                "id": "m",
                "description": "t",
                "load": [str(shard), str(engram)],
                "files": [_pin(shard, "shard"), _pin(engram, "engram")],
            },
            {
                "id": "d",
                "description": "t",
                "load": [str(drafter)],
                "files": [_pin(drafter, "drafter")],
            },
        ],
        "llama_cpp": [{"id": "x", "repo": "r", "commit": "a" * 40}],
        "datasets": [],
        "harnesses": [],
        "seeds": [],
        "splits": {},
    }
    mpath = tmp_path / "manifest.yaml"
    mpath.write_text(yaml.safe_dump(manifest))
    monkeypatch.setattr(verify, "DEFAULT_CACHE", tmp_path / "hashes.json")
    monkeypatch.setattr(verify, "WORK", tmp_path / "verify-out")
    monkeypatch.setattr(speedrun, "CANONICAL_LOG", tmp_path / "canonical.log")
    made = verify.make_noop(
        tmp_path / "work", tmp_path / "log", "m", GATE, manifest_path=mpath
    )
    return {
        "manifest": mpath,
        "log": tmp_path / "log",
        "copy": Path(made["copy"][0]),
        "shard": shard,
        "engram": engram,
        "drafter": drafter,
        "tmp": tmp_path,
    }


def _target(lab: dict[str, Path]) -> verify.Target:
    return verify.resolve(
        lab["log"],
        [lab["copy"]],
        manifest_path=lab["manifest"],
        hash_cache=lab["tmp"] / "hashes.json",
    )


def test_noop_edit_keeps_the_stock_bytes(lab: dict[str, Path]) -> None:
    t = _target(lab)
    assert t.entry["id"] == "0001-block"
    assert t.entry["bytes_changed"] == 0
    assert t.sha256[lab["copy"].name] == sha256_file(lab["shard"])
    assert t.root == {lab["copy"].name: sha256_file(lab["shard"])}
    assert t.model.load == (lab["copy"], lab["engram"].resolve())


def test_resolve_refuses_a_copy_off_its_head(lab: dict[str, Path]) -> None:
    with pytest.raises(VerifyError, match="not the head"):
        verify.resolve(
            lab["log"], [lab["copy"]], "0000-x", manifest_path=lab["manifest"]
        )
    with pytest.raises(VerifyError, match="not the working copy"):
        verify.resolve(lab["log"], [lab["shard"]], manifest_path=lab["manifest"])
    with pytest.raises(VerifyError, match="covers"):
        verify.resolve(lab["log"], [lab["engram"]], manifest_path=lab["manifest"])
    os.chmod(lab["copy"], 0o600)
    with lab["copy"].open("r+b") as f:
        f.seek(-1, os.SEEK_END)
        f.write(b"\x01")
    with pytest.raises(VerifyError, match="does not hash"):
        _target(lab)
    (lab["log"] / "0002-block.pending").mkdir()
    with pytest.raises(VerifyError, match="in flight"):
        _target(lab)


def test_held_excludes_an_editor_both_ways(lab: dict[str, Path]) -> None:
    with (
        verify.held(lab["log"], [lab["copy"]]),
        pytest.raises(Exception, match="another editor holds|open for writing"),
    ):
        Editor(
            ShardSet([lab["copy"]], writable=True), lab["log"], extra=[lab["engram"]]
        )
    ed = Editor(
        ShardSet([lab["copy"]], writable=True), lab["log"], extra=[lab["engram"]]
    )
    try:
        with (
            pytest.raises(VerifyError, match="an editor holds"),
            verify.held(lab["log"], [lab["copy"]]),
        ):
            pass
    finally:
        ed.close()


def test_resolve_refuses_files_llama_cpp_would_add(lab: dict[str, Path]) -> None:
    stray = lab["copy"].with_name(lab["copy"].name.replace("00001-of", "00002-of"))
    stray.write_bytes(b"x")
    with pytest.raises(VerifyError, match="would also load"):
        _target(lab)
    other = lab["tmp"] / "other"
    other.mkdir()
    override = other / stray.name
    override.write_bytes(b"y")
    verify.check_loader_files([lab["copy"], override])
    stray.unlink()
    with pytest.raises(VerifyError, match="comma or quote"):
        verify.check_loader_files([lab["copy"], lab["tmp"] / "a,b.gguf"])


def test_server_env_drops_llama_settings_and_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLAMA_ARG_MODEL_URL", "http://x/m.gguf")
    monkeypatch.setenv("GGML_CUDA_X", "1")
    env = verify.server_env(tmp_path, {"GGML_CUDA_GRAPH_OPT": "2"})
    assert "LLAMA_ARG_MODEL_URL" not in env and "GGML_CUDA_X" not in env
    assert env["GGML_CUDA_GRAPH_OPT"] == "2"
    assert env["XDG_CONFIG_HOME"] == str(tmp_path / "xdg-config")
    monkeypatch.setattr(verify, "SYSTEM_CONFIG", tmp_path)
    with pytest.raises(VerifyError, match="would apply"):
        verify.server_env(tmp_path, {})


def test_resolve_refuses_an_unpinned_extra(lab: dict[str, Path]) -> None:
    m = yaml.safe_load(lab["manifest"].read_text())
    elsewhere = str(lab["tmp"] / "elsewhere.gguf_file")
    m["models"][0]["load"][1] = m["models"][0]["files"][1]["path"] = elsewhere
    lab["manifest"].write_text(yaml.safe_dump(m))
    with pytest.raises(VerifyError, match="no pin"):
        _target(lab)
    m = yaml.safe_load(lab["manifest"].read_text())
    m["models"][0]["load"][1] = m["models"][0]["files"][1]["path"] = str(lab["engram"])
    m["models"][0]["files"][1]["sha256"] = "0" * 64
    lab["manifest"].write_text(yaml.safe_dump(m))
    with pytest.raises(VerifyError, match="does not match its pin"):
        _target(lab)


def test_record_writes_private_numbered_checks(lab: dict[str, Path]) -> None:
    t = _target(lab)
    binary = lab["drafter"]
    first = verify.record(
        t, "load", True, {"x": 1}, started="s", binary=binary, out=lab["tmp"]
    )
    second = verify.record(
        t, "hashes", False, {}, started="s", binary=binary, out=lab["tmp"]
    )
    assert first.name == "0001-load.json" and second.name == "0002-hashes.json"
    assert stat.S_IMODE(first.stat().st_mode) == 0o600
    assert stat.S_IMODE(first.parent.stat().st_mode) == 0o700
    got = verify.recorded(lab["log"], "0001-block")
    assert [(r["check"], r["passed"]) for r in got] == [
        ("load", True),
        ("hashes", False),
    ]
    assert got[0]["entry"]["sha256"] == t.entry["sha256"]
    assert got[0]["binary"]["sha256"] == sha256_file(binary)
    assert [p.name for p in first.parent.iterdir() if p.name.startswith(".")] == []
    ed = Editor(
        ShardSet([lab["copy"]], writable=True), lab["log"], extra=[lab["engram"]]
    )
    ed.close()


FAKE_SERVER = r"""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
port = int(args[args.index("--port") + 1])
alias = args[args.index("--alias") + 1]
print("fake server", " ".join(args), flush=True)
for name in os.environ.get("FAKE_UNUSED", "").split():
    print(f"W model has unused tensor {name} (size = 8 bytes) -- ignoring", flush=True)
if os.environ.get("FAKE_CRASH"):
    sys.exit(3)
bad = os.environ.get("FAKE_INVALID")
if bad and "--check-tensors" in args:
    print("ggml_validate_row_data: found inf value at block 0", flush=True)
    print(f"llama_model_load: error loading model: tensor '{bad}' has invalid data")
    sys.exit(1)
reply = os.environ.get("FAKE_REPLY", "same")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/models":
            self._send({"data": [{"id": alias}]})
            return
        self._send({"status": "ok"})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send({"tokens": list(range(len(req["content"].split())))})
            return
        t = {"prompt_n": 10, "prompt_ms": 1.0, "predicted_n": 10,
             "predicted_ms": 4.0, "draft_n": 8, "draft_n_accepted": 4}
        text = reply + req["messages"][0]["content"][:12]
        self._send({"choices": [{"finish_reason": "length",
                                 "message": {"content": text}}], "timings": t})
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def _server(tmp: Path) -> Path:
    path = tmp / "bin" / "llama-server"
    path.parent.mkdir(exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{FAKE_SERVER}")
    path.chmod(0o755)
    return path


def _hash(text: str) -> str:
    return hashlib.sha256(("|" + text).encode()).hexdigest()[:12]


def _session(lab: dict[str, Path], binary: Path, reply: str) -> Path:
    session = lab["tmp"] / "session"
    (session / "raw").mkdir(parents=True)
    pins = [
        [str(p), sha256_file(p)] for p in (lab["shard"], lab["engram"], lab["drafter"])
    ]
    arm = {"label": "a", "model": "m", "drafter": "d"}
    meta = {
        "profile": json.loads(json.dumps(SERVER_PROFILES["serve-262k"].as_dict())),
        "arms": [arm, {**arm, "label": "b"}],
        "pins": [pins, pins],
        "binaries": {
            "llama-server": {"path": str(binary), "sha256": sha256_file(binary)}
        },
    }
    (session / "session.json").write_text(json.dumps(meta))
    cases = []
    for c in BENCH2_CASES:
        assert c.request is not None
        text = reply + c.request["messages"][0]["content"][:12]
        cases.append({"case": c.name, "timings": {"content_hash": _hash(text)}})
    profile = SERVER_PROFILES["serve-262k"]
    model = Model("m", "", (), (lab["shard"], lab["engram"]))
    drafter = Model("d", "", (), (lab["drafter"],))
    for tag in ("a0", "b0"):
        command = server_command(binary, profile, model, drafter, 9000, f"wl-{tag}")
        run = {
            "tag": tag,
            "arm": arm,
            "command": command,
            "env": profile.env,
            "cases": cases,
        }
        (session / f"raw/server-{tag}.json").write_text(json.dumps(run))
    return session


def test_load_check_passes_and_fails_on_invalid_data(
    lab: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _server(lab["tmp"])
    t = _target(lab)
    out = lab["tmp"] / "out-ok"
    out.mkdir()
    passed, result = verify.check_load(t, binary, out)
    assert passed and result["load_s"] is not None
    assert result["env"] == {"CUDA_VISIBLE_DEVICES": ""}
    assert "--check-tensors" in result["command"]

    monkeypatch.setenv("FAKE_INVALID", GATE)
    out = lab["tmp"] / "out-bad"
    out.mkdir()
    passed, result = verify.check_load(t, binary, out)
    assert not passed
    assert result["invalid_tensors"] == [GATE]
    assert result["findings"] == ["found inf value at block 0"]
    assert "exited 1" in result["error"]

    monkeypatch.delenv("FAKE_INVALID")
    monkeypatch.setenv("FAKE_UNUSED", f"blk.9.x {GATE}")
    out = lab["tmp"] / "out-unused"
    out.mkdir()
    passed, result = verify.check_load(t, binary, out)
    assert not passed and result["error"] is None
    assert result["unvalidated_edits"] == [GATE]


def test_hash_check_against_a_stock_session(
    lab: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _server(lab["tmp"])
    session = _session(lab, binary, "same")
    monkeypatch.setenv("FAKE_REPLY", "same")
    rc = verify.main(
        [
            "hashes",
            "--log-dir",
            str(lab["log"]),
            "--copy",
            str(lab["copy"]),
            "--server",
            str(binary),
            "--reference",
            str(session),
            "--no-lane",
            "--manifest",
            str(lab["manifest"]),
        ]
    )
    assert rc == 0
    rec = verify.recorded(lab["log"], "0001-block")[-1]
    assert rec["check"] == "hashes" and rec["passed"]
    assert set(rec["result"]["hashes"]) == {c.name for c in BENCH2_CASES}
    cmd = rec["result"]["command"]
    assert cmd[cmd.index("--model") + 1] == str(lab["copy"])
    assert cmd[cmd.index("--model-draft") + 1] == str(lab["drafter"])
    assert "fake server" in (lab["tmp"] / "canonical.log").read_text()

    monkeypatch.setenv("FAKE_REPLY", "drift")
    t = _target(lab)
    out = lab["tmp"] / "out-drift"
    out.mkdir()
    passed, result = verify.check_hashes(
        t,
        binary,
        out,
        session=session,
        lane=False,
        manifest_path=lab["manifest"],
    )
    assert not passed
    assert result["mismatched"] == [c.name for c in BENCH2_CASES]
    assert result["reference"]["extra_as_run"] == {lab["engram"].name: True}
    assert result["drafter_types"] == ["Q8_0"]


def test_a_check_that_cannot_finish_is_recorded_and_the_rest_run(
    lab: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _server(lab["tmp"])
    session = _session(lab, binary, "same")
    monkeypatch.setenv("FAKE_CRASH", "1")
    rc = verify.main(
        [
            "all",
            "--log-dir",
            str(lab["log"]),
            "--copy",
            str(lab["copy"]),
            "--server",
            str(binary),
            "--reference",
            str(session),
            "--no-lane",
            "--manifest",
            str(lab["manifest"]),
        ]
    )
    assert rc == 1
    got = verify.recorded(lab["log"], "0001-block")
    assert [(r["check"], r["passed"]) for r in got] == [
        ("load", False),
        ("hashes", False),
    ]
    assert "the served run failed" in got[1]["result"]["error"]
    assert got[0]["binary"]["libraries"] == {}


def test_reference_refuses_another_build_or_stock(lab: dict[str, Path]) -> None:
    binary = _server(lab["tmp"])
    session = _session(lab, binary, "same")
    t = _target(lab)
    with pytest.raises(VerifyError, match="another llama-server"):
        verify.reference(session, "0" * 64, t, BENCH2_CASES, lab["manifest"])
    other = verify.Target(
        t.log_dir, t.entry, t.files, t.extra, t.sha256, {t.files[0].name: "f" * 64}
    )
    with pytest.raises(VerifyError, match="did not run the stock"):
        verify.reference(
            session, sha256_file(binary), other, BENCH2_CASES, lab["manifest"]
        )
    rec = json.loads((session / "raw/server-b0.json").read_text())
    good = json.dumps(rec)
    rec["command"] += ["--n-gpu-layers", "0"]
    (session / "raw/server-b0.json").write_text(json.dumps(rec))
    with pytest.raises(VerifyError, match="another command"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])
    rec = json.loads(good)
    rec["command"] = {"--port": "x"}
    (session / "raw/server-b0.json").write_text(json.dumps(rec))
    with pytest.raises(VerifyError, match="malformed command"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])
    rec = json.loads(good)
    rec["cases"].pop()
    (session / "raw/server-b0.json").write_text(json.dumps(rec))
    with pytest.raises(VerifyError, match="has no"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])
    rec = json.loads(good)
    rec["cases"][0]["timings"]["content_hash"] = "other"
    (session / "raw/server-b0.json").write_text(json.dumps(rec))
    with pytest.raises(VerifyError, match="short_code_g"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])
    meta = json.loads((session / "session.json").read_text())
    meta["pins"][0][2][1] = "0" * 64
    (session / "session.json").write_text(json.dumps(meta))
    with pytest.raises(VerifyError, match="different files"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])
    meta["pins"][1] = meta["pins"][0]
    (session / "session.json").write_text(json.dumps(meta))
    with pytest.raises(VerifyError, match="another d.gguf"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])
    meta["profile"]["args"] = []
    (session / "session.json").write_text(json.dumps(meta))
    with pytest.raises(VerifyError, match="another serve-262k profile"):
        verify.reference(session, sha256_file(binary), t, BENCH2_CASES, lab["manifest"])


def test_load_check_command_is_cpu_only(lab: dict[str, Path]) -> None:
    cmd = load_check_command(Path("srv"), _target(lab).model, 9000, "a")
    assert cmd[cmd.index("--device") + 1] == "none"
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "0"
    assert cmd[cmd.index("--shard") + 1] == str(lab["engram"].resolve())
    assert "--check-tensors" in cmd and "--model-draft" not in cmd


def _profile(path: Path, kernels: dict[str, tuple[int, int]]) -> Path:
    db = sqlite3.connect(path)
    db.execute("create table StringIds (id integer, value text)")
    db.execute(
        "create table CUPTI_ACTIVITY_KIND_KERNEL "
        "(start integer, end integer, demangledName integer)"
    )
    for i, (name, (count, ns)) in enumerate(kernels.items()):
        db.execute("insert into StringIds values (?, ?)", (i, name))
        for _ in range(count):
            db.execute(
                "insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, ?)", (0, ns, i)
            )
    db.commit()
    db.close()
    return path


MMQ = "void mul_mat_q<(ggml_type){t}, (int)8, (bool)0>(const char *, float *, int)"
NORM = "void rms_norm_f32<float, (int)512>(const float *, float *, int)"


def test_kernel_summary_groups_by_type_and_diffs(tmp_path: Path) -> None:
    base = verify.kernel_summary(
        _profile(
            tmp_path / "b.sqlite",
            {MMQ.format(t=12): (3, 2000), NORM: (2, 1000)},
        )
    )
    cand = verify.kernel_summary(
        _profile(
            tmp_path / "c.sqlite",
            {MMQ.format(t=12): (2, 2000), MMQ.format(t=14): (1, 3000), NORM: (2, 1000)},
        )
    )
    assert base["kernels"][0] == {
        "kernel": "mul_mat_q<(ggml_type)12, (int)8, (bool)0>",
        "types": ["Q4_K"],
        "count": 3,
        "total_us": 6.0,
    }
    assert cand["by_type"]["Q6_K"]["count"] == 1
    diff = verify.kernel_diff(cand, base)
    assert diff["only_candidate"] == ["mul_mat_q<(ggml_type)14, (int)8, (bool)0>"]
    assert diff["only_baseline"] == []
    assert diff["by_type"]["Q4_K"]["baseline_count"] == 3
    assert diff["by_type"]["Q4_K"]["candidate_count"] == 2


def test_kernel_types_read_template_arguments_and_names() -> None:
    assert verify.kernel_types(MMQ.format(t=14)) == ["Q6_K"]
    assert verify.kernel_types("void mul_mat_vec_q8_0_f32(const void *)") == ["Q8_0"]
    assert verify.kernel_types("void dequantize_block_q4_K<float>(x)") == ["Q4_K"]
    assert verify.kernel_types(NORM) == []


def test_attribution_says_how_far_the_profile_reaches() -> None:
    a = verify.attribution
    assert a("CPU", "Q8_0", {"Q8_0"}, None, set()).startswith("none")
    assert a("GPU", "Q6_K", set(), None, set()).startswith("none")
    assert a("GPU", "Q6_K", {"Q6_K"}, None, set()).startswith("unknown")
    assert a("GPU", "Q6_K", {"Q6_K"}, {"Q6_K"}, set()).startswith("shared")
    assert a("GPU", "Q6_K", {"Q6_K"}, {"Q4_K"}, {"Q6_K"}).startswith("shared")
    assert a("GPU", "Q6_K", {"Q6_K"}, {"Q4_K"}, {"Q4_K"}).startswith("direct")


def test_an_unreadable_profile_is_a_failed_check(tmp_path: Path) -> None:
    sqlite3.connect(tmp_path / "empty.sqlite").close()
    with pytest.raises(sqlite3.Error):
        verify.kernel_summary(tmp_path / "empty.sqlite")


def test_a_queued_lane_job_is_killed_with_its_wait(tmp_path: Path) -> None:
    script = tmp_path / "queued.sh"
    script.write_text("trap 'echo ticket' TERM\nsleep 30 &\nwait $!\nsleep 30\n")
    proc = subprocess.Popen(["bash", str(script)], start_new_session=True)
    time.sleep(0.3)
    start = time.monotonic()
    verify.stop_lane_job(proc, tmp_path / "not-started")
    assert proc.returncode == -9 and time.monotonic() - start < 5


def test_a_started_lane_job_gets_sigterm(tmp_path: Path) -> None:
    script = tmp_path / "started.sh"
    script.write_text("trap 'exit 7' TERM\nsleep 30 &\nwait $!\n")
    (tmp_path / "started").touch()
    proc = subprocess.Popen(["bash", str(script)], start_new_session=True)
    time.sleep(0.3)
    verify.stop_lane_job(proc, tmp_path / "started")
    assert proc.returncode == 7


def test_the_lane_child_refuses_a_file_changed_while_queued(
    lab: dict[str, Path],
) -> None:
    t = _target(lab)
    job = lab["tmp"] / "job.json"
    stamped = {k: asdict(v) for k, v in t.stamped.items()}
    job.write_text(json.dumps({"stamps": stamped}))
    os.utime(lab["engram"], ns=(1, 1))
    with pytest.raises(verify.StaleInput, match="changed before the lane started"):
        verify.serve_job(job)
    assert verify.main(["serve", "--job", str(job)]) == verify.STALE_RC
    lab["engram"].unlink()
    with pytest.raises(verify.StaleInput, match="is gone"):
        verify.serve_job(job)


def test_check_loaded_refuses_a_library_outside_the_snapshot(tmp_path: Path) -> None:
    lib = next(Path("/usr/lib/x86_64-linux-gnu").glob("libz.so.1*"), None)
    if lib is None:
        pytest.skip("no libz to load")
    binary = tmp_path / "bin" / "llama-server"
    binary.parent.mkdir()
    binary.write_bytes(b"")
    copy = binary.parent / "libggml-probe.so"
    shutil.copy(lib, copy)
    ctypes.CDLL(str(copy))
    build = verify.stamps(verify.build_files(binary))
    assert str(copy) in verify.check_loaded(os.getpid(), binary, build)
    with pytest.raises(verify.StaleInput, match="libggml-probe"):
        verify.check_loaded(os.getpid(), binary, verify.stamps([binary]))
    alias = tmp_path / "alias"
    alias.symlink_to(binary.parent)
    aliased = verify.stamps(verify.build_files(alias / binary.name))
    assert str(copy) in verify.check_loaded(os.getpid(), binary, aliased)


def test_kernel_key_keeps_template_arguments() -> None:
    assert verify.kernel_key(NORM) == "rms_norm_f32<float, (int)512>"
    assert verify.kernel_key("ggml_cuda_mapped_copy_batch(x)") == (
        "ggml_cuda_mapped_copy_batch"
    )


def test_type_changes_cover_grafts_swaps_and_reverts(tmp_path: Path) -> None:
    graft: dict[str, Any] = {
        "id": "0001-graft",
        "kind": "graft",
        "site": {
            "tensors": [
                {"tensor": "a", "type": "Q4_K", "new_type": "Q8_0"},
                {"tensor": "b", "type": "Q4_K", "new_type": "Q4_K"},
            ]
        },
    }
    swap: dict[str, Any] = {
        "id": "0002-shard-swap",
        "kind": "shard-swap",
        "site": {"tensor": ENGRAM, "from": {"type": "Q8_0"}, "to": {"type": "BF16"}},
    }
    for e in (graft, swap):
        (tmp_path / e["id"]).mkdir()
        (tmp_path / e["id"] / "manifest.json").write_text(json.dumps(e))
    assert verify.type_changes(tmp_path, graft) == [
        {"tensor": "a", "from": "Q4_K", "to": "Q8_0"}
    ]
    assert verify.type_changes(tmp_path, swap) == [
        {"tensor": ENGRAM, "from": "Q8_0", "to": "BF16"}
    ]
    revert = {"id": "0003-revert", "kind": "revert", "reverts": "0001-graft"}
    assert verify.type_changes(tmp_path, revert) == [
        {"tensor": "a", "from": "Q8_0", "to": "Q4_K"}
    ]
    assert verify.type_changes(tmp_path, {"kind": "block", "site": {}}) == []
