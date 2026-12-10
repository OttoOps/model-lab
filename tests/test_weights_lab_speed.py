from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from model_lab.weights_lab import band, speedrun
from model_lab.weights_lab.hashing import sha256_file
from model_lab.weights_lab.manifest import load_manifest
from model_lab.weights_lab.prompts import (
    ALL_CASES,
    LONG_76K_SHA256,
    archival_prompt,
    blocks_for,
    long_request,
)
from model_lab.weights_lab.serve import SERVE_262K_SERVER, bench_command, server_command
from model_lab.weights_lab.timings import RequestTimings
from model_lab.weights_lab.vram import parse_apps, parse_used_mib, peak_in_window

REPO = Path(__file__).resolve().parent.parent


def _resp(
    prompt_n: int = 100,
    predicted_n: int = 1200,
    draft_n: int | None = 1398,
    accepted: int | None = 732,
    content: str = "x",
) -> dict[str, Any]:
    timings: dict[str, Any] = {
        "cache_n": 0,
        "prompt_n": prompt_n,
        "prompt_ms": 50.0,
        "predicted_n": predicted_n,
        "predicted_ms": 2018.79,
    }
    if draft_n is not None:
        timings["draft_n"] = draft_n
        timings["draft_n_accepted"] = accepted
    return {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": content, "reasoning_content": "r"},
            }
        ],
        "timings": timings,
    }


def test_long_76k_request_matches_bench2_file() -> None:
    body = json.dumps(long_request(45, 1.0)).encode()
    assert hashlib.sha256(body).hexdigest() == LONG_76K_SHA256


def test_archival_prompt_shape() -> None:
    text = archival_prompt(3)
    assert "blocks 0000 to 0002" in text
    assert text.count("[BLOCK ") == 3
    assert text.endswith("note=alpha_59_beta_59")


def test_blocks_for() -> None:
    assert blocks_for(32768, 50, 1000, 256) == 32
    with pytest.raises(ValueError):
        blocks_for(1000, 50, 1000, 256)


def test_case_names_unique_and_depths_cover_band() -> None:
    names = [c.name for c in ALL_CASES]
    assert len(names) == len(set(names))
    depths = {c.target_tokens for c in ALL_CASES if c.target_tokens}
    assert depths == {32768, 131072, 262144}


def test_timings_match_server_log_mean_len() -> None:
    t = RequestTimings.from_response(_resp())
    m = t.metrics()
    assert t.spec_cycles == 1200 - 1 - 732
    assert m["mean_len"] == pytest.approx(2.57, abs=0.005)
    assert m["acceptance"] == pytest.approx(732 / 1398)
    assert m["ms_per_cycle"] == pytest.approx(2018.79 / 1200 * (1199 / 467))
    assert m["tg_tps"] == pytest.approx(1200 / 2.01879)
    assert m["pp_tps"] == pytest.approx(2000.0)
    assert t.finish_reason == "length"
    assert t.content_hash == hashlib.sha256(b"r|x").hexdigest()[:12]


def test_timings_without_drafter() -> None:
    m = RequestTimings.from_response(_resp(draft_n=None, accepted=None)).metrics()
    assert "acceptance" not in m
    assert m["mean_len"] == 1.0
    assert m["ms_per_cycle"] == pytest.approx(m["ms_per_token"])


def test_timings_requires_timings() -> None:
    with pytest.raises(ValueError):
        RequestTimings.from_response({"choices": []})


def test_vram_parsing() -> None:
    assert parse_used_mib("29345\n") == 29345
    assert parse_used_mib("29345 MiB") == 29345
    assert parse_used_mib("[N/A]") is None
    assert parse_apps("5225, 504\n7353, 475 MiB\nbad\n") == {5225: 504, 7353: 475}
    samples = [(1.0, 10), (2.0, 30), (3.0, 20), (4.0, 50)]
    assert peak_in_window(samples, 1.5, 3.5) == 30
    assert peak_in_window(samples, 5.0, 6.0) is None


def test_server_command_uses_serving_flags() -> None:
    manifest = load_manifest()
    cmd = server_command(
        Path("/bin/srv"),
        SERVE_262K_SERVER,
        manifest.model("ud-q4_k_xl"),
        manifest.model("dflash2-q8_0-mv48k"),
        8092,
        "x",
    )
    joined = " ".join(cmd)
    assert "--shard /srv/models/unsloth-qwen4-35b-a3b-gguf/engram/" in joined
    assert "--spec-type draft-dflash2 --spec-draft-n-max 4" in joined
    assert "--ctx-size 282624" in joined
    assert cmd.count("--spec-type") == 1
    assert "--port 8092" in joined and "8080" not in cmd
    no_draft = server_command(
        Path("/bin/srv"),
        SERVE_262K_SERVER,
        manifest.model("ud-q4_k_xl"),
        None,
        8092,
        "x",
    )
    assert "--spec-type" not in no_draft and "--model-draft" not in no_draft


def test_bench_command_translates_overrides() -> None:
    manifest = load_manifest()
    cmd = bench_command(
        Path("/bin/b"),
        SERVE_262K_SERVER,
        manifest.model("ud-q4_k_xl"),
        (0, 32768),
        512,
        128,
        3,
    )
    i = cmd.index("-ot")
    assert cmd[i + 1] == r"^token_embd\.weight$=CUDA0;per_layer_token_embd=CPU"
    assert cmd[cmd.index("-d") + 1] == "0,32768"
    assert cmd[cmd.index("-ctk") + 1] == "q4_0"
    assert cmd[cmd.index("-ub") + 1] == "256"
    assert "--shard" in cmd


def test_ab_schedule_alternates() -> None:
    assert speedrun.ab_schedule(4) == [
        (("a", "a0"), ("b", "b0")),
        (("b", "b1"), ("a", "a1")),
        (("a", "a2"), ("b", "b2")),
        (("b", "b3"), ("a", "a3")),
    ]


def test_parse_bench_json() -> None:
    text = json.dumps(
        [
            {
                "n_prompt": 512,
                "n_gen": 0,
                "n_depth": 0,
                "samples_ts": [1.0, 2.0],
                "avg_ts": 1.5,
                "stddev_ts": 0.5,
            },
            {
                "n_prompt": 0,
                "n_gen": 128,
                "n_depth": 32768,
                "samples_ts": [3.0],
                "avg_ts": 3.0,
                "stddev_ts": 0.0,
            },
        ]
    )
    rows = speedrun.parse_bench_json(text)
    assert [r["test"] for r in rows] == ["pp512", "tg128"]
    assert rows[1]["n_depth"] == 32768


def _obs(values: dict[str, float], metric: str = "tg_tps") -> list[band.Obs]:
    return [
        band.Obs("server", "c", 0, metric, tag[0], int(tag[1:]), v)
        for tag, v in values.items()
    ]


def test_build_band_spread_and_pairs() -> None:
    rows = band.build_band(_obs({"a0": 100.0, "b0": 101.0, "b1": 99.0, "a1": 100.0}))
    (r,) = rows
    assert r.n == 4 and r.median == 100.0 and r.min == 99.0 and r.max == 101.0
    assert r.spread_pct == pytest.approx(2.0)
    assert r.pair_deltas_pct == pytest.approx([1.0, -1.0])
    assert r.band_pct == pytest.approx(1.0)


def test_compare_verdicts_respect_metric_direction() -> None:
    rows = [
        {
            "source": "server",
            "case": "c",
            "metric": "tg_tps",
            "depth": 0,
            "band_pct": 1.0,
        },
        {
            "source": "server",
            "case": "c",
            "metric": "ms_per_cycle",
            "depth": 0,
            "band_pct": 1.0,
        },
    ]
    obs = _obs({"a0": 100.0, "b0": 95.0, "a1": 100.0, "b1": 96.0})
    obs += _obs({"a0": 4.0, "b0": 3.8, "a1": 4.0, "b1": 3.8}, "ms_per_cycle")
    out = {c.metric: c for c in band.compare(rows, obs)}
    assert out["tg_tps"].verdict == "worse"
    assert out["ms_per_cycle"].verdict == "better"
    within = band.compare(rows[:1], _obs({"a0": 100.0, "b0": 100.5}))
    assert within[0].verdict == "within"


def _server_record(
    tag: str, peak: int, desktop: int = 2700, prompt_n: int = 262000
) -> dict[str, Any]:
    t = RequestTimings.from_response(_resp(prompt_n=prompt_n)).as_dict()
    return {
        "tag": tag,
        "vram": {"desktop_mib": desktop},
        "cases": [
            {
                "case": "depth_262k_g",
                "depth": 262144,
                "greedy": True,
                "vram_peak_mib": peak,
                "timings": t,
            },
            {
                "case": "short_code_g",
                "depth": 0,
                "greedy": True,
                "vram_peak_mib": peak - 10,
                "timings": RequestTimings.from_response(_resp(prompt_n=30)).as_dict(),
            },
        ],
    }


@pytest.mark.parametrize(
    ("peak", "verdict"),
    [
        (30000, "PASS"),
        (30559, "PASS"),
        (30560, "MARGINAL"),
        (31071, "MARGINAL"),
        (31072, "FAIL"),
    ],
)
def test_fit_verdict(peak: int, verdict: str) -> None:
    fit = band.fit_verdict(
        [_server_record("a0", peak - 100), _server_record("b0", peak)]
    )
    assert fit is not None
    assert fit.peak_total_mib == peak
    assert fit.margin_mib == 32607 - peak - 1024
    assert fit.verdict == verdict
    assert fit.model_mib == peak - 2700


def test_band_markdown_reports_missing_262k_as_fail() -> None:
    assert "**Fit: FAIL.**" in band.band_markdown([], None, {})
    assert "**Fit (arm b): FAIL.**" in band.compare_markdown([], None)


def test_fit_verdict_by_arm_and_missing() -> None:
    records = [_server_record("a0", 27000), _server_record("b0", 30000)]
    fit_a = band.fit_verdict(records, arm="a")
    assert fit_a is not None and fit_a.peak_total_mib == 27000
    assert band.fit_verdict([]) is None


def test_server_observations_skip_short_prompt_pp() -> None:
    obs = band.server_observations(_server_record("a0", 27000))
    short = {o.metric for o in obs if o.case == "short_code_g"}
    deep = {o.metric for o in obs if o.case == "depth_262k_g"}
    assert "pp_tps" not in short and "pp_tps" in deep
    assert "vram_peak_mib" in deep
    assert {o.depth for o in obs if o.case == "depth_262k_g"} == {262000}


def test_hash_check_collects_distinct_hashes() -> None:
    recs = [_server_record("a0", 1), _server_record("b0", 1)]
    recs[1]["cases"][0]["timings"]["content_hash"] = "other"
    hashes = band.hash_check(recs)
    assert len(hashes["depth_262k_g"]) == 2 and len(hashes["short_code_g"]) == 1


def test_vendored_bench_files_match_manifest() -> None:
    raw = yaml.safe_load((REPO / "src/model_lab/weights_lab/manifest.yaml").read_text())
    entries = [f for h in raw["harnesses"] for f in h.get("files", [])]
    assert entries
    for f in entries:
        assert sha256_file(REPO / f["path"]) == f["sha256"], f["path"]


FAKE_SERVER = r"""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
port = int(sys.argv[sys.argv.index("--port") + 1])
draft = "--model-draft" in sys.argv
alias = sys.argv[sys.argv.index("--alias") + 1]
print("fake server", " ".join(sys.argv[1:]), flush=True)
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
            imposter = "IMPOSTER" in __import__("os").environ
            name = alias.replace("wl-", "imposter-") if imposter else alias
            self._send({"data": [{"id": name}]})
            return
        self._send({"status": "ok"})
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self._send({"tokens": list(range(len(req["content"].split())))})
            return
        __import__("time").sleep(0.1)
        n = sum(len(m["content"].split()) for m in req["messages"])
        t = {"cache_n": 0, "prompt_n": n, "prompt_ms": n / 5.0, "predicted_n": 100,
             "predicted_ms": 400.0}
        if draft:
            t.update(draft_n=120, draft_n_accepted=60)
        self._send({"choices": [{"finish_reason": "length",
                                 "message": {"content": "same"}}], "timings": t})
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""

FAKE_BENCH = r"""
import json, sys
depths = [int(d) for d in sys.argv[sys.argv.index("-d") + 1].split(",")]
rows = []
for d in depths:
    rows.append({"n_prompt": 512, "n_gen": 0, "n_depth": d,
                 "samples_ts": [1000.0, 1001.0], "avg_ts": 1000.5, "stddev_ts": 0.7})
    rows.append({"n_prompt": 0, "n_gen": 128, "n_depth": d,
                 "samples_ts": [200.0, 201.0], "avg_ts": 200.5, "stddev_ts": 0.7})
print(json.dumps(rows))
"""

FAKE_SMI = r"""
import sys, time
if any(a.startswith("--loop-ms") for a in sys.argv):
    while True:
        print("27000", flush=True)
        time.sleep(0.02)
elif any(a.startswith("--query-compute-apps") for a in sys.argv):
    print("1, 500")
else:
    print("2700")
"""


def _script(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


FAKE_OOM_SERVER = r"""
import sys
print("ggml_backend_cuda_buffer_type_alloc_buffer: "
      "cudaMalloc failed: out of memory", flush=True)
sys.exit(1)
"""


def _lab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server_body: str = FAKE_SERVER
) -> tuple[Path, list[str], dict[str, Path]]:
    bindir = tmp_path / "bin"
    bindir.mkdir()
    server = _script(bindir / "llama-server", server_body)
    bench = _script(bindir / "llama-bench", FAKE_BENCH)
    _script(bindir / "nvidia-smi", FAKE_SMI)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(speedrun, "CANONICAL_LOG", tmp_path / "canonical.log")
    monkeypatch.setattr(speedrun, "LOAD_MAX", 1e9)
    monkeypatch.setattr(speedrun, "HASH_CACHE", tmp_path / "hashes.json")
    monkeypatch.setattr(speedrun, "_embed_resident", lambda: False)

    files = {name: tmp_path / name for name in ("m.gguf", "engram.gguf", "d.gguf")}
    for p in files.values():
        p.write_bytes(b"x" * 16)

    def entry(name: str, role: str) -> dict[str, Any]:
        return {
            "path": str(files[name]),
            "role": role,
            "size": 16,
            "sha256": sha256_file(files[name]),
            "sha256_origin": "local",
            "present": True,
        }

    manifest = {
        "schema_version": 1,
        "models": [
            {
                "id": "m",
                "description": "t",
                "load": [str(files["m.gguf"]), str(files["engram.gguf"])],
                "files": [entry("m.gguf", "shard"), entry("engram.gguf", "engram")],
            },
            {
                "id": "d",
                "description": "t",
                "load": [str(files["d.gguf"])],
                "files": [entry("d.gguf", "drafter")],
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
    monkeypatch.chdir(REPO)
    init = [
        "init",
        "--session",
        str(tmp_path / "session"),
        "--server",
        str(server),
        "--bench",
        str(bench),
        "--bench-reps",
        "2",
        "--manifest",
        str(mpath),
    ]
    return tmp_path / "session", init, files


def test_end_to_end_with_fake_binaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, init, _ = _lab(tmp_path, monkeypatch)
    assert (
        speedrun.main(init + ["--a", "m:d", "--b", "m:d", "--port", str(_free_port())])
        == 0
    )
    for i in range(2):
        assert (
            speedrun.main(
                ["pair", "--session", str(session), "--index", str(i), "--no-quiesce"]
            )
            == 0
        )
    assert speedrun.main(["bench-pair", "--session", str(session), "--index", "0"]) == 0

    rec = json.loads((session / "raw/server-a0.json").read_text())
    assert [c["case"] for c in rec["cases"]] == [c.name for c in ALL_CASES]
    deep = next(c for c in rec["cases"] if c["case"] == "depth_262k_g")
    assert 262144 - 256 - 300 <= deep["timings"]["prompt_n"] <= 262144
    assert deep["vram_peak_mib"] == 27000
    assert deep["timings"]["metrics"]["acceptance"] == pytest.approx(0.5)
    assert rec["vram"]["desktop_mib"] == 2700
    assert "fake server" in (session / "raw/server-a0.log").read_text()
    assert "fake server" in (tmp_path / "canonical.log").read_text()

    out = tmp_path / "band"
    assert band.main(["build", str(session), "--out", str(out)]) == 0
    stored = json.loads((out / "band.json").read_text())
    assert stored["fit"]["margin_mib"] == 32607 - 27000 - 1024
    assert stored["fit"]["verdict"] == "PASS"
    metrics = {(r["source"], r["metric"]) for r in stored["rows"]}
    assert ("llama-bench", "pp512_tps") in metrics and (
        "server",
        "ms_per_cycle",
    ) in metrics
    bench_rows = [r for r in stored["rows"] if r["source"] == "llama-bench"]
    assert len(bench_rows) == 2 * 4
    assert all(r["n"] == 2 for r in bench_rows)
    assert {r["depth"] for r in bench_rows} == {0, 32768, 131072, 262144}
    assert all(len(v) == 1 for v in stored["greedy_hashes"].values())
    assert band.main(["compare", str(session), "--band", str(out / "band.json")]) == 0
    cmp = json.loads((session / "compare.json").read_text())
    assert cmp["rows"] and {r["verdict"] for r in cmp["rows"]} == {"within"}

    monkeypatch.setattr(speedrun, "LOAD_MAX", -1.0)
    assert speedrun.main(["bench-pair", "--session", str(session), "--index", "1"]) == 3
    assert not list((session / "raw").glob("bench-*1.json"))
    moved = sorted(
        p.name.split(".")[0] for p in (session / "raw/contended").glob("*.json")
    )
    assert moved == ["bench-a1", "bench-b1"]
    rec = json.loads(
        next((session / "raw/contended").glob("bench-a1.*.json")).read_text()
    )
    assert rec["loadavg"]["contended"] is True


def test_resume_reruns_a_stored_contended_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, init, _ = _lab(tmp_path, monkeypatch)
    assert (
        speedrun.main(init + ["--a", "m:d", "--b", "m:d", "--port", str(_free_port())])
        == 0
    )
    assert speedrun.main(["bench-pair", "--session", str(session), "--index", "0"]) == 0
    stale = session / "raw/bench-a0.json"
    rec = json.loads(stale.read_text())
    rec["loadavg"]["contended"] = True
    stale.write_text(json.dumps(rec))
    assert band.load_records(session)[1][0]["tag"] == "b0"
    assert speedrun.main(["bench-pair", "--session", str(session), "--index", "0"]) == 0
    assert json.loads(stale.read_text())["loadavg"]["contended"] is False
    assert len(list((session / "raw/contended").glob("bench-*.json"))) == 2


def test_init_refuses_reserved_ports_changed_arms_and_bad_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, init, files = _lab(tmp_path, monkeypatch)
    port = ["--port", str(_free_port())]
    for reserved in ("8080", "8084"):
        with pytest.raises(ValueError, match="shared inference"):
            speedrun.main(init + ["--a", "m:d", "--b", "m:d", "--port", reserved])
    assert speedrun.main(init + ["--a", "m:d", "--b", "m:d"] + port) == 0
    assert speedrun.main(init + ["--a", "m:d", "--b", "m:d"] + port) == 0
    with pytest.raises(ValueError, match="different session"):
        speedrun.main(init + ["--a", "m:d", "--b", "m"] + port)
    files["m.gguf"].write_bytes(b"y" * 16)
    with pytest.raises(ValueError, match="sha256-mismatch"):
        speedrun.main(init + ["--a", "m:d", "--b", "m:d"] + port)


def test_server_oom_is_recorded_and_fails_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, init, _ = _lab(tmp_path, monkeypatch, FAKE_OOM_SERVER)
    assert (
        speedrun.main(init + ["--a", "m:d", "--b", "m:d", "--port", str(_free_port())])
        == 0
    )
    with pytest.raises(RuntimeError, match="exited 1"):
        speedrun.main(
            ["pair", "--session", str(session), "--index", "0", "--no-quiesce"]
        )
    failure = json.loads(
        next((session / "raw").glob("failure-server-a0.*.json")).read_text()
    )
    assert failure["oom"] is True
    assert band.main(["build", str(session), "--out", str(session)]) == 0
    fit = json.loads((session / "band.json").read_text())["fit"]
    assert fit["verdict"] == "FAIL" and fit["oom"] == ["a0"]
    assert "Out of memory in a0" in (session / "band.md").read_text()


def test_compare_refuses_another_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, _, _ = _lab(tmp_path, monkeypatch)
    (session / "raw").mkdir(parents=True)
    meta = {
        "profile": {"name": "serve-262k"},
        "pins": [{"m": "1"}, {"m": "1"}],
        "arms": [
            {"label": "a", "model": "m", "drafter": None},
            {"label": "b", "model": "m", "drafter": None},
        ],
    }
    (session / "session.json").write_text(json.dumps(meta))
    other = tmp_path / "band.json"
    row = {
        "source": "server",
        "case": "c",
        "metric": "tg_tps",
        "depth": 0,
        "band_pct": 1.0,
    }
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"rows": [], "baseline": {}}))
    assert band.main(["compare", str(session), "--band", str(empty)]) == 1
    other.write_text(
        json.dumps(
            {
                "rows": [row],
                "baseline": {
                    "profile": "serve-262k",
                    "arm": {"label": "a", "model": "x", "drafter": None},
                    "pins": {"m": "1"},
                },
            }
        )
    )
    assert band.main(["compare", str(session), "--band", str(other)]) == 2
    assert not (session / "compare.json").exists()


def test_pairs_check_identity_pins_and_legacy_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, init, files = _lab(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="out of range"):
        speedrun.main(init + ["--a", "m:d", "--b", "m:d", "--port", "73616"])
    assert (
        speedrun.main(init + ["--a", "m:d", "--b", "m:d", "--port", str(_free_port())])
        == 0
    )
    monkeypatch.setenv("IMPOSTER", "1")
    with pytest.raises(RuntimeError, match="not as wl-a0"):
        speedrun.main(
            ["pair", "--session", str(session), "--index", "0", "--no-quiesce"]
        )
    assert list((session / "raw").glob("failure-server-a0.*.json"))
    monkeypatch.delenv("IMPOSTER")
    for tag in ("a0", "b0"):
        (session / f"raw/bench-{tag}.json").write_text(
            json.dumps({"tag": tag, "results": []})
        )
    assert (
        speedrun.main(
            ["done", "--session", str(session), "--kind", "bench", "--index", "0"]
        )
        == 0
    )
    assert speedrun.main(["bench-pair", "--session", str(session), "--index", "0"]) == 0
    meta = json.loads((session / "session.json").read_text())
    meta["pins"][0][0][1] = "0" * 64
    (session / "session.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="other pins"):
        speedrun.main(["bench-pair", "--session", str(session), "--index", "1"])


def test_band_build_refuses_different_arms(tmp_path: Path) -> None:
    session = tmp_path / "s"
    (session / "raw").mkdir(parents=True)
    (session / "session.json").write_text(
        json.dumps(
            {
                "profile": {"name": "serve-262k"},
                "pins": [[["m", "1"]], [["n", "2"]]],
                "arms": [
                    {"label": "a", "model": "m", "drafter": None},
                    {"label": "b", "model": "n", "drafter": None},
                ],
            }
        )
    )
    assert band.main(["build", str(session), "--out", str(session)]) == 2
    assert not (session / "band.json").exists()


def test_compare_refuses_results_the_band_has_no_row_for() -> None:
    rows = [
        {
            "source": "llama-bench",
            "case": "tg128@d32768",
            "metric": "tg128_tps",
            "depth": 32768,
            "band_pct": 1.0,
        }
    ]
    obs = [
        band.Obs("llama-bench", "tg128@d32768", 32768, "tg128_tps", a, 0, 1.0)
        for a in "ab"
    ]
    obs += [
        band.Obs("llama-bench", "tg128@d65536", 65536, "tg128_tps", a, 1, 1.0)
        for a in "ab"
    ]
    with pytest.raises(ValueError, match="d65536"):
        band.compare(rows, obs)
    b_only = obs[:2] + [band.Obs("server", "c", 0, "acceptance", "b", 0, 0.7)]
    assert [c.case for c in band.compare(rows, b_only)] == ["tg128@d32768"]


def test_oom_needs_the_server_to_have_died(tmp_path: Path) -> None:
    log = tmp_path / "server.log"
    log.write_text("CUDA error: out of memory\n")
    arm = speedrun.Arm("a", "m", None)
    speedrun._write_failure(
        tmp_path, "a0", arm, RuntimeError("client"), log, exited=False
    )
    speedrun._write_failure(
        tmp_path, "a0", arm, RuntimeError("exited 1"), log, exited=True
    )
    log.write_text("cudaMalloc failed: out of memory\nusing host copies\n" + "ok\n" * 5)
    speedrun._write_failure(
        tmp_path, "a0", arm, RuntimeError("exited 1"), log, exited=True
    )
    found = sorted(
        json.loads(f.read_text())["oom"] for f in tmp_path.glob("failure-*.json")
    )
    assert found == [False, False, True]
    assert speedrun.fatal_oom("CUDA error: out of memory\n" + "#1 backtrace\n" * 80)
    assert not speedrun.fatal_oom(
        "cudaMalloc failed: out of memory\nwarn: using host copies\nok\n"
    )


def test_compare_refuses_a_depth_the_band_did_not_run() -> None:
    rows = [
        {
            "source": "server",
            "case": "c",
            "metric": "tg_tps",
            "depth": 261413,
            "band_pct": 1.0,
        }
    ]
    obs = [
        band.Obs("server", "c", 261413, "tg_tps", "a", 0, 100.0),
        band.Obs("server", "c", 40000, "tg_tps", "b", 0, 100.0),
    ]
    with pytest.raises(ValueError, match="40000 tokens"):
        band.compare(rows, obs)


def test_fit_skips_the_reserve_when_embed_is_resident() -> None:
    rec = _server_record("a0", 30000)
    rec["vram"]["embed_resident"] = True
    fit = band.fit_verdict([rec])
    assert fit is not None and fit.embed_reserve_mib == 0 and fit.margin_mib == 2607


def test_measure_fails_fast_on_a_missing_band(tmp_path: Path) -> None:
    import subprocess

    r = subprocess.run(
        [
            "bash",
            str(REPO / "src/model_lab/weights_lab/bench/measure.sh"),
            str(tmp_path / "s"),
            "m",
            "m",
            str(tmp_path / "missing.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 1 and "FAILED no band" in r.stdout
    empty = tmp_path / "empty.json"
    bad_rows: tuple[object, ...] = ([], "typo")
    for rows in bad_rows:
        empty.write_text(json.dumps({"rows": rows}))
        r = subprocess.run(
            [
                "bash",
                str(REPO / "src/model_lab/weights_lab/bench/measure.sh"),
                str(tmp_path / "s"),
                "m",
                "m",
                str(empty),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert r.returncode == 1 and "has no rows" in r.stdout
        assert band.main(["compare", str(tmp_path / "s"), "--band", str(empty)]) == 1
    assert not (tmp_path / "s").exists()


def test_summary_markdown_lines_up_bench_depths() -> None:
    rows = [
        {
            "source": "server",
            "case": "depth_32k_g",
            "metric": "tg_tps",
            "depth": 32317,
            "median": 968.8,
            "band_pct": 1.2,
        },
        {
            "source": "llama-bench",
            "case": "tg128@d32768",
            "metric": "tg128_tps",
            "depth": 32768,
            "median": 328.7,
            "band_pct": 1.0,
        },
    ]
    fit = {
        "verdict": "PASS",
        "margin_mib": 5095,
        "depth": 261413,
        "peak_total_mib": 26488,
        "desktop_mib": 3001,
        "embed_reserve_mib": 1024,
        "required_mib": 1024,
    }
    md = band.summary_markdown([("hcq8", {"rows": rows, "fit": fit})])
    line = next(ln for ln in md.splitlines() if ln.startswith("| depth_32k_g"))
    assert "| 32,317 |" in line and "328.70 ±1.0%" in line and "968.80 ±1.2%" in line
    assert "Fit: **PASS**, 5095 MiB left" in md


def _fake_proc(root: Path, tasks: dict[int, tuple[int, list[str]]]) -> Path:
    for pid, (ppid, states) in tasks.items():
        d = root / str(pid)
        (d / "task").mkdir(parents=True)
        (d / "stat").write_text(f"{pid} (x y) S {ppid} 1 1\n")
        for i, st in enumerate(states):
            t = d / "task" / str(pid * 10 + i)
            t.mkdir()
            t.joinpath("stat").write_text(f"{pid} (name) with) {st} {ppid} 1\n")
    (root / "self").mkdir()
    return root


def test_parse_stat_handles_parens_in_comm() -> None:
    assert speedrun.parse_stat("12 (a) b) R 7 1 2") == ("R", 7)


def test_foreign_runnable_excludes_own_tree(tmp_path: Path) -> None:
    proc = _fake_proc(
        tmp_path,
        {
            100: (1, ["S"]),
            101: (100, ["R", "R"]),
            102: (101, ["R"]),
            200: (1, ["R", "S", "R"]),
        },
    )
    assert speedrun.foreign_runnable(100, proc) == 2
    assert speedrun.foreign_runnable(200, proc) == 3
