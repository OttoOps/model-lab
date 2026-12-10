from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from model_lab.weights_lab.manifest import ManifestError
from model_lab.weights_lab.tier1 import pins, records, report
from model_lab.weights_lab.tier1.graders import _call_args, bfcl_answers, bfcl_ast_gold
from model_lab.weights_lab.tier1.proxy import Policy, Proxy, Recorder, Upstream, serve
from model_lab.weights_lab.tier1.runner import (
    DATA_SEED,
    Plan,
    RunError,
    evalscope_spec,
    generation_config,
    jobs,
    lmeval_spec,
    sampling_for,
    upstream_for,
)
from model_lab.weights_lab.tier1.sampling import Sampling
from model_lab.weights_lab.tier1.stub import STUB_MODEL, StubServer
from model_lab.weights_lab.tier1.suites import RULER_LENGTHS, SUITES

SHA = "a" * 64
REV = "0" * 40


def plan(tmp_path: Path, suites: tuple[str, ...], tier: str = "smoke") -> Plan:
    return Plan(
        run_dir=str(tmp_path / "run"),
        model="q4_k_s-hcq8",
        drafter=None,
        suites=suites,
        tier=tier,  # type: ignore[arg-type]
        run_seed=11,
        data_seed=DATA_SEED,
        repeats=2,
        port=8092,
        proxy_port=8093,
        upstream=None,
        alias="wl-test",
        manifest="src/model_lab/weights_lab/manifest.yaml",
        manifest_sha256=pins.sha256_file(
            Path("src/model_lab/weights_lab/manifest.yaml")
        ),
    )


def test_parse_remote_hf_and_url() -> None:
    ds = pins.parse_remote(
        {
            "id": "x",
            "hf": {"repo": "org/x", "revision": REV},
            "remote_files": [
                {"path": "data/a.parquet", "size": 3, "sha256": SHA},
                {"path": "b.json", "size": 4, "sha256": SHA, "url": "https://e/b"},
            ],
        },
        "datasets[0]",
    )
    a, b = ds.files
    assert (
        ds.url_for(a)
        == f"https://huggingface.co/datasets/org/x/resolve/{REV}/data/a.parquet"
    )
    assert ds.url_for(b) == "https://e/b"
    assert ds.root.name == REV[:12]
    assert ds.pins()["hf"] == {"repo": "org/x", "revision": REV}


@pytest.mark.parametrize(
    "raw, message",
    [
        ({"id": "x", "remote_files": []}, "non-empty list"),
        (
            {"id": "x", "remote_files": [{"path": "a", "size": 1, "sha256": SHA}]},
            "needs a url",
        ),
        (
            {
                "id": "x",
                "hf": {"repo": "o/x", "revision": "main"},
                "remote_files": [{}],
            },
            "not a git sha",
        ),
        (
            {
                "id": "x",
                "remote_files": [
                    {"path": "../a", "size": 1, "sha256": SHA, "url": "u"}
                ],
            },
            "stay inside",
        ),
        (
            {
                "id": "x",
                "remote_files": [{"path": "a", "size": 0, "sha256": SHA, "url": "u"}],
            },
            "positive integer",
        ),
    ],
)
def test_parse_remote_rejects(raw: dict[str, Any], message: str) -> None:
    with pytest.raises(ManifestError, match=message):
        pins.parse_remote(raw, "datasets[0]")


def test_fetch_verifies_size_and_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.txt"
    src.write_bytes(b"pinned bytes")
    sha = hashlib.sha256(b"pinned bytes").hexdigest()
    monkeypatch.setattr(pins, "DATA", tmp_path / "data")

    def entry(size: int, digest: str) -> pins.RemoteDataset:
        return pins.parse_remote(
            {
                "id": "local",
                "remote_files": [
                    {
                        "path": "f.txt",
                        "size": size,
                        "sha256": digest,
                        "url": src.as_uri(),
                    }
                ],
            },
            "d",
        )

    got = pins.fetch(entry(12, sha))
    assert got["f.txt"].read_bytes() == b"pinned bytes"
    with pytest.raises(pins.PinError, match="bytes"):
        pins.fetch(entry(13, sha))
    with pytest.raises(pins.PinError, match="sha256"):
        pins.fetch(entry(12, SHA))


def test_rejected_download_leaves_no_cache_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src.txt"
    src.write_bytes(b"pinned bytes")
    monkeypatch.setattr(pins, "DATA", tmp_path / "data")

    def entry(digest: str) -> pins.RemoteDataset:
        return pins.parse_remote(
            {
                "id": "local",
                "remote_files": [
                    {"path": "f.txt", "size": 12, "sha256": digest, "url": src.as_uri()}
                ],
            },
            "d",
        )

    with pytest.raises(pins.PinError, match="sha256"):
        pins.fetch(entry(SHA))
    assert list((tmp_path / "data").rglob("f.txt*")) == []
    good = hashlib.sha256(b"pinned bytes").hexdigest()
    assert pins.fetch(entry(good))["f.txt"].read_bytes() == b"pinned bytes"


@pytest.mark.parametrize(
    ("target", "kept"),
    [
        ("https://huggingface.co/b", True),
        ("https://cdn.example/b", False),
        ("http://huggingface.co/b", False),
    ],
)
def test_redirect_keeps_auth_only_on_the_same_host(target: str, kept: bool) -> None:
    req = urllib.request.Request(
        "https://huggingface.co/a", headers={"Authorization": "Bearer t"}
    )
    new = pins.SameHostAuth().redirect_request(req, None, 302, "Found", {}, target)
    assert new is not None
    assert new.has_header("Authorization") is kept


def test_every_tier1_dataset_is_pinned_in_the_manifest() -> None:
    from model_lab.weights_lab.manifest import load_manifest

    manifest = load_manifest()
    for suite in SUITES.values():
        for d in suite.datasets:
            ds = pins.remote_dataset(manifest, d)
            assert ds.files, d


def test_suites_have_both_tiers_and_ruler_lengths() -> None:
    assert set(SUITES) == {
        "lcb",
        "gpqa",
        "mmlu-pro",
        "ifbench",
        "bfcl",
        "mrcr",
        "ruler",
    }
    for suite in SUITES.values():
        assert suite.selections("smoke") and suite.selections("full")
    lengths = [s.params["length"] for s in SUITES["ruler"].selections("full")]
    assert tuple(lengths) == RULER_LENGTHS
    assert SUITES["lcb"].effort == "xhigh"
    assert {s.effort for k, s in SUITES.items() if k != "lcb"} == {"high"}


def test_evalscope_spec_forwards_every_sampler_field(tmp_path: Path) -> None:
    p = plan(tmp_path, ("mmlu-pro", "bfcl"))
    by_suite = {j.suite.id: j for j in jobs(p)}
    spec = evalscope_spec(
        p, by_suite["mmlu-pro"], {"mmlu-pro": ["x.parquet"]}, "http://h/v1"
    )
    gc = spec["generation_config"]
    body = sampling_for(SUITES["mmlu-pro"]).body()
    assert gc["temperature"] == body["temperature"]
    assert {k: gc["extra_body"][k] for k in body if k != "temperature"} == {
        k: v for k, v in body.items() if k != "temperature"
    }
    assert spec["dataset_args"]["subset_list"] == ["math", "law", "history"]
    assert spec["dataset_args"]["few_shot_num"] == 0
    assert spec["repeats"] == 2 and spec["seed"] == DATA_SEED
    bfcl = evalscope_spec(p, by_suite["bfcl"], {}, "http://h/v1")
    assert "dataset_id" not in bfcl["dataset_args"]
    assert bfcl["dataset_args"]["extra_params"]["is_fc_model"] is True


def test_lcb_runs_at_xhigh() -> None:
    gc = generation_config(sampling_for(SUITES["lcb"]))
    assert gc["extra_body"]["reasoning_effort"] == "xhigh"
    assert gc["extra_body"]["reasoning_budget_tokens"] == 262_144
    assert gc["max_tokens"] == 262_144 + 131_072


def test_lmeval_spec_per_length(tmp_path: Path) -> None:
    p = plan(tmp_path, ("ruler",))
    srcs = {
        "ruler-sources": [
            "/d/essays/essays.parquet",
            "/d/squad/dev-v2.0.json",
            "/d/hotpotqa/hotpot_dev_distractor_v1.json",
        ],
        "qwen4-tokenizer": [
            "/t/tokenizer-compat/tokenizer.json",
            "/t/tokenizer-compat/vocab.json",
        ],
    }
    specs = [lmeval_spec(p, j, srcs, "http://h/v1") for j in jobs(p)]
    assert [s["length"] for s in specs] == list(RULER_LENGTHS)
    assert all(s["api_url"] == "http://h/v1/chat/completions" for s in specs)
    assert specs[0]["tokenizer"] == "/t/tokenizer-compat"
    assert specs[0]["seed"] == DATA_SEED


def test_plan_round_trips(tmp_path: Path) -> None:
    p = plan(tmp_path, ("gpqa", "ruler"))
    assert Plan.load(p.save()) == p


def test_observations_cluster_by_subset_where_items_nest() -> None:
    rows = [
        {"subset": "math", "item": "1", "score": 1.0, "metric": "acc"},
        {"subset": "law", "item": "2", "score": 0.0, "metric": "acc"},
    ]
    mm = records.observations("mmlu-pro", rows)
    assert [o.cluster for o in mm] == ["math", "law"]
    gp = records.observations("gpqa", rows)
    assert [o.cluster for o in gp] == [None, None]
    rl = records.observations("ruler", rows)
    assert rl[0].item == "math/1"


def call(ok: bool = True, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "call",
        "status": 200,
        "wall_s": 2.0,
        "reasoning_chars": 5000,
        "usage": {"completion_tokens": 1000},
        "finish_reason": "stop",
        "server_checks": [
            {"field": "top_k", "expected": 20, "actual": 20 if ok else 40, "ok": ok}
        ],
        "sent": {"top_k": 20, "seed": 3},
        **extra,
    }


def test_verification_counts_failures_and_rejections() -> None:
    v = records.verification(
        [call(), call(ok=False), {"kind": "rejected"}, call(status=500)]
    )
    assert (v["calls"], v["verified"], v["failed"], v["rejected"], v["errors"]) == (
        4,
        1,
        1,
        1,
        1,
    )
    assert v["fields_verified"] == {"top_k": 1}
    assert v["sent_values"] == {"top_k": ["20"]}


def test_suite_summary_handles_zero_solves() -> None:
    scores = [{"subset": "default", "item": "a", "score": 0.0, "metric": "acc"}] * 2
    out = records.suite_summary("gpqa", scores, [call(), call()])
    assert out["mean"] == 0.0
    assert out["efficiency"]["tokens_per_solve"] is None
    json.dumps(out, allow_nan=False)


def test_bfcl_ast_gold_takes_first_value_and_drops_optional() -> None:
    gt: list[dict[str, dict[str, list[Any]]]] = [
        {
            "triangle_properties.get": {
                "side1": [5],
                "get_area": ["", True],
                "unit": ["cm", ""],
            }
        }
    ]
    ((name, args),) = bfcl_ast_gold(gt)[0].items()
    assert name == "triangle_properties_get"
    assert json.loads(args) == {"side1": 5, "unit": "cm"}


def test_bfcl_call_args_maps_positional_arguments() -> None:
    functions = [
        {
            "name": "sort",
            "parameters": {
                "required": ["file_name"],
                "properties": {"file_name": {}, "order": {}},
            },
        }
    ]
    assert _call_args("sort('a.pdf')", functions) == ("sort", {"file_name": "a.pdf"})
    assert _call_args("cd(folder='x')", functions) == ("cd", {"folder": "x"})


def test_bfcl_answers_by_category() -> None:
    fn = [{"name": "f", "parameters": {"properties": {}}}]
    gold, empty = bfcl_answers(
        {"category": "irrelevance", "function": fn, "ground_truth": {}}
    )
    assert isinstance(json.loads(gold), str) and json.loads(empty) == [{"f": "{}"}]
    gold, empty = bfcl_answers(
        {
            "category": "multi_turn_base",
            "function": fn,
            "ground_truth": [["f(a=1)"], []],
        }
    )
    assert json.loads(gold) == [[[{"f": '{"a": 1}'}]], [[]]]
    assert json.loads(empty) == [[""], [""]]


def test_stub_through_proxy_is_verified(tmp_path: Path) -> None:
    stub = StubServer()
    port = stub.start()
    recorder = Recorder(tmp_path / "calls.jsonl")
    sampling = Sampling(reasoning_effort="xhigh")
    proxy = Proxy(
        Upstream("127.0.0.1", port), Policy(sampling, 282_624, 16_384, 5), recorder, "t"
    )
    httpd = serve(proxy, 0)
    try:
        body = {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            **sampling.body(),
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert (
                json.loads(resp.read())["choices"][0]["message"]["content"]
                == "stub answer"
            )
    finally:
        httpd.shutdown()
        httpd.server_close()
        stub.stop()
    calls = records.read_jsonl(tmp_path / "calls.jsonl")
    assert recorder.mismatches == 0
    assert records.verification(calls)["verified"] == 1
    assert calls[0]["prompt_effort"] == "xhigh"


def test_report_markdown_lists_each_suite(tmp_path: Path) -> None:
    data = {
        "plan": {
            "tier": "smoke",
            "model": "m",
            "run_seed": 1,
            "data_seed": 2,
            "repeats": 1,
            "drafter": None,
        },
        "profile": "serve-262k",
        "probe": {"budget": 64, "reasoning_tokens": 64, "verdict": "enforced"},
        "suites": {
            "gpqa": {
                "items": 3,
                "observations": 3,
                "mean": 0.5,
                "se": 0.1,
                "sampler": {"verified": 3, "calls": 3},
                "efficiency": {},
            },
        },
    }
    md = report.markdown(data)
    assert "| gpqa | 3 | 3 | 0.500 | 0.100 | 3/3 |" in md
    assert "enforced" in md


def test_publish_replaces_home_with_tilde(tmp_path: Path) -> None:
    p = plan(tmp_path, ())
    p.save()
    server = {"command": [str(Path.home() / "bin" / "llama-server")]}
    (p.path / "server.json").write_text(json.dumps(server))
    report.publish(p, tmp_path / "out")
    published = json.loads((tmp_path / "out" / "server.json").read_text())
    assert published["command"] == ["~/bin/llama-server"]
    assert str(Path.home()) not in (tmp_path / "out" / "plan.json").read_text()


def test_publish_never_writes_through_a_symlink(tmp_path: Path) -> None:
    p = plan(tmp_path, ("gpqa",))
    p.save()
    (job,) = jobs(p)
    job.dir.mkdir(parents=True)
    job.scores.write_text('{"score": 1.0}\n')
    job.calls.write_text('{"kind": "call", "status": 200}\n')
    out = tmp_path / "out" / "gpqa" / job.selection.name
    out.mkdir(parents=True)
    (out / "calls.jsonl").symlink_to(job.calls)
    report.publish(p, tmp_path / "out")
    assert job.calls.read_text() == '{"kind": "call", "status": 200}\n'
    assert not (out / "calls.jsonl").is_symlink()


class NoPromptStub(StubServer):
    def reply(self, body: dict[str, Any]) -> dict[str, Any]:
        out = super().reply(body)
        self.slot.pop("prompt")
        return out


def test_slots_without_prompt_fail_verification(tmp_path: Path) -> None:
    stub = NoPromptStub()
    port = stub.start()
    recorder = Recorder(tmp_path / "calls.jsonl")
    sampling = Sampling()
    policy = Policy(sampling, 282_624, 16_384, 5)
    proxy = Proxy(Upstream("127.0.0.1", port), policy, recorder, "t")
    try:
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        status, _ = proxy.complete({**body, **sampling.body()})
    finally:
        stub.stop()
    assert status == 200 and recorder.mismatches == 1
    (rec,) = records.read_jsonl(tmp_path / "calls.jsonl")
    bad = {c["field"] for c in rec["server_checks"] if not c["ok"]}
    assert bad == {"slots.prompt", "reasoning_effort"}


def test_harness_pins_are_checked_against_the_files() -> None:
    from model_lab.weights_lab.manifest import load_manifest

    manifest = load_manifest(Path("src/model_lab/weights_lab/manifest.yaml"))
    pins.verify_harnesses(manifest)
    entries = cast(list[dict[str, Any]], manifest.reserved["harnesses"])
    harness = next(h for h in entries if h["id"] == "tier1-evalscope")
    harness["files"] = [
        {**harness["files"][0], "sha256": "0" * 64},
        *harness["files"][1:],
    ]
    with pytest.raises(pins.PinError, match="es_driver.py"):
        pins.verify_harnesses(manifest)


def test_run_refuses_an_out_dir_holding_another_plan(tmp_path: Path) -> None:
    from model_lab.weights_lab.tier1.__main__ import _main

    other = plan(tmp_path, ("gpqa",))
    other.save()
    with pytest.raises(RunError, match="different plan"):
        _main(["run", "--suites", "gpqa", "--seed", "5", "--out", other.run_dir])


def test_run_refuses_ruler_repeats() -> None:
    from model_lab.weights_lab.tier1.__main__ import _main

    with pytest.raises(SystemExit):
        _main(["run", "--suites", "ruler", "--repeats", "2"])


def test_upstream_must_serve_the_planned_model(tmp_path: Path) -> None:
    from model_lab.weights_lab.manifest import load_manifest

    stub = StubServer()
    port = stub.start()
    try:
        p = replace(plan(tmp_path, ("gpqa",)), upstream=f"127.0.0.1:{port}")
        manifest = load_manifest(Path(p.manifest))
        with (
            pytest.raises(RunError, match="serves /stub/wl-stub.gguf"),
            upstream_for(p, manifest),
        ):
            pass
        with upstream_for(replace(p, model=STUB_MODEL), manifest) as up:
            assert up.port == port
    finally:
        stub.stop()


def test_missing_harness_pins_are_refused() -> None:
    from model_lab.weights_lab.manifest import load_manifest

    manifest = load_manifest(Path("src/model_lab/weights_lab/manifest.yaml"))
    reserved = cast(dict[str, Any], manifest.reserved)
    entries = cast(list[dict[str, Any]], reserved["harnesses"])
    reserved["harnesses"] = [h for h in entries if h["id"] != "tier1-lm-eval"]
    with pytest.raises(pins.PinError, match="tier1-lm-eval"):
        pins.verify_harnesses(manifest)


@pytest.mark.parametrize(
    ("meta", "failed"),
    [
        ({"final_metadata": [['{"execution time": 0.2}']]}, False),
        ({"final_metadata": [['{"error_code": -4, "error_message": "x"}']]}, False),
        ({"final_metadata": [["{}"]]}, True),
        ({"error": "boom"}, True),
    ],
)
def test_lcb_infrastructure_errors_are_caught(
    meta: dict[str, Any], failed: bool
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "es_driver", "src/model_lab/weights_lab/tier1/drivers/es_driver.py"
    )
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    assert (driver.lcb_error(meta) is not None) is failed


def test_publish_refuses_overlap_and_symlinked_dirs(tmp_path: Path) -> None:
    p = plan(tmp_path, ("gpqa",))
    p.save()
    (job,) = jobs(p)
    job.dir.mkdir(parents=True)
    job.scores.write_text("{}\n")
    job.calls.write_text("{}\n")
    with pytest.raises(RunError, match="overlaps"):
        report.publish(p, p.path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "gpqa").symlink_to(elsewhere)
    with pytest.raises(RunError, match="symlink"):
        report.publish(p, tmp_path / "out")
    assert list(elsewhere.iterdir()) == [elsewhere / job.selection.name]


def test_grade_output_is_read_without_following_links(tmp_path: Path) -> None:
    from model_lab.weights_lab.tier1.runner import read_untrusted

    secret = tmp_path / "secret"
    secret.write_text("key")
    work = tmp_path / "work"
    work.mkdir()
    (work / "scores.jsonl").symlink_to(secret)
    with pytest.raises(OSError):
        read_untrusted(work / "scores.jsonl")


def test_plan_without_manifest_digest_is_refused(tmp_path: Path) -> None:
    from model_lab.weights_lab.tier1.runner import plan_manifest

    with pytest.raises(RunError, match="no manifest sha256"):
        plan_manifest(replace(plan(tmp_path, ("gpqa",)), manifest_sha256=""))
    with pytest.raises(RunError, match="changed"):
        plan_manifest(replace(plan(tmp_path, ("gpqa",)), manifest_sha256="0" * 64))
