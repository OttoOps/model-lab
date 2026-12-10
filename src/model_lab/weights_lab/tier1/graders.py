from __future__ import annotations

import ast
import json
import shutil
import socket
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from model_lab.weights_lab.hashing import DEFAULT_CACHE, HashCache
from model_lab.weights_lab.manifest import Manifest
from model_lab.weights_lab.tier0.sources import dataset, verify_file
from model_lab.weights_lab.tier1.pins import sha256_file
from model_lab.weights_lab.tier1.records import read_jsonl
from model_lab.weights_lab.tier1.runner import (
    DATA_SEED,
    Job,
    Plan,
    generate,
    grade,
    jobs,
    prepare,
    run_driver,
)
from model_lab.weights_lab.tier1.stub import STUB_MODEL, StubServer
from model_lab.weights_lab.tier1.suites import SUITES

LCB_TRACES = "lcb-hard-traces"
TRACE_MODELS = ("hcq8", "bf16", "udxl")
IFBENCH_GOLD = {
    "1": (
        "The meridian of courtesy is grace. Gossamer manners and gossamer patience "
        "mark it. "
        "An eclipse, an eclipse, an eclipse of pride. Threshold, threshold, "
        "threshold, threshold, "
        "threshold. Cascade, cascade, cascade, cascade, cascade, cascade, cascade."
    ),
    "14": "A vibrant prompt list follows here, each one vibrant again.",
    "17": "Yes. A study of 2 regions across 3 decades points that way.",
}


class GraderCheckError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _target(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return raw
    return raw


def _sample_score(rec: Mapping[str, Any]) -> dict[str, Any]:
    ss = rec["sample_score"]
    parsed = ast.literal_eval(ss) if isinstance(ss, str) else ss
    assert isinstance(parsed, dict)
    return parsed


def lcb_solutions(manifest: Manifest) -> dict[str, str]:
    (traces,) = [
        f for f in dataset(manifest, LCB_TRACES).files if f.path.suffix == ".jsonl"
    ]
    verify_file(traces, HashCache(DEFAULT_CACHE))
    path = traces.path
    best: dict[str, tuple[int, str]] = {}
    for r in read_jsonl(path):
        if not r.get("passed") or not r.get("code"):
            continue
        rank = (
            TRACE_MODELS.index(r["model"])
            if r["model"] in TRACE_MODELS
            else len(TRACE_MODELS)
        )
        if r["question_id"] not in best or rank < best[r["question_id"]][0]:
            best[r["question_id"]] = (rank, r["code"])
    return {q: code for q, (_, code) in best.items()}


def evalscope_gold(job: Job, manifest: Manifest) -> dict[str, str]:
    ids: list[str] = json.loads(job.ids.read_text()) if job.ids.exists() else []
    solutions = lcb_solutions(manifest) if job.suite.id == "lcb" else {}
    out: dict[str, str] = {}
    for path in sorted((job.work / "reviews").glob("*/*.jsonl")):
        for rec in read_jsonl(path):
            ss = _sample_score(rec)
            group = int(ss.get("group_id", ss.get("sample_id", 0)))
            target = _target(rec.get("target"))
            sid = job.suite.id
            if sid in ("gpqa", "mmlu-pro"):
                letter = target[0] if isinstance(target, list) else str(target)
                answer = f"ANSWER: {letter}"
            elif sid == "mrcr":
                answer = target[0] if isinstance(target, list) else str(target)
            elif sid == "lcb":
                answer = f"```python\n{solutions[ids[group]]}\n```"
            elif sid == "ifbench":
                answer = IFBENCH_GOLD[ids[group]]
            else:
                raise GraderCheckError(f"no gold answers for {sid}")
            out[f"{path.stem}/{rec['index']}"] = answer
    return out


def _metadata(rec: Mapping[str, Any]) -> dict[str, Any]:
    md = rec["metadata"]
    parsed = ast.literal_eval(md) if isinstance(md, str) else md
    assert isinstance(parsed, dict)
    return parsed


def _fc(name: str, args: Mapping[str, Any]) -> dict[str, str]:
    return {name.replace(".", "_"): json.dumps(dict(args))}


def bfcl_ast_gold(
    ground_truth: list[dict[str, dict[str, list[Any]]]],
) -> list[dict[str, str]]:
    calls = []
    for entry in ground_truth:
        ((name, params),) = entry.items()
        calls.append(
            _fc(
                name,
                {p: vals[0] for p, vals in params.items() if vals and vals[0] != ""},
            )
        )
    return calls


def _call_args(
    call: str, functions: list[dict[str, Any]]
) -> tuple[str, dict[str, Any]]:
    node = ast.parse(call, mode="eval").body
    assert isinstance(node, ast.Call)
    name = ast.unparse(node.func)
    args: dict[str, Any] = {
        kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg
    }
    if node.args:
        schema = next(
            f for f in functions if f["name"] == name or f["name"].endswith("." + name)
        )
        order = list(schema["parameters"].get("required", [])) + [
            p
            for p in schema["parameters"]["properties"]
            if p not in schema["parameters"].get("required", [])
        ]
        for i, a in enumerate(node.args):
            args[order[i]] = ast.literal_eval(a)
    return name, args


def bfcl_answers(md: Mapping[str, Any]) -> tuple[str, str]:
    category = str(md["category"])
    gt = md.get("ground_truth")
    functions = list(md.get("function") or [])
    if "irrelevance" in category:
        first = functions[0]["name"]
        return json.dumps("No function fits this request."), json.dumps(
            [_fc(first, {})]
        )
    if category.startswith("multi_turn"):
        assert isinstance(gt, list)
        turns = [[[_fc(*_call_args(c, functions)) for c in turn]] for turn in gt]
        return json.dumps(turns), json.dumps([[""] for _ in gt])
    assert isinstance(gt, list)
    return json.dumps(bfcl_ast_gold(gt)), json.dumps("")


def bfcl_gold(job: Job) -> tuple[dict[str, str], dict[str, str]]:
    gold: dict[str, str] = {}
    empty: dict[str, str] = {}
    for path in sorted((job.work / "predictions").glob("*/*.jsonl")):
        for rec in read_jsonl(path):
            key = f"{path.stem}/{rec['index']}"
            gold[key], empty[key] = bfcl_answers(_metadata(rec))
    return gold, empty


def lmeval_gold(job: Job) -> dict[str, str]:
    return {
        f"{s['task']}/{s['doc_id']}": " ".join(s["doc"]["outputs"])
        for s in read_jsonl(job.work / "samples.jsonl")
    }


def answer_sets(job: Job, manifest: Manifest) -> tuple[dict[str, str], dict[str, str]]:
    if job.suite.id == "bfcl":
        return bfcl_gold(job)
    gold = (
        lmeval_gold(job)
        if job.suite.harness == "lm-eval"
        else evalscope_gold(job, manifest)
    )
    return gold, {k: "" for k in gold}


def check_mode(job: Job, mode: str, answers: Mapping[str, str]) -> dict[str, Any]:
    base = job.dir / f"check-{mode}"
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True)
    work = base / "work"
    shutil.copytree(job.work, work)
    spec = json.loads((job.dir / "spec.json").read_text())
    spec["work_dir"] = str(work)
    (base / "answers.json").write_text(json.dumps(answers, indent=2) + "\n")
    spec["answers"] = str(base / "answers.json")
    spec_path = base / "spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    run_driver(job, "inject", spec_path)
    run_driver(job, "grade", spec_path)
    rows = read_jsonl(work / "scores.jsonl")
    scores = [float(r["score"]) for r in rows]
    want = 1.0 if mode == "gold" else 0.0
    return {
        "items": len(rows),
        "mean": sum(scores) / len(scores) if scores else None,
        "pass": bool(rows)
        and len(rows) == len(answers)
        and all(s == want for s in scores),
        "scores": {str(r["item"]): float(r["score"]) for r in rows},
    }


def check_suite(
    suite_id: str, manifest: Manifest, manifest_path: Path, root: Path
) -> dict[str, Any]:
    stub = StubServer()
    port = stub.start()
    try:
        plan = Plan(
            run_dir=str(root / suite_id),
            model=STUB_MODEL,
            drafter=None,
            suites=(suite_id,),
            tier="smoke",
            run_seed=1,
            data_seed=DATA_SEED,
            repeats=1,
            port=port,
            proxy_port=free_port(),
            upstream=f"127.0.0.1:{port}",
            alias=stub.alias,
            manifest=str(manifest_path),
            manifest_sha256=sha256_file(manifest_path),
        )
        plan.save()
        prepare(plan, manifest)
        generate(plan, manifest, probe=False)
        grade(plan)
    finally:
        stub.stop()
    out: dict[str, Any] = {}
    for job in jobs(plan):
        gold, empty = answer_sets(job, manifest)
        out[job.selection.name] = {
            "gold": check_mode(job, "gold", gold),
            "empty": check_mode(job, "empty", empty),
        }
    return out


def check_graders(
    suite_ids: list[str], manifest: Manifest, manifest_path: Path, root: Path
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="check-", dir=root))
    results = {sid: check_suite(sid, manifest, manifest_path, run) for sid in suite_ids}
    ok = all(
        m["pass"]
        for sel in results.values()
        for modes in sel.values()
        for m in modes.values()
    )
    return {
        "pass": ok,
        "suites": results,
        "harness": {s: SUITES[s].harness for s in suite_ids},
    }
