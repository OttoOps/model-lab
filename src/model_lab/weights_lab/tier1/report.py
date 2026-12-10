from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from model_lab.weights_lab.manifest import Manifest
from model_lab.weights_lab.tier1.env import ENVS
from model_lab.weights_lab.tier1.pins import remote_dataset, verify_harnesses
from model_lab.weights_lab.tier1.records import read_jsonl, suite_summary
from model_lab.weights_lab.tier1.runner import (
    PROFILE,
    Plan,
    RunError,
    jobs,
    sampling_for,
)
from model_lab.weights_lab.tier1.suites import SUITES

HARNESS_PREFIX = "tier1-"
CALL_KEYS = (
    "tag",
    "kind",
    "status",
    "t_start",
    "wall_s",
    "seed",
    "occurrence",
    "prompt_sha256",
    "prompt_tokens_template",
    "prompt_effort",
    "client",
    "sent",
    "request_checks",
    "server_checks",
    "slot",
    "finish_reason",
    "usage",
    "timings",
    "reasoning_chars",
    "content_chars",
    "tool_calls",
    "error",
)


def _json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def harness_pins(manifest: Manifest) -> list[Mapping[str, Any]]:
    entries = manifest.reserved["harnesses"]
    assert isinstance(entries, list)
    return [h for h in entries if str(h.get("id", "")).startswith(HARNESS_PREFIX)]


def summary(plan: Plan, manifest: Manifest) -> dict[str, Any]:
    suites: dict[str, Any] = {}
    for sid in plan.suites:
        scores: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        for job in jobs(plan):
            if job.suite.id == sid:
                scores += read_jsonl(job.scores)
                calls += read_jsonl(job.calls)
        suite = SUITES[sid]
        suites[sid] = {
            **suite_summary(sid, scores, calls),
            "harness": suite.harness,
            "grader": suite.grader,
            "benchmark": suite.benchmark,
            "sampling": sampling_for(suite).as_dict(),
            "answer_reserve": suite.answer_reserve,
            "selections": [j.selection.name for j in jobs(plan) if j.suite.id == sid],
        }
    datasets = sorted({d for s in plan.suites for d in SUITES[s].datasets})
    return {
        "written": datetime.now(UTC).isoformat(timespec="seconds"),
        "plan": {k: v for k, v in plan.__dict__.items()},
        "profile": PROFILE,
        "envs": {
            e.name: {
                "venv": e.venv.name,
                "lock_sha256": e.lock_sha256(),
                "pinned": dict(e.packages),
            }
            for e in ENVS.values()
        },
        "datasets": [remote_dataset(manifest, d).pins() for d in datasets],
        "harnesses": harness_pins(manifest),
        "server": _json(plan.path / "server.json"),
        "probe": _json(plan.path / "probe.json"),
        "suites": suites,
    }


def _fmt(value: Any, spec: str = ".3f") -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return format(value, spec)
    return str(value)


def markdown(data: Mapping[str, Any]) -> str:
    plan = data["plan"]
    lines = [
        f"# Tier 1 {plan['tier']}: {plan['model']}",
        "",
        f"Run seed {plan['run_seed']}, data seed {plan['data_seed']}, "
        f"{plan['repeats']} sample(s) per item, "
        f"profile {data['profile']}, drafter {plan['drafter'] or 'none'}.",
        "",
        "| Suite | Items | Samples | Mean | SE | Sampler checks | Rushing | "
        "Exhaustion | Tokens/solve | Wall s/solve |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for sid, s in data["suites"].items():
        eff = s.get("efficiency") or {}
        v = s["sampler"]
        lines.append(
            f"| {sid} | {s.get('items', 0)} | {s.get('observations', 0)} | "
            f"{_fmt(s.get('mean'))} | "
            f"{_fmt(s.get('se'))} | {v['verified']}/{v['calls']} | "
            f"{_fmt(eff.get('rushing_rate'), '.2f')} | "
            f"{_fmt(eff.get('exhaustion_rate'), '.2f')} | "
            f"{_fmt(eff.get('tokens_per_solve'), '.0f')} | "
            f"{_fmt(eff.get('wall_s_per_solve'), '.0f')} |"
        )
    probe = data.get("probe")
    if probe:
        lines += [
            "",
            f"Reasoning-budget probe: budget {probe['budget']}, "
            f"{probe['reasoning_tokens']} reasoning "
            f"tokens, {probe['verdict']}.",
        ]
    return "\n".join(lines) + "\n"


def _replace(dest: Path, text: str) -> None:
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)


def _publish_dir(root: Path, *parts: str) -> Path:
    out = root.joinpath(*parts)
    out.mkdir(parents=True, exist_ok=True)
    for p in (root.joinpath(*parts[: i + 1]) for i in range(len(parts))):
        if p.is_symlink():
            raise RunError(f"{p} is a symlink; publish writes only real directories")
    return out


def slim_calls(src: Path) -> str:
    rows = []
    for c in read_jsonl(src):
        row = {k: c[k] for k in CALL_KEYS if k in c}
        message = ((c.get("response") or {}).get("choices") or [{}])[0].get(
            "message"
        ) or {}
        row["content"] = message.get("content")
        row["tool_calls_body"] = message.get("tool_calls")
        rows.append(json.dumps(row, sort_keys=True) + "\n")
    return "".join(rows)


def publish(plan: Plan, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root, run = dest.resolve(), plan.path.resolve()
    if root.is_relative_to(run) or run.is_relative_to(root):
        raise RunError(f"publish destination {dest} overlaps the run {plan.path}")
    for name in ("plan.json", "summary.json", "report.md", "probe.json", "server.json"):
        if (plan.path / name).exists():
            text = (plan.path / name).read_text()
            _replace(root / name, text.replace(str(Path.home()), "~"))
    for job in jobs(plan):
        out = _publish_dir(root, job.suite.id, job.selection.name)
        _replace(out / "scores.jsonl", job.scores.read_text())
        _replace(out / "calls.jsonl", slim_calls(job.calls))


def write(plan: Plan, manifest: Manifest, dest: Path | None) -> dict[str, Any]:
    verify_harnesses(manifest)
    data = summary(plan, manifest)
    (plan.path / "summary.json").write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n"
    )
    (plan.path / "report.md").write_text(markdown(data))
    if dest is not None:
        publish(plan, dest)
    return data
