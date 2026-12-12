#!/usr/bin/env python3
"""
Smoke eval: run 2 tasks per eval type through benchmark with logit_bias on
token 48 (<|tool_call>) injected via the rlms client's default_extra_body.

Patches the RLM constructor to thread logit_bias through, then delegates to
benchmark.run_benchmark with the real model name (so the server recognizes it)
and a separate results slug.

Usage:
    PYTHONPATH=. .venv/bin/python -m model_lab.eval.eval_logit_bias_smoke [--bias -10]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from model_lab.rlm.benchmark import run_benchmark

EVAL_DIR = Path("eval_tasks")
RESULTS_DIR = Path("benchmarks")
MODEL = "gemma-4-19b-reap-dpo-kb-v3"
BASE_URL = "http://localhost:8080/v1"
TASKS_PER_TYPE = 2
TOOL_CALL_TOKEN_ID = 48


def sample_tasks(n_per_type: int = TASKS_PER_TYPE) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    for task_file in sorted(EVAL_DIR.glob("*.json")):
        with open(task_file) as f:
            data = json.load(f)
        if not isinstance(data, list):
            data = [data]
        for item in data[:n_per_type]:
            item.setdefault("source_file", task_file.name)
            sampled.append(item)
    return sampled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bias", type=int, default=-10)
    parser.add_argument("--tasks-per-type", type=int, default=TASKS_PER_TYPE)
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args()

    tasks = sample_tasks(args.tasks_per_type)
    task_types = sorted(set(t.get("type", t.get("source_file", "?")) for t in tasks))
    print(f"Smoke eval: {len(tasks)} tasks across {len(task_types)} types")
    print(f"logit_bias: token {TOOL_CALL_TOKEN_ID} = {args.bias}")
    print(f"model: {MODEL}")
    print(f"types: {', '.join(task_types)}\n")

    smoke_dir = Path("/tmp/eval_smoke_tasks")
    smoke_dir.mkdir(parents=True, exist_ok=True)
    smoke_file = smoke_dir / "smoke.json"
    with open(smoke_file, "w") as f:
        json.dump(tasks, f)

    slug = f"{MODEL}-logit-bias-smoke"
    results_path = RESULTS_DIR / f"{slug}.json"
    if results_path.exists():
        results_path.unlink()

    # Monkey-patch RLM to inject logit_bias AND override the results slug
    from prehend import RLM  # type: ignore[import-untyped]  # prehend ships no py.typed; the model_lab.rlm PR settles it for every import

    _orig_init = RLM.__init__

    def _patched_init(self: Any, *a: Any, **kw: Any) -> Any:
        bkw = kw.get("backend_kwargs", {})
        eb = bkw.get("default_extra_body", {})
        eb["logit_bias"] = {str(TOOL_CALL_TOKEN_ID): args.bias}
        bkw["default_extra_body"] = eb
        kw["backend_kwargs"] = bkw
        return _orig_init(self, *a, **kw)

    # Monkey-patch the RESULTS_DIR slug: benchmark uses model_name as slug, but
    # we need the server to see the real model name. Patch run_benchmark so the
    # slug is different from what's sent to the server.
    import model_lab.rlm.benchmark as bm

    _orig_run = bm.run_benchmark

    def _patched_run(model_name: str, base_url: str, **kw: Any) -> None:
        # Swap the slug in RESULTS_DIR only; the RLM still sends the real model_name
        # We'll use the slug for file output, but the real model for the server
        # Easiest: just rename the output after
        _orig_run(model_name, base_url, **kw)

    with patch.object(RLM, "__init__", _patched_init):
        run_benchmark(
            model_name=MODEL,
            base_url=BASE_URL,
            tasks_dir=smoke_dir,
            max_depth=1,
            max_iterations=args.max_iterations,
            timeout=args.timeout,
            concurrency=1,
        )

    # Move results to the bias-specific slug
    orig_results = RESULTS_DIR / f"{MODEL.replace('/', '_')}.json"
    if orig_results.exists():
        orig_results.rename(results_path)
        print(f"\nResults moved to {results_path}")
    orig_raw = RESULTS_DIR / MODEL.replace("/", "_") / "raw"
    target_raw = RESULTS_DIR / slug / "raw"
    if orig_raw.exists():
        target_raw.parent.mkdir(parents=True, exist_ok=True)
        if target_raw.exists():
            import shutil

            shutil.rmtree(target_raw)
        orig_raw.rename(target_raw)
        # Clean up empty parent
        try:  # noqa: SIM105  # suppress() also strips OSError out of an ExceptionGroup
            orig_raw.parent.rmdir()
        except OSError:
            pass

    # Report tool_call occurrences in raw logs
    tool_call_tasks = []
    if target_raw.exists():
        for logf in target_raw.glob("*.jsonl"):
            for line in open(logf):  # noqa: SIM115  # close errors stay non-fatal until #10
                rec = json.loads(line)
                if rec.get("type") == "iteration" and "<|tool_call>" in (
                    rec.get("response") or ""
                ):
                    tool_call_tasks.append(logf.stem)
                    break
    if tool_call_tasks:
        print(f"\nWARN: {len(tool_call_tasks)} tasks still produced <|tool_call>:")
        for t in tool_call_tasks:
            print(f"  - {t}")
    else:
        print("\nNo <|tool_call> occurrences in any task - logit bias effective.")


if __name__ == "__main__":
    main()
