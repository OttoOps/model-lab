#!/usr/bin/env python3
"""
Full eval: run all 90 eval_tasks with logit_bias on token 48 (<|tool_call>).

Patches the RLM constructor to inject logit_bias via default_extra_body, then
delegates to benchmark.run_benchmark with the real model name. Supports resume:
benchmark.py skips task IDs already in the results JSON.

Usage:
    PYTHONPATH=. .venv/bin/python -m model_lab.eval.eval_full_logit_bias \\
        [--bias -10] [--concurrency 2]

Resume after interruption:
    Same command - it reads the saved results and picks up where it left off.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import patch

from model_lab.rlm.benchmark import run_benchmark

EVAL_DIR = Path("eval_tasks")
RESULTS_DIR = Path("benchmarks")
MODEL = "gemma-4-19b-reap-dpo-kb-v3"
BASE_URL = "http://localhost:8080/v1"
TOOL_CALL_TOKEN_ID = 48


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bias", type=int, default=-10)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    slug = f"{MODEL}-logit-bias-full"
    slug_results = RESULTS_DIR / f"{slug}.json"
    slug_dir = RESULTS_DIR / slug
    # benchmark.py uses model_name as both the server model AND the results slug.
    # We need the server to see the real model name, so we symlink the bias-slug
    # paths to the model-name paths before running, then consolidate after.
    model_results = RESULTS_DIR / f"{MODEL.replace('/', '_')}.json"
    model_dir = RESULTS_DIR / MODEL.replace("/", "_")

    print(
        f"Full eval: all eval_tasks/ with logit_bias {args.bias} "
        f"on token {TOOL_CALL_TOKEN_ID}"
    )
    print(f"model: {MODEL}, concurrency: {args.concurrency}")
    print(
        f"max_depth: {args.max_depth}, max_iterations: {args.max_iterations}, "
        f"timeout: {args.timeout}s"
    )
    print(f"results -> {slug_results}\n")

    # --- Resume support: copy bias-slug results to the model-name path so
    # benchmark.py's done_ids logic finds them. ---
    if slug_results.exists() and not model_results.exists():
        shutil.copy2(str(slug_results), str(model_results))
        n = len(json.load(open(slug_results)))  # noqa: SIM115  # close errors stay non-fatal until #10
        print(f"Resuming: {n} prior results loaded from {slug_results}")
    if slug_dir.exists() and not model_dir.exists():
        model_dir.mkdir(parents=True, exist_ok=True)
        raw_src = slug_dir / "raw"
        raw_dst = model_dir / "raw"
        if raw_src.exists():
            shutil.copytree(str(raw_src), str(raw_dst), dirs_exist_ok=True)

    from prehend import RLM  # type: ignore[import-untyped]  # prehend ships no py.typed; the model_lab.rlm PR settles it for every import

    _orig_init = RLM.__init__

    def _patched_init(self: Any, *a: Any, **kw: Any) -> Any:
        bkw = kw.get("backend_kwargs", {})
        eb = bkw.get("default_extra_body", {})
        eb["logit_bias"] = {str(TOOL_CALL_TOKEN_ID): args.bias}
        bkw["default_extra_body"] = eb
        kw["backend_kwargs"] = bkw
        return _orig_init(self, *a, **kw)

    with patch.object(RLM, "__init__", _patched_init):
        run_benchmark(
            model_name=MODEL,
            base_url=BASE_URL,
            tasks_dir=EVAL_DIR,
            max_depth=args.max_depth,
            max_iterations=args.max_iterations,
            timeout=args.timeout,
            concurrency=args.concurrency,
        )

    # --- Consolidate: move model-name results to bias-slug ---
    if model_results.exists():
        shutil.move(str(model_results), str(slug_results))
    if model_dir.exists():
        slug_dir.mkdir(parents=True, exist_ok=True)
        raw_src = model_dir / "raw"
        raw_dst = slug_dir / "raw"
        if raw_src.exists():
            raw_dst.mkdir(parents=True, exist_ok=True)
            for f in raw_src.iterdir():
                shutil.move(str(f), str(raw_dst / f.name))
        shutil.rmtree(model_dir, ignore_errors=True)
    print(f"\nResults at {slug_results}")

    # --- Report tool_call occurrences ---
    raw_dir = slug_dir / "raw"
    tool_call_tasks = []
    if raw_dir.exists():
        for logf in raw_dir.glob("*.jsonl"):
            for line in open(logf):  # noqa: SIM115  # close errors stay non-fatal until #10
                rec = json.loads(line)
                if rec.get("type") == "iteration" and "<|tool_call>" in (
                    rec.get("response") or ""
                ):
                    tool_call_tasks.append(logf.stem)
                    break
    if tool_call_tasks:
        print(f"\nWARN: {len(tool_call_tasks)} tasks produced <|tool_call>:")
        for t in tool_call_tasks:
            print(f"  - {t}")
    else:
        print("\nZero <|tool_call> occurrences across all tasks.")


if __name__ == "__main__":
    main()
