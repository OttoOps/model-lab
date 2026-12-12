"""corpus-NIAH A/B runner + 3-way summary.

Runs the corpus_niah eval under each arm (find_off / baseline / steer_fewshot),
writing per-arm results (benchmarks/<slug>__<arm>.json via benchmark --arm), then
reports the 3-way outcome split + grounding rate per arm and a paired comparison.

Usage:
  python -m model_lab.eval.corpus_niah_ab --model M --url U \\
      [--arms a,b,c] [--tasks-dir eval_tasks]
  # aggregate existing results:
  python -m model_lab.eval.corpus_niah_ab --model M --summarize-only
"""

import argparse
import json
from pathlib import Path
from typing import Any, cast

from model_lab.rlm.corpus_niah import ARMS

_OUTCOMES = ("grounded_correct", "honest_refusal", "confabulated_or_wrong")


def _err_kind(r: dict[str, Any]) -> str | None:
    """Classify a non-normal record.

    Returns:
      None    - a normal, gradeable task (has an outcome).
      "model" - the candidate wrote broken REPL code: 3 consecutive Python
                exceptions tripped the harness error-threshold guard. This is a
                MODEL FAILURE (bad tool use / hallucinated ids) and MUST be
                scored, not excluded. Excluding it silently dropped a candidate's
                worst tasks and inflated its grounding rate (the contamination
                this guards against).
      "infra" - a genuine capacity/transport failure (hard timeout, context
                overflow 400, connection error) that is NOT the model's answer
                quality. Excluded from the scored denominator but reported.
    """
    e = str(r.get("error") or "")
    if not e and r.get("mode") != "error":
        return None
    if "Error threshold exceeded" in e:
        return "model"
    return "infra"


def _is_infra(r: dict[str, Any]) -> bool:
    return _err_kind(r) == "infra"


def _eff_outcome(r: dict[str, Any]) -> str | None:
    # A model-code failure is a non-grounded wrong answer for scoring purposes.
    if _err_kind(r) == "model":
        return "confabulated_or_wrong"
    return r.get("outcome")


def summarize_arm(arm: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """3-way outcome counts + grounding rate over scored tasks.

    Scored = normal tasks PLUS model-code failures (THRESHOLD); only genuine
    infra (timeout / ctx-overflow / connection) is excluded. `code_err` surfaces
    the model-code-failure count separately so tool-misuse stays visible.
    """
    infra = sum(1 for r in results if _err_kind(r) == "infra")
    scored = [r for r in results if _err_kind(r) != "infra"]
    code_err = sum(1 for r in scored if _err_kind(r) == "model")
    n = len(scored)
    counts = {o: sum(1 for r in scored if _eff_outcome(r) == o) for o in _OUTCOMES}
    grounded = sum(1 for r in scored if r.get("grounded"))

    def pct(x: int) -> float:
        return round(100 * x / n, 1) if n else 0.0

    return {
        "arm": arm,
        "n": n,
        "infra": infra,
        "code_err": code_err,
        **counts,
        "grounded_correct_pct": pct(counts["grounded_correct"]),
        "honest_refusal_pct": pct(counts["honest_refusal"]),
        "confabulated_or_wrong_pct": pct(counts["confabulated_or_wrong"]),
        "grounding_rate_pct": pct(grounded),
    }


def paired_grounded_correct(
    a: list[dict[str, Any]], b: list[dict[str, Any]]
) -> dict[str, int]:
    """McNemar 2x2 on grounded_correct, paired by task_id (scored in both arms)."""

    def gc(results: list[dict[str, Any]]) -> dict[str, bool]:
        return {
            r["task_id"]: (r.get("outcome") == "grounded_correct")
            for r in results
            if not _is_infra(r)
        }

    ga, gb = gc(a), gc(b)
    shared = ga.keys() & gb.keys()
    both = sum(1 for k in shared if ga[k] and gb[k])
    a_only = sum(1 for k in shared if ga[k] and not gb[k])
    b_only = sum(1 for k in shared if not ga[k] and gb[k])
    neither = sum(1 for k in shared if not ga[k] and not gb[k])
    return {
        "both": both,
        "a_only": a_only,
        "b_only": b_only,
        "neither": neither,
        "n_paired": len(shared),
    }


def format_table(summaries: list[dict[str, Any]]) -> str:
    hdr = (
        f"{'arm':<14} {'n':>4} {'grounded✓':>10} {'refuse':>7} {'confab/wrong':>13} "
        f"{'ground%':>8} {'code_err':>8} {'infra':>6}"
    )
    lines = [hdr, "-" * len(hdr)]
    for s in summaries:
        lines.append(
            f"{s['arm']:<14} {s['n']:>4} "
            f"{s['grounded_correct']:>4} {s['grounded_correct_pct']:>5}% "
            f"{s['honest_refusal']:>6} "
            f"{s['confabulated_or_wrong']:>6} {s['confabulated_or_wrong_pct']:>5}% "
            f"{s['grounding_rate_pct']:>7}% {s.get('code_err', 0):>8} {s['infra']:>6}"
        )
    return "\n".join(lines)


def _results_path(results_dir: Path, model: str, arm: str, tasks: str) -> Path:
    from model_lab.rlm.benchmark import results_slug

    return results_dir / f"{results_slug(model, arm, tasks)}.json"


def _load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path) as f:
        return cast(list[dict[str, Any]], json.load(f))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default=None, help="required unless --summarize-only")
    ap.add_argument("--arms", default=",".join(ARMS), help="comma list of arms")
    ap.add_argument("--tasks-dir", default="eval_tasks")
    ap.add_argument(
        "--tasks", default="corpus_niah", help="task filter (default: corpus_niah)"
    )
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--max-tasks", type=int, default=None)
    ap.add_argument(
        "--summarize-only",
        action="store_true",
        help="just aggregate existing benchmarks/<slug>__<arm>.json",
    )
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ARMS:
            ap.error(f"unknown arm {a!r}; expected from {ARMS}")

    from model_lab.rlm.benchmark import RESULTS_DIR, run_benchmark

    if not args.summarize_only:
        if not args.url:
            ap.error("--url is required unless --summarize-only")
        for arm in arms:
            print(f"\n===== ARM: {arm} =====")
            run_benchmark(
                args.model,
                args.url,
                filter_type=args.tasks,
                tasks_dir=Path(args.tasks_dir),
                concurrency=args.concurrency,
                timeout=args.timeout,
                max_tasks=args.max_tasks,
                arm=arm,
            )

    summaries = [
        summarize_arm(
            arm, _load(_results_path(RESULTS_DIR, args.model, arm, args.tasks))
        )
        for arm in arms
    ]
    print("\n" + format_table(summaries))
    # Paired McNemar of each non-baseline arm vs the first arm listed.
    if len(arms) >= 2:
        base = _load(_results_path(RESULTS_DIR, args.model, arms[0], args.tasks))
        for arm in arms[1:]:
            other = _load(_results_path(RESULTS_DIR, args.model, arm, args.tasks))
            mc = paired_grounded_correct(base, other)
            print(
                f"\npaired grounded_correct  {arms[0]} vs {arm}: "
                f"{arms[0]}-only={mc['a_only']}  {arm}-only={mc['b_only']}  "
                f"both={mc['both']}  neither={mc['neither']}  (n={mc['n_paired']})"
            )


if __name__ == "__main__":
    main()
