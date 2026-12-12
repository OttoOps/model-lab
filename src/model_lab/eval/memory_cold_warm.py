"""Cold-vs-warm experience-memory benchmark driver (ADR-0005 validation).

Runs benchmark.py twice over the SAME task set against a PERSISTENT memory bank:
  * cold  - each solve distills an experience into the bank but retrieval is
            FROZEN (inject nothing), so every cold task is a true first-exposure
            baseline. cold appends to whatever the bank already holds (a later
            cold task cannot read earlier cold writes; nor can it read prior
            runs' experiences), so it safely reuses an accumulated bank.
  * warm  - relevant experiences are retrieved and injected, so each solve starts
            from prior strategy -- against the FULL accumulated bank (every prior
            run plus this run's cold writes).

The bank lives at --bank-dir (default runs/banks/default), DECOUPLED from --out,
and is reused across runs so it accumulates instead of rebuilding from scratch.
--out holds only THIS run's cold/warm/compare results (separate dirs, because
benchmark resume skips done task_ids). To A/B a memory-system change, give each
config its OWN --bank-dir ("bank version") so they never cross-contaminate.

--tasks-dir names the task set (benchmark.py task JSON files) for off, cold and
warm. It has no default: pick a set of single-valued queries over distinct
documents, or the comparison measures repeats instead of memory.

Usage:
    python -m model_lab.eval.memory_cold_warm cold --out runs/mem-YYYYMMDD \\
        --tasks-dir <dir> [--bank-dir runs/banks/v1]
    python -m model_lab.eval.memory_cold_warm warm --out runs/mem-YYYYMMDD \\
        --tasks-dir <dir> [--bank-dir runs/banks/v1]
    python -m model_lab.eval.memory_cold_warm compare --out runs/mem-YYYYMMDD

The chat+reflect model is served on --url; the embedding model on --embed-url.
"""

import argparse
import json
import os
import pathlib
import sys
from typing import Any

from model_lab.rlm import benchmark

# isort: split
# benchmark imports prehend.metrics, which registers its collectors before Bank loads.
from prehend.memory.bank import Bank  # type: ignore[import-untyped]  # prehend ships no py.typed; the model_lab.rlm PR settles it for every import

_REPO_ROOT = pathlib.Path.cwd()
# Persistent bank location, reused across runs so the bank accumulates instead of
# being rebuilt from scratch every run. cold appends to it (retrieval frozen, so
# it stays an honest first-exposure baseline) and warm retrieves against the full
# accumulated bank. Use a distinct --bank-dir per memory-system config to keep
# "bank versions" separate for A/B comparison. Lives under runs/ (gitignored).
DEFAULT_BANK_DIR = _REPO_ROOT / "runs" / "banks" / "default"

DEFAULTS = dict(
    model="google/gemma-4-12b-it-qat",
    url="http://localhost:8080/v1",
    embed_url="http://localhost:8081/v1",
    embed_model="bge-m3",
    reflect_url="",  # "" = distill on --url; else a separate distill server
    reflect_model="",  # "" = use --model; else a distinct distill model id
    tasks="",
    timeout=300,
    concurrency=1,
    max_iterations=10,
    max_depth=2,
    max_tasks=0,  # 0 = all matching tasks; >0 caps the count
    k_max=0,  # 0 = use prehend default (3); >0 overrides
    min_cosine=0.0,  # 0 = use prehend default (0.65); >0 overrides
    subcall_context_limit=0,  # ADR-0009: real sub-LLM ctx window for the input-size
    # guard. 0 -> None (Harness falls back to get_context_limit);
    # set to the server ctx (e.g. 98304 for v13) since router
    # /props reports n_ctx=0 so the auto-probe is ambiguous.
)


def _tight(args: argparse.Namespace) -> dict[str, Any]:
    return dict(
        memory_k_max=(args.k_max or None),
        memory_min_cosine=(args.min_cosine or None),
    )


def _resolve_bank_dir(args: argparse.Namespace) -> pathlib.Path:
    """Persistent bank location for this run. ``--bank-dir`` overrides; otherwise
    the stable :data:`DEFAULT_BANK_DIR`, reused across runs. The bank is decoupled
    from ``--out`` (which holds only this run's cold/warm/compare results)."""
    override = getattr(args, "bank_dir", None)
    return pathlib.Path(override) if override else DEFAULT_BANK_DIR


def _run(phase: str, out: pathlib.Path, args: argparse.Namespace) -> None:
    bank_dir = _resolve_bank_dir(args)
    results_dir = out / phase
    results_dir.mkdir(parents=True, exist_ok=True)
    # Default the memory eval to push its metrics to the local Pushgateway so
    # the prehend dashboard populates on ANY invocation (not only via the launch
    # scripts that export it). setdefault means an explicit PREHEND_PUSHGATEWAY
    # still wins, and PREHEND_PUSHGATEWAY="" opts out. benchmark.py stays opt-in
    # for other callers; this driver is the memory eval, so it opts in here.
    os.environ.setdefault("PREHEND_PUSHGATEWAY", "127.0.0.1:9091")
    # Label this phase's pushed memory metrics so cold/warm series separate on
    # the dashboard. Forked benchmark tasks inherit this via the environment;
    # the push is still gated on a memory bank, so the "off" phase emits nothing.
    os.environ["PREHEND_EVAL_PHASE"] = phase
    if phase == "off":
        # True memory-free control: no bank at all -- no distillation, no
        # retrieval. "cold" is NOT this: cold distills+writes experiences (to
        # populate the bank for warm) but freezes retrieval, so it measures the
        # same first-exposure behavior while still building the bank. off omits
        # the distill cost entirely and isolates the model's intrinsic behavior.
        benchmark.RESULTS_DIR = results_dir
        print(f"=== OFF (no memory) === results={results_dir}")
        benchmark.run_benchmark(
            args.model,
            args.url,
            filter_type=args.tasks,
            tasks_dir=pathlib.Path(args.tasks_dir),
            timeout=args.timeout,
            concurrency=args.concurrency,
            max_iterations=args.max_iterations,
            max_depth=args.max_depth,
            max_tasks=(args.max_tasks or None),
            subcall_context_limit=(args.subcall_context_limit or None),
            # Same strict scorer as cold/warm so the off control is apples-to-apples.
            strict_scoring=True,
        )
        return
    if phase == "warm":
        n = len(Bank(bank_dir).load()) if bank_dir.exists() else 0
        if n == 0:
            sys.exit(
                f"warm needs a populated bank; {bank_dir} has {n} entries "
                "(run cold first)"
            )
        print(f"warm: retrieving against bank with {n} experiences")
    else:
        # cold: no empty-start requirement. freeze_retrieval (set below) makes it
        # an honest first-exposure baseline regardless of bank contents, so it
        # safely appends to a reused bank that prior runs populated.
        n = len(Bank(bank_dir).load()) if bank_dir.exists() else 0
        print(
            f"cold: appending to bank with {n} existing experiences (frozen retrieval)"
        )

    benchmark.RESULTS_DIR = results_dir
    print(f"=== {phase.upper()} === bank={bank_dir} results={results_dir}")
    benchmark.run_benchmark(
        args.model,
        args.url,
        filter_type=args.tasks,
        tasks_dir=pathlib.Path(args.tasks_dir),
        timeout=args.timeout,
        concurrency=args.concurrency,
        max_iterations=args.max_iterations,
        max_depth=args.max_depth,
        max_tasks=(args.max_tasks or None),
        subcall_context_limit=(args.subcall_context_limit or None),
        memory_bank=str(bank_dir),
        embed_model=args.embed_model,
        reflect_model=(args.reflect_model or args.model),
        embed_url=args.embed_url,
        reflect_url=(args.reflect_url or None),
        learn_from_failure=args.learn_from_failure,
        # rec #3: gate retrieval on the document signature (so an experience can't
        # self-inject across distinct docs) and score the committed answer strictly.
        context_signature=True,
        strict_scoring=True,
        # Cold is a TRUE first-exposure baseline: distill+write experiences but
        # inject NONE, so a later cold task can't read memories written by earlier
        # cold tasks in the same run (the bank still ends populated for warm).
        # Warm retrieves normally against that bank.
        freeze_retrieval=(phase == "cold"),
        **_tight(args),
    )
    n_after = len(Bank(bank_dir).load())
    print(f"bank now holds {n_after} experiences")


def _load_results(results_dir: pathlib.Path, model: str) -> list[dict[str, Any]]:
    slug = model.replace("/", "_")
    p = results_dir / f"{slug}.json"
    return json.loads(p.read_text()) if p.exists() else []


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    s = benchmark.summarize_accuracy(results)
    s["avg_seconds"] = round(
        sum(r.get("seconds", 0) for r in results) / max(1, len(results)), 1
    )
    s["total_seconds"] = round(sum(r.get("seconds", 0) for r in results), 1)
    return s


def _compare(out: pathlib.Path, args: argparse.Namespace) -> None:
    cold = _load_results(out / "cold", args.model)
    warm = _load_results(out / "warm", args.model)
    cs, ws = _summary(cold), _summary(warm)
    cmap = {r["task_id"]: r for r in cold}
    wmap = {r["task_id"]: r for r in warm}
    shared = sorted(set(cmap) & set(wmap))

    flipped_up = [
        t
        for t in shared
        if cmap[t].get("correct") is False and wmap[t].get("correct") is True
    ]
    flipped_dn = [
        t
        for t in shared
        if cmap[t].get("correct") is True and wmap[t].get("correct") is False
    ]

    report = {
        "model": args.model,
        "n_cold": len(cold),
        "n_warm": len(warm),
        "n_shared": len(shared),
        "cold": cs,
        "warm": ws,
        "accuracy_delta_pct": round(ws["accuracy_pct"] - cs["accuracy_pct"], 1),
        "avg_seconds_delta": round(ws["avg_seconds"] - cs["avg_seconds"], 1),
        "flipped_wrong_to_correct": flipped_up,
        "flipped_correct_to_wrong": flipped_dn,
        "per_task": [
            {
                "task_id": t,
                "cold_correct": cmap[t].get("correct"),
                "warm_correct": wmap[t].get("correct"),
                "cold_s": cmap[t].get("seconds"),
                "warm_s": wmap[t].get("seconds"),
            }
            for t in shared
        ],
    }
    (out / "compare.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_task"}, indent=2))
    print(f"\nwrote {out / 'compare.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["off", "cold", "warm", "compare"])
    ap.add_argument(
        "--out",
        required=True,
        help="run dir (holds cold/, warm/, compare.json for THIS run)",
    )
    ap.add_argument(
        "--bank-dir",
        default=None,
        help="persistent bank location reused across runs (default: "
        "runs/banks/default). Pass a distinct path per memory-system "
        "config to keep 'bank versions' separate for A/B comparison.",
    )
    ap.add_argument(
        "--tasks-dir",
        default=None,
        help="directory of benchmark task JSON files; required for off, cold and warm",
    )
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", default=v, type=type(v))
    # Bool flag kept out of DEFAULTS (argparse type=bool is broken). ADR-0011:
    # also learn negative guard rules from WRONG solves (contrastive channel).
    ap.add_argument("--learn-from-failure", action="store_true")
    args = ap.parse_args()
    if args.phase != "compare" and args.tasks_dir is None:
        ap.error(f"--tasks-dir is required for {args.phase}")
    out = pathlib.Path(args.out)
    if args.phase == "compare":
        _compare(out, args)
    else:
        _run(args.phase, out, args)


if __name__ == "__main__":
    main()
