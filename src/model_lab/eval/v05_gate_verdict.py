"""Strict-superset gate for v0.5 vs the v13-sft A/B baseline (spec 2026-07-06)."""

from __future__ import annotations

import argparse
import json
import re
from typing import Any


def verdict(agg: dict[str, Any]) -> dict[str, Any]:
    """Determine if v0.5 passes the gate based on aggregated metrics."""
    checks = {
        "ground_cite >= 63.3": agg["ground_cite_pct"] >= 63.3,
        "refusal_correct > 60": agg["refusal_correct_pct"] > 60,
        "fab + degen == 0": (agg["fabrication_pct"] + agg["degenerate_pct"]) == 0,
        "covered completion >= 19/20": agg["covered_completed"] >= 19
        and agg["covered_total"] >= 20,
    }
    return {"pass": all(checks.values()), "checks": checks}


def covered_counts(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """Count completed covered rows (those without refusal_correct judgment)."""
    cov = [r for r in rows if r.get("refusal_correct") is None]
    return sum(1 for r in cov if r["completed"]), len(cov)


def strategy_mix(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Count direct_ops vs llm_query_calls in trace files.

    Tolerates missing trace files (OSError) - they may not exist in archives.
    """
    direct, llmq = 0, 0
    for r in rows:
        for tf in [r.get("raw", {}).get("trace_file")]:
            if not tf:
                continue
            try:
                text = open(tf).read()  # noqa: SIM115  # close errors stay non-fatal until #10
            except OSError:
                continue
            llmq += len(re.findall(r"llm_query\(", text))
            direct += len(re.findall(r"context\[|\.find\(|re\.search\(", text))
    return {"direct_ops": direct, "llm_query_calls": llmq}


def main() -> None:
    """Run verdict on eval results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--baseline", required=True)
    args = ap.parse_args()
    ev = json.load(open(args.eval))  # noqa: SIM115  # close errors stay non-fatal until #10
    done, total = covered_counts(ev["rows"])
    agg = {
        k: ev[k]
        for k in (
            "ground_cite_pct",
            "refusal_correct_pct",
            "fabrication_pct",
            "degenerate_pct",
        )
    }
    agg |= {"covered_completed": done, "covered_total": total}
    v = verdict(agg)
    base = json.load(open(args.baseline))  # noqa: SIM115  # close errors stay non-fatal until #10
    print(
        json.dumps(
            {
                "verdict": v,
                "agg": agg,
                "baseline_ground_cite": base["ground_cite_pct"],
                "strategy_mix": strategy_mix(ev["rows"]),
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
