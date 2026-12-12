"""Paired McNemar on grounded_correct between TWO MODELS' result files (same task set +
arm). corpus_niah_ab pairs arms within one model; promotion gates pair models (v0.5
gate: candidate vs the v0.4 reference on icd10xl_niah, spec 2026-07-01 §8).

    PYTHONPATH=. .venv/bin/python -m model_lab.eval.mcnemar_models \
        benchmarks/v04-late__icd10xl_niah__baseline.json \
        benchmarks/v05-<tag>__icd10xl_niah__baseline.json
"""

import argparse
import json
from math import comb
from os import PathLike
from typing import Any, TypedDict


def _infra(r: dict[str, Any]) -> bool:
    """Genuine capacity/transport failure -> excluded. A model-code failure ('Error
    threshold exceeded') stays scored as not-grounded, same rule as corpus_niah_ab."""
    e = str(r.get("error") or "")
    if not e and r.get("mode") != "error":
        return False
    return "Error threshold exceeded" not in e


class McNemarResult(TypedDict):
    a_only: int
    b_only: int
    n_discordant: int
    n_paired: int
    p_two_sided: float


def gc_map(
    path: int | str | bytes | PathLike[str] | PathLike[bytes],
) -> dict[str, bool]:
    with open(path) as f:
        rows = json.load(f)
    return {
        r["task_id"]: (r.get("outcome") == "grounded_correct")
        for r in rows
        if not _infra(r)
    }


def mcnemar(
    a_path: int | str | bytes | PathLike[str] | PathLike[bytes],
    b_path: int | str | bytes | PathLike[str] | PathLike[bytes],
) -> McNemarResult:
    ga, gb = gc_map(a_path), gc_map(b_path)
    shared = ga.keys() & gb.keys()
    a_only = sum(1 for k in shared if ga[k] and not gb[k])
    b_only = sum(1 for k in shared if gb[k] and not ga[k])
    n = a_only + b_only
    # exact two-sided binomial(n, 0.5) tail on the discordant pairs
    p = (
        min(1.0, 2 * sum(comb(n, k) for k in range(0, min(a_only, b_only) + 1)) / 2**n)
        if n
        else 1.0
    )
    return {
        "a_only": a_only,
        "b_only": b_only,
        "n_discordant": n,
        "n_paired": len(shared),
        "p_two_sided": round(p, 5),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="reference results json (v0.4)")
    ap.add_argument("b", help="candidate results json (v0.5)")
    args = ap.parse_args()
    print(json.dumps(mcnemar(args.a, args.b), indent=2))
