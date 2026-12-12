"""Paired per-ask bootstrap CI for the difference between two kb_ask_eval artifacts.

The 50-ask gate stores 120 covered ROWS but only 40 independent ASKS (3 reps each).
Rates computed per row treat reps as independent samples and overstate confidence. This
resamples ASKS with replacement, averaging reps within an ask first, which is the
clustering the gate actually has.

Metrics: gold_recall, gold_exact, answer_match (all covered-asks-only). An ask whose
expected answer has no salient token is dropped from answer_match rather than scored
False, matching score_gold_accuracy's `answer_match_unscorable` accounting.

Usage:
    python -m model_lab.eval.paired_bootstrap --asks logs/eval_asks_v1.json \
        --a runs/new/eval.json --b logs/.../lightrag-sonnet-full.json \
        [--label-a qwen] [--label-b lightrag] [--resamples 10000] [--seed 0]

Prints, per metric: mean(A), mean(B), A-B, and the 95% percentile CI of A-B. A CI that
straddles 0 means the set cannot distinguish the arms - say so, do not round toward a
story.
"""

import argparse
import json
import random
import statistics as st
from collections.abc import Mapping
from typing import Any

from model_lab.eval.score_gold_accuracy import answer_matches, base_doc


def cluster_key(ask: dict[str, Any], index: int) -> str | int:
    """The independent unit to resample.

    v2 asks the SAME fact twice - once in the document's terminology, once paraphrased -
    so the two share a `fact_id`. Treating them as two independent observations would
    inflate n and narrow every CI, which is the exact error (reps counted as
    independent) that this bootstrap was written to fix. Resample facts. v1 asks carry
    no fact_id and fall back to the ask index, so v1 results are unchanged.
    """
    return ask.get("fact_id") or index


def per_ask_rates(
    artifact: dict[str, Any], asks: list[dict[str, Any]]
) -> dict[str, dict[int, float]]:
    """{metric: {ask_index: rate}}.

    Reps averaged within an ask; uncovered asks excluded.
    """
    rows = artifact["rows"]
    reps = len(rows) // len(asks)
    assert reps * len(asks) == len(rows), (
        f"{len(rows)} rows not divisible by {len(asks)} asks"
    )

    out: dict[str, dict[int, float]] = {
        "gold_recall": {},
        "gold_exact": {},
        "answer_match": {},
    }
    for ai, ask in enumerate(asks):
        if not ask["covered"]:
            continue
        gold = set(ask["gold_ids"])
        recall, exact, matches = [], [], []
        for rep in range(reps):
            raw = rows[ai * reps + rep].get("raw") or {}
            cited = {base_doc(c) for c in (raw.get("citations") or [])}
            recall.append(float(bool(cited) and gold <= cited))
            exact.append(float(bool(cited) and cited == gold))
            m = answer_matches(raw.get("answer") or "", ask["expected_answer"])
            if m is not None:
                matches.append(float(m))
        out["gold_recall"][ai] = st.mean(recall)
        out["gold_exact"][ai] = st.mean(exact)
        # No scorable rep => the heuristic declines to judge this ask at all. Dropping
        # it keeps the pairing honest; scoring it 0 would penalize both arms for the
        # scorer.
        if matches:
            out["answer_match"][ai] = st.mean(matches)
    return out


def bootstrap_diff(
    a: Mapping[int, float],
    b: Mapping[int, float],
    resamples: int,
    seed: int,
    clusters: Mapping[int, str | int] | None = None,
) -> dict[str, Any]:
    """95% percentile CI of mean(A) - mean(B), resampling CLUSTERS with replacement.

    A cluster is the independent unit: one fact in v2 (its verbatim and paraphrase asks
    move together), one ask in v1. Resampling asks inside a cluster as if they were
    independent would narrow the CI on correlated observations - the same mistake as
    counting reps.
    """
    shared = sorted(set(a) & set(b))
    if not shared:
        return {}
    groups: dict[str | int, list[float]] = {}
    for i in shared:
        groups.setdefault((clusters or {}).get(i, i), []).append(a[i] - b[i])
    keys = sorted(groups, key=str)

    rng = random.Random(seed)
    point = st.mean([d for i in shared for d in [a[i] - b[i]]])
    n = len(keys)
    boots = []
    for _ in range(resamples):
        pick = [d for _ in range(n) for d in groups[keys[rng.randrange(n)]]]
        boots.append(st.mean(pick))
    boots.sort()
    lo = boots[int(0.025 * resamples)]
    hi = boots[int(0.975 * resamples)]
    return {
        "n_asks": len(shared),
        "n_clusters": n,
        "mean_a": round(100 * st.mean([a[i] for i in shared]), 1),
        "mean_b": round(100 * st.mean([b[i] for i in shared]), 1),
        "diff": round(100 * point, 1),
        "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
        "significant": lo > 0 or hi < 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asks", required=True)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--label-a", default="A")
    ap.add_argument("--label-b", default="B")
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--style",
        choices=("verbatim", "paraphrase"),
        help="score only asks phrased this way. v2 asks each fact BOTH ways; running "
        "the two subsets separately is what tests whether a retriever is winning "
        "on genuine relevance or on vocabulary overlap with the source doc.",
    )
    args = ap.parse_args()

    asks = json.loads(open(args.asks).read())  # noqa: SIM115  # close errors stay non-fatal until #10
    ra = per_ask_rates(json.loads(open(args.a).read()), asks)  # noqa: SIM115  # close errors stay non-fatal until #10
    rb = per_ask_rates(json.loads(open(args.b).read()), asks)  # noqa: SIM115  # close errors stay non-fatal until #10

    keep = {
        i
        for i, a in enumerate(asks)
        if not args.style or a.get("style", "verbatim") == args.style
    }
    clusters = {i: cluster_key(a, i) for i, a in enumerate(asks)}

    out = {
        "a": args.label_a,
        "b": args.label_b,
        "style": args.style or "all",
        "metrics": {},
    }
    for metric in ("gold_recall", "gold_exact", "answer_match"):
        fa = {i: v for i, v in ra[metric].items() if i in keep}
        fb = {i: v for i, v in rb[metric].items() if i in keep}
        out["metrics"][metric] = bootstrap_diff(
            fa, fb, args.resamples, args.seed, clusters
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
