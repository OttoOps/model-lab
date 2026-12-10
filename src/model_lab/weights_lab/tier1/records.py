from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from model_lab.weights_lab.tier1.stats import Generation, Observation, summarize

K_VALUES = (1, 2, 4, 8, 16)
CLUSTER_BY_SUBSET = frozenset({"mmlu-pro", "bfcl", "ruler"})


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def observations(suite: str, rows: Iterable[Mapping[str, Any]]) -> list[Observation]:
    out = []
    for r in rows:
        item = (
            f"{r['subset']}/{r['item']}"
            if suite in ("bfcl", "ruler")
            else str(r["item"])
        )
        cluster = str(r["subset"]) if suite in CLUSTER_BY_SUBSET else None
        out.append(Observation(item=item, score=float(r["score"]), cluster=cluster))
    return out


def generations(calls: Iterable[Mapping[str, Any]]) -> list[Generation]:
    out = []
    for c in calls:
        if c.get("kind") != "call" or c.get("status") != 200:
            continue
        usage = c.get("usage") or {}
        out.append(
            Generation(
                reasoning_chars=int(c.get("reasoning_chars") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                wall_s=float(c.get("wall_s") or 0.0),
                finish_reason=c.get("finish_reason"),
                max_tokens=(c.get("sent") or {}).get("max_tokens"),
            )
        )
    return out


def verification(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    checked = failed = rejected = errors = 0
    fields: Counter[str] = Counter()
    sent: dict[str, set[str]] = {}
    for c in calls:
        if c.get("kind") == "rejected":
            rejected += 1
            continue
        if c.get("status") != 200:
            errors += 1
            continue
        checks = c.get("server_checks") or []
        checked += 1
        bad = [x for x in checks if not x["ok"]]
        failed += bool(bad)
        for x in checks:
            if x["ok"]:
                fields[x["field"]] += 1
        for k, v in (c.get("sent") or {}).items():
            if k != "seed":
                sent.setdefault(k, set()).add(json.dumps(v))
    return {
        "calls": len(calls),
        "verified": checked - failed,
        "failed": failed,
        "rejected": rejected,
        "errors": errors,
        "fields_verified": dict(sorted(fields.items())),
        "sent_values": {k: sorted(v) for k, v in sorted(sent.items())},
    }


def finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, list):
        return [finite(v) for v in value]
    return value


def suite_summary(
    suite: str, scores: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    obs = observations(suite, scores)
    out: dict[str, Any] = {"suite": suite}
    if obs:
        out.update(summarize(obs, generations(calls), K_VALUES))
    out["metric"] = sorted({str(r["metric"]) for r in scores})
    out["subsets"] = {
        s: summarize(
            observations(suite, [r for r in scores if r["subset"] == s]), [], ()
        )["mean"]
        for s in sorted({str(r["subset"]) for r in scores})
    }
    out["sampler"] = verification(calls)
    finish = Counter(
        str(c.get("finish_reason")) for c in calls if c.get("kind") == "call"
    )
    out["finish_reasons"] = dict(sorted(finish.items()))
    clean: dict[str, Any] = finite(out)
    return clean
