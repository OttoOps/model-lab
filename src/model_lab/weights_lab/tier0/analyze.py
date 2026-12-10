from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from model_lab.weights_lab.tier0.metrics import (
    clustered_mean,
    contrast,
    greedy_agreement,
    log_survival,
    percentiles,
    token_margin,
    watch_margin,
)
from model_lab.weights_lab.tier0.tapio import Records

Json = dict[str, Any]


@dataclass(frozen=True)
class SeqInfo:
    index: int
    n_tokens: int
    ranges: tuple[tuple[int, int], ...]
    trace: Mapping[str, Any] | None
    slice: Mapping[str, Any] | None


def seq_infos(spec_json: Mapping[str, Any]) -> list[SeqInfo]:
    return [
        SeqInfo(
            i,
            s["n_tokens"],
            tuple((b, e) for b, e in s["score"]),
            s["trace"],
            s["slice"],
        )
        for i, s in enumerate(spec_json["seqs"])
    ]


def by_seq(recs: Records, n_seq: int) -> list[Records]:
    seq = recs["seq"]
    if np.any(np.diff(seq.astype(np.int64)) < 0):
        raise ValueError("records are not in sequence order")
    bounds = np.searchsorted(seq, np.arange(n_seq + 1))
    return [recs[bounds[i] : bounds[i + 1]] for i in range(n_seq)]


def _margins(r: Records) -> npt.NDArray[np.float64]:
    return token_margin(
        r["target"], r["logp"], r["top1"], r["logp_top1"], r["logp_top2"]
    )


def _stop_at(r: Records, stop_pos: int, stop_id: int) -> tuple[float, float]:
    hit = np.nonzero(r["pos"] == stop_pos)[0]
    if hit.size != 1:
        return math.nan, math.nan
    row = r[hit[0] : hit[0] + 1]
    lp = float(row["watch"][0, 0])
    m = float(
        watch_margin(
            row["watch"][:, 0], stop_id, row["top1"], row["logp_top1"], row["logp_top2"]
        )[0]
    )
    return lp, m


def _key(t: Mapping[str, Any]) -> str:
    return f"{t['item']}/s{t['sample']}"


def _pass_windows(
    t: Mapping[str, Any], r: Records
) -> list[tuple[str, npt.NDArray[np.bool_]]]:
    """Per rushing-FAIL depth, the PASS positions in that depth's window."""
    if t["role"] != "pass" or t["window"] != "hotspot":
        return []
    k = r["pos"].astype(np.int64) - (t["prompt_tokens"] - 1)
    return [(str(d), (k >= b) & (k < e)) for d, b, e in t.get("matched", [])]


def _matched_contrast(
    passes: Sequence[Mapping[str, Any]],
    fails: Sequence[Mapping[str, Any]],
    key: str,
) -> float:
    """Mean over rushing FAILs of (PASS mean at that FAIL's depth minus the
    FAIL's own value), counting only PASS traces that reason past that depth;
    NaN when no FAIL has one."""
    gaps = []
    for f in fails:
        depth = str(f["reasoning_tokens"])
        at = [p["at"][depth][key] for p in passes if depth in p.get("at", {})]
        if at:
            gaps.append(float(np.mean(at)) - f[key])
    return float(np.mean(gaps)) if gaps else math.nan


def trace_stats(
    infos: Sequence[SeqInfo], stock: Sequence[Records], watch: Sequence[int], tau: float
) -> Json:
    stop_id = watch[0]
    traces: Json = {}
    for info in infos:
        t = info.trace
        if t is None:
            continue
        r = stock[info.index]
        m = _margins(r)
        entry: Json = {
            "item": t["item"],
            "sample": t["sample"],
            "passed": t["passed"],
            "role": t["role"],
            "window": t["window"],
            "reasoning_tokens": t["reasoning_tokens"],
            "scored": int(r.size),
            "depth": [
                info.ranges[0][0] - t["prompt_tokens"] + 1,
                info.ranges[-1][1] - t["prompt_tokens"] + 1,
            ],
            "mean_logp": float(np.mean(r["logp"])),
            "mean_entropy": float(np.mean(r["entropy"])),
            "decision_tokens": int(np.sum(np.abs(m) < tau)),
        }
        if t["stop_pos"] is not None:
            lp, margin = _stop_at(r, t["stop_pos"], stop_id)
            entry["stop_logp"] = lp
            entry["stop_margin"] = margin
        wins = _pass_windows(t, r)
        if wins:
            entry["at"] = {
                d: {
                    "mean_logp": float(np.mean(r["logp"][m])),
                    "log_survival": log_survival(r["watch"][m, 0]),
                }
                for d, m in wins
            }
            entry["log_survival"] = float(
                np.mean([a["log_survival"] for a in entry["at"].values()])
            )
            entry["max_stop_p"] = float(np.exp(np.max(r["watch"][:, 0])))
        traces[_key(t)] = entry
    return traces


def item_summary(traces: Mapping[str, Json]) -> Json:
    items: Json = {}
    for e in traces.values():
        items.setdefault(e["item"], []).append(e)
    out: Json = {}
    for item, es in items.items():
        rushing = [e for e in es if e["role"] == "rushing-fail"]
        passes = [e for e in es if e["passed"]]
        surv = [e["log_survival"] for e in es if "log_survival" in e]
        out[item] = {
            "pass": sum(e["passed"] for e in es),
            "fail": sum(not e["passed"] for e in es),
            "rushing_fails": [e["sample"] for e in rushing],
            "window": "hotspot"
            if any(e["window"] == "hotspot" for e in es)
            else "head",
            "contrast_logp": _matched_contrast(passes, rushing, "mean_logp")
            if rushing
            else contrast(
                [e["mean_logp"] for e in passes],
                [e["mean_logp"] for e in es if not e["passed"]],
            ),
            "stop_logp": float(np.mean([e["stop_logp"] for e in rushing]))
            if rushing
            else None,
            "stop_margin": float(np.mean([e["stop_margin"] for e in rushing]))
            if rushing
            else None,
            "pass_log_survival": float(np.mean(surv)) if surv else None,
        }
    return out


def trace_deltas(
    infos: Sequence[SeqInfo],
    stock: Sequence[Records],
    cand: Sequence[Records],
    watch: Sequence[int],
    tau: float,
) -> Json:
    stop_id = watch[0]
    per: Json = {}
    for info in infos:
        t = info.trace
        if t is None:
            continue
        s, c = stock[info.index], cand[info.index]
        if (
            s.size != c.size
            or np.any(s["pos"] != c["pos"])
            or np.any(s["target"] != c["target"])
        ):
            raise ValueError(f"trace {_key(t)}: stock and candidate positions differ")
        ms, mc = _margins(s), _margins(c)
        dec = np.abs(ms) < tau
        d: Json = {
            "item": t["item"],
            "passed": t["passed"],
            "role": t["role"],
            "delta_logp": float(np.mean(c["logp"].astype(np.float64) - s["logp"])),
            "max_abs_token_delta_logp": float(
                np.max(np.abs(c["logp"].astype(np.float64) - s["logp"]), initial=0.0)
            ),
            "decision_tokens": int(dec.sum()),
            "decision_delta_margin": float(np.mean(mc[dec] - ms[dec]))
            if dec.any()
            else math.nan,
            "top1_changed": float(np.mean(c["top1"] != s["top1"])),
            "reasoning_tokens": t["reasoning_tokens"],
        }
        if t["stop_pos"] is not None:
            lps, mgs = _stop_at(s, t["stop_pos"], stop_id)
            lpc, mgc = _stop_at(c, t["stop_pos"], stop_id)
            d["delta_stop_logp"] = lpc - lps
            d["delta_stop_margin"] = mgc - mgs
        wins = _pass_windows(t, s)
        if wins:
            dl = c["logp"].astype(np.float64) - s["logp"]
            d["at"] = {
                k: {
                    "delta_logp": float(np.mean(dl[m])),
                    "delta_log_survival": log_survival(c["watch"][m, 0])
                    - log_survival(s["watch"][m, 0]),
                }
                for k, m in wins
            }
            d["delta_log_survival"] = float(
                np.mean([a["delta_log_survival"] for a in d["at"].values()])
            )
        per[_key(t)] = d
    return per


def _finite(xs: Sequence[float]) -> list[float]:
    return [x for x in xs if math.isfinite(x)]


def delta_summary(per: Mapping[str, Json]) -> Json:
    items: dict[str, list[Json]] = {}
    for d in per.values():
        items.setdefault(d["item"], []).append(d)
    by_item: Json = {}
    for item, ds in items.items():
        p = [d for d in ds if d["passed"]]
        rushing = [d for d in ds if d["role"] == "rushing-fail"]
        f = rushing or [d for d in ds if not d["passed"]]
        by_item[item] = {
            "reward_margin": _matched_contrast(p, rushing, "delta_logp")
            if rushing
            else contrast([d["delta_logp"] for d in p], [d["delta_logp"] for d in f]),
            "decision_shift": contrast(
                _finite([d["decision_delta_margin"] for d in p]),
                _finite([d["decision_delta_margin"] for d in f]),
            ),
            "delta_stop_logp": _mean_or_none(
                [d["delta_stop_logp"] for d in ds if "delta_stop_logp" in d]
            ),
            "delta_log_survival": _mean_or_none(
                [d["delta_log_survival"] for d in ds if "delta_log_survival" in d]
            ),
        }
    rm = _finite([v["reward_margin"] for v in by_item.values()])
    ds_ = _finite([v["decision_shift"] for v in by_item.values()])
    stops = [d["delta_stop_logp"] for d in per.values() if "delta_stop_logp" in d]
    survs = [d["delta_log_survival"] for d in per.values() if "delta_log_survival" in d]
    return {
        "items": by_item,
        "reward_margin": clustered_mean(np.array(rm), np.arange(len(rm))).as_dict(),
        "decision_shift": clustered_mean(np.array(ds_), np.arange(len(ds_))).as_dict(),
        "delta_stop_logp": _mean_or_none(stops),
        "delta_log_survival": _mean_or_none(survs),
        "max_abs_delta_logp": max(abs(d["delta_logp"]) for d in per.values()),
        "top1_changed": float(np.mean([d["top1_changed"] for d in per.values()])),
    }


def _mean_or_none(xs: Sequence[float]) -> float | None:
    xs = _finite(xs)
    return float(np.mean(xs)) if xs else None


def slice_stock(infos: Sequence[SeqInfo], stock: Sequence[Records]) -> Json:
    out: Json = {}
    for info in infos:
        if info.slice is None:
            continue
        e = out.setdefault(
            info.slice["slice"],
            {"sequences": 0, "tokens": 0, "scored": 0, "greedy": 0, "nll": []},
        )
        r = stock[info.index]
        e["sequences"] += 1
        e["tokens"] += info.n_tokens
        e["scored"] += int(r.size)
        e["greedy"] += int(bool(info.slice["greedy"]))
        e["nll"].append(-r["logp"].astype(np.float64))
    for e in out.values():
        nll = np.concatenate(e.pop("nll"))
        e["ppl"] = float(np.exp(nll.mean()))
    return out


def slice_drift(
    infos: Sequence[SeqInfo],
    stock: Sequence[Records],
    cand: Sequence[Records],
    stock_greedy: Mapping[int, list[int]],
    cand_greedy: Mapping[int, list[int]],
) -> Json:
    groups: dict[str, list[SeqInfo]] = {}
    for info in infos:
        if info.slice is not None:
            groups.setdefault(info.slice["slice"], []).append(info)
    out: Json = {}
    for name, members in [
        *groups.items(),
        ("all", [i for g in groups.values() for i in g]),
    ]:
        for i in members:
            if not np.array_equal(stock[i.index]["pos"], cand[i.index]["pos"]):
                raise ValueError(
                    f"sequence {i.index}: stock and candidate positions differ"
                )
        recs = np.concatenate([cand[i.index] for i in members])
        base = np.concatenate([stock[i.index] for i in members])
        cl = recs["seq"]
        greedy_ids = [
            i.index for i in members if i.slice is not None and i.slice["greedy"]
        ]
        out[name] = {
            "positions": int(recs.size),
            "sequences": len(members),
            "kl_stock_cand": clustered_mean(recs["kl_ref_new"], cl).as_dict(),
            "kl_cand_stock": clustered_mean(recs["kl_new_ref"], cl).as_dict(),
            "kl_stock_cand_pct": percentiles(recs["kl_ref_new"], [50, 99, 99.9, 100]),
            "same_top1": clustered_mean(
                (recs["top1"] == base["top1"]).astype(np.float64), cl
            ).as_dict(),
            "delta_nll": clustered_mean(
                base["logp"].astype(np.float64) - recs["logp"], cl
            ).as_dict(),
            "greedy": greedy_agreement(
                [stock_greedy[i] for i in greedy_ids],
                [cand_greedy[i] for i in greedy_ids],
            ).as_dict(),
        }
    return out


def bf16_drift(recs: Records) -> Json:
    cl = recs["seq"]
    nll = -recs["logp"].astype(np.float64)
    nll_ref = -recs["logp_ref_target"].astype(np.float64)
    return {
        "positions": int(recs.size),
        "kl_bf16_model": clustered_mean(recs["kl_ref_new"], cl).as_dict(),
        "kl_model_bf16": clustered_mean(recs["kl_new_ref"], cl).as_dict(),
        "same_top1": clustered_mean(
            (recs["top1"] == recs["ref_top1"]).astype(np.float64), cl
        ).as_dict(),
        "ppl": float(np.exp(nll.mean())),
        "ppl_bf16": float(np.exp(nll_ref.mean())),
        "ppl_ratio": float(np.exp(nll.mean() - nll_ref.mean())),
    }
