from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

Json = Mapping[str, Any]


def _f(x: object, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float):
        if x != 0 and abs(x) < 10**-digits:
            return f"{x:.2e}"
        return f"{x:.{digits}f}"
    return str(x)


def _est(e: Json, digits: int = 4) -> str:
    return f"{_f(e['mean'], digits)} ± {_f(e['se'], digits)}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def stock_markdown(r: Json) -> str:
    pins, t = r["pins"], r["timing_s"]
    lines = [
        f"# Tier 0 stock baseline: {r['model']}",
        "",
        f"Spec `{pins['spec_sha256'][:16]}`, config `{pins['config_sha256'][:16]}`, "
        f"llama-tap source `{pins['tap_source_sha']}` on serving-fork "
        f"`{pins['serving_fork'][:9]}`. "
        f"Tap run {t['tap']} s, total {t['total']} s.",
        "",
        "## Self-contrast hot spots",
        "",
        "Teacher-forced over hcq8's own traces. `stop logp` is log p(`</think>`) "
        "at the position where a rushing FAIL closed its reasoning, `stop margin` "
        "is that minus the best other token, and `pass log-survival` is "
        "log P(no `</think>`) along the PASS traces over the same depths.",
        "",
    ]
    items = r["hotspots"]["items"]
    lines += _table(
        [
            "item",
            "PASS/FAIL",
            "rushing FAILs",
            "window",
            "contrast logp",
            "stop logp",
            "stop margin",
            "pass log-survival",
        ],
        [
            [
                k,
                f"{v['pass']}/{v['fail']}",
                ",".join(f"s{s}" for s in v["rushing_fails"]) or "-",
                v["window"],
                _f(v["contrast_logp"]),
                _f(v["stop_logp"]),
                _f(v["stop_margin"]),
                _f(v["pass_log_survival"]),
            ]
            for k, v in items.items()
        ],
    )
    lines += ["", "### Traces", ""]
    lines += _table(
        [
            "trace",
            "role",
            "depth",
            "scored",
            "mean logp",
            "entropy",
            "decision tokens",
            "stop logp",
            "stop margin",
            "log-survival",
        ],
        [
            [
                k,
                v["role"],
                f"{v['depth'][0]}-{v['depth'][1]}",
                str(v["scored"]),
                _f(v["mean_logp"]),
                _f(v["mean_entropy"]),
                str(v["decision_tokens"]),
                _f(v.get("stop_logp")),
                _f(v.get("stop_margin")),
                _f(v.get("log_survival")),
            ]
            for k, v in r["hotspots"]["traces"].items()
        ],
    )
    lines += ["", "## Drift slices", ""]
    lines += _table(
        ["slice", "sequences", "tokens", "scored", "greedy prompts", "stock PPL"],
        [
            [
                k,
                str(v["sequences"]),
                str(v["tokens"]),
                str(v["scored"]),
                str(v["greedy"]),
                _f(v["ppl"]),
            ]
            for k, v in r["drift"].items()
        ],
    )
    if "bf16" in r:
        lines += ["", *bf16_lines(r["bf16"])]
    if r.get("skipped"):
        lines += ["", "Skipped: " + "; ".join(r["skipped"])]
    return "\n".join(lines) + "\n"


def bf16_lines(b: Json) -> list[str]:
    return [
        "## Short-window KLD against local BF16",
        "",
        f"wikitext-2, {b['positions']} positions: "
        f"KL(BF16‖model) {_est(b['kl_bf16_model'])}, "
        f"KL(model‖BF16) {_est(b['kl_model_bf16'])}, "
        f"same top token {_est(b['same_top1'])}, PPL {_f(b['ppl'])} "
        f"against BF16 {_f(b['ppl_bf16'])} (ratio {_f(b['ppl_ratio'])}).",
    ]


def screen_markdown(r: Json) -> str:
    s = r["hotspots"]["summary"]
    ch = r["changed"]
    t = r["timing_s"]
    lines = [
        f"# Tier 0 screen: {Path(r['candidate']['files'][0]).name}",
        "",
        f"Candidate sha256 `{r['candidate']['sha256'][:16]}` against stock "
        f"{r['model']}, spec `{r['pins']['spec_sha256'][:16]}`. "
        f"Tap run {t['tap']} s, total {t['total']} s.",
        "",
        f"**Changed: {'yes' if ch['changed'] else 'no'}** ({ch['rule']}). "
        f"Largest trace-token Δlogp {_f(ch['max_abs_token_delta_logp'])}, "
        f"pooled KL(stock‖cand) {_f(ch['pooled_kl_stock_cand'])}, "
        f"pooled KL(cand‖stock) {_f(ch['pooled_kl_cand_stock'])}, "
        f"greedy exact rate {_f(ch['greedy_exact_rate'], 3)}.",
        "",
        "## Self-contrast hot spots (candidate minus stock)",
        "",
        "Reward margin (Δlogp on PASS minus FAIL per item, pooled over the "
        f"{s['reward_margin']['n']} items with a finite margin: rushing FAILs at "
        "matched depths in hot-spot items, all FAILs in head items) "
        f"{_est(s['reward_margin'])}; decision shift {_est(s['decision_shift'])} "
        f"over {s['decision_shift']['n']} items; "
        f"Δ stop logp on rushing FAILs {_f(s['delta_stop_logp'])}; "
        f"Δ PASS log-survival {_f(s['delta_log_survival'])}; top-1 changed on "
        f"{_f(s['top1_changed'] * 100, 2)}% of positions.",
        "",
    ]
    lines += _table(
        ["item", "reward margin", "decision shift", "Δ stop logp", "Δ log-survival"],
        [
            [
                k,
                _f(v["reward_margin"]),
                _f(v["decision_shift"]),
                _f(v["delta_stop_logp"]),
                _f(v["delta_log_survival"]),
            ]
            for k, v in s["items"].items()
        ],
    )
    lines += ["", "## Drift guard", ""]
    lines += _table(
        [
            "slice",
            "positions",
            "KL(stock‖cand)",
            "KL(cand‖stock)",
            "p99 KL",
            "max KL",
            "same top-1",
            "ΔNLL",
            "greedy prefix agreement",
            "greedy exact",
        ],
        [
            [
                k,
                str(v["positions"]),
                _est(v["kl_stock_cand"], 5),
                _est(v["kl_cand_stock"], 5),
                _f(v["kl_stock_cand_pct"]["p99"]),
                _f(v["kl_stock_cand_pct"]["p100"]),
                _est(v["same_top1"]),
                _est(v["delta_nll"], 5),
                _est(v["greedy"]["prefix_agreement"], 3),
                _f(v["greedy"]["exact_rate"], 3),
            ]
            for k, v in r["drift"].items()
        ],
    )
    lines += [
        "",
        "Errors are chunk-clustered: one cluster per sequence, "
        "and one per item for the hot-spot means.",
    ]
    if "bf16" in r:
        lines += ["", *bf16_lines(r["bf16"])]
    return "\n".join(lines) + "\n"


def clean(o: object) -> object:
    if isinstance(o, float):
        return None if math.isnan(o) or math.isinf(o) else o
    if isinstance(o, Mapping):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    return o


def write_report(report: Json, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(clean(report), indent=1, allow_nan=False) + "\n"
    )
    md = (
        stock_markdown(report) if report["kind"] == "stock" else screen_markdown(report)
    )
    (out / "report.md").write_text(md)
