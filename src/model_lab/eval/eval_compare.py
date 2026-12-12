"""Render a BEFORE/AFTER comparison of two eval runs to one self-contained HTML.

Built for the 2026-06-17 harness-improvement cycle: baseline (v13-ep1 librarian
as-shipped) vs after (soft-budget early wrap-up, finding #4). Shows headline-metric
deltas, latency distribution + percentiles (the "faster librarian" story), and
per-suite benchmark deltas. No external deps; bars are <div> widths.

Inputs (all optional; sections render only when both sides are present):
  --before-librarian / --after-librarian   kb_ask_eval JSON (aggregate + rows)
  --before-benchmark / --after-benchmark    benchmark.py results JSON (task list)
  --out --title --note
"""

import argparse
import html
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

HEADLINE = [
    ("completion_pct", "completion", "up"),
    ("ground_cite_pct", "ground-cite", "up"),
    ("refusal_correct_pct", "refusal-correct", "up"),
    ("fabrication_pct", "fabrication", "down"),
    ("infra_fail_pct", "infra-fail", "down"),
    ("degenerate_pct", "degenerate", "down"),
]


def _pct(v: float | None) -> float:
    return 0.0 if v is None else float(v)


def _delta_html(before: float | None, after: float | None, direction: str) -> str:
    """Coloured delta chip. 'up' metrics are good when after>before; 'down' inverse."""
    if before is None and after is None:
        return '<span class="delta flat">n/a</span>'
    d = _pct(after) - _pct(before)
    good = (d > 0) if direction == "up" else (d < 0)
    cls = (
        "up"
        if good and abs(d) >= 0.05
        else "down"
        if (not good) and abs(d) >= 0.05
        else "flat"
    )
    sign = "+" if d >= 0 else ""
    return f'<span class="delta {cls}">{sign}{d:.1f}</span>'


def _twobar(
    label: str, before: float | None, after: float | None, direction: str
) -> str:
    b, a = _pct(before), _pct(after)
    return (
        f'<div class="cmprow"><span class="lbl">{html.escape(label)}</span>'
        f'<span class="track"><span class="fill old" style="width:{b:.0f}%">'
        f"</span></span>"
        f'<span class="val">{b:.1f}</span>'
        f'<span class="arrow">&rarr;</span>'
        f'<span class="track"><span class="fill new" style="width:{a:.0f}%">'
        f"</span></span>"
        f'<span class="val">{a:.1f}</span>'
        f"{_delta_html(before, after, direction)}</div>"
    )


def _latencies(data: dict[str, Any]) -> list[float]:
    return sorted(
        e
        for r in data.get("rows", [])
        if (e := (r.get("raw", {}) or {}).get("elapsed_s")) is not None
    )


def _pctile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    i = min(len(xs) - 1, int(round(q * (len(xs) - 1))))
    return xs[i]


def _lat_table(before: dict[str, Any], after: dict[str, Any]) -> str:
    lb, la = _latencies(before), _latencies(after)

    def stat(xs: list[float], fn: Callable[[list[float]], float | None]) -> str:
        v = fn(xs)
        return f"{v:.0f}s" if v is not None else "-"

    rows = [
        ("count", str(len(lb)), str(len(la)), ""),
        (
            "median",
            stat(lb, lambda x: _pctile(x, 0.5)),
            stat(la, lambda x: _pctile(x, 0.5)),
            "down",
        ),
        (
            "p90",
            stat(lb, lambda x: _pctile(x, 0.9)),
            stat(la, lambda x: _pctile(x, 0.9)),
            "down",
        ),
        (
            "max",
            stat(lb, lambda x: x[-1] if x else None),
            stat(la, lambda x: x[-1] if x else None),
            "down",
        ),
        (
            "mean",
            stat(lb, lambda x: sum(x) / len(x) if x else None),
            stat(la, lambda x: sum(x) / len(x) if x else None),
            "down",
        ),
    ]
    body = "".join(
        f"<tr><td>{k}</td><td>{b}</td><td>{a}</td><td>{note}</td></tr>"
        for k, b, a, note in rows
    )
    return (
        "<table><tr><th>latency</th><th>before</th><th>after</th><th></th></tr>"
        f"{body}</table>"
    )


def librarian_section(before: dict[str, Any], after: dict[str, Any]) -> str:
    bars = "".join(
        _twobar(label, before.get(key), after.get(key), direction)
        for key, label, direction in HEADLINE
    )
    nb, na = before.get("n", "?"), after.get("n", "?")
    return f"""
    <h2>KB-librarian /ask &mdash; before (n={nb}) &rarr; after (n={na})</h2>
    <div class="card"><h3>Headline metrics (before &rarr; after &middot; &Delta;)</h3>{bars}
      <p class="note">Green &Delta; = improvement (completion/cite/refusal up; fabrication/infra down).</p></div>
    <div class="card"><h3>Latency &mdash; the soft-budget caps the slow tail</h3>{_lat_table(before, after)}</div>
    """  # noqa: E501  # page HTML kept byte-identical


def benchmark_section(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> str:
    def by_suite(results: list[dict[str, Any]]) -> defaultdict[str, dict[str, Any]]:
        d: defaultdict[str, dict[str, Any]] = defaultdict(
            lambda: {"n": 0, "correct": 0, "timeout": 0, "secs": []}
        )
        for r in results:
            t = r.get("type", "unknown")
            d[t]["n"] += 1
            if r.get("correct") is True:
                d[t]["correct"] += 1
            if "timeout" in (r.get("error") or ""):
                d[t]["timeout"] += 1
            if r.get("seconds"):
                d[t]["secs"].append(r["seconds"])
        return d

    db, da = by_suite(before), by_suite(after)
    suites = sorted(set(db) | set(da))
    rows = []
    for s in suites:
        b, a = (
            db.get(s, {"n": 0, "correct": 0, "timeout": 0}),
            da.get(s, {"n": 0, "correct": 0, "timeout": 0}),
        )
        accb = 100 * b["correct"] / b["n"] if b["n"] else None
        acca = 100 * a["correct"] / a["n"] if a["n"] else None
        rows.append(
            _twobar(f"{s}", accb, acca, "up")
            + f'<div class="subnote">timeouts {b["timeout"]} &rarr; '
            f"{a['timeout']}</div>"
        )
    tb = sum(d["correct"] for d in db.values()), sum(d["n"] for d in db.values())
    ta = sum(d["correct"] for d in da.values()), sum(d["n"] for d in da.values())
    ob = 100 * tb[0] / tb[1] if tb[1] else 0
    oa = 100 * ta[0] / ta[1] if ta[1] else 0
    return f"""
    <h2>benchmark.py kb_* &mdash; overall {ob:.1f}% ({tb[0]}/{tb[1]}) &rarr; {oa:.1f}% ({ta[0]}/{ta[1]})</h2>
    <div class="card"><h3>Per-suite accuracy before &rarr; after</h3>{"".join(rows)}</div>
    """  # noqa: E501  # page HTML kept byte-identical


CSS = """
body{font:14px/1.5 system-ui,sans-serif;max-width:1040px;margin:24px auto;padding:0 16px;color:#111}
h1{font-size:22px} h2{font-size:18px;margin-top:28px;border-bottom:2px solid #eee;padding-bottom:4px}
h3{font-size:14px;margin:0 0 10px}
.card{border:1px solid #e5e7eb;border-radius:8px;padding:14px;margin:10px 0;background:#fafafa}
.cmprow{display:flex;align-items:center;gap:6px;margin:5px 0}
.lbl{width:140px;font-size:12px;color:#374151;text-align:right;flex-shrink:0}
.track{flex:1;background:#eceff3;border-radius:4px;height:15px;overflow:hidden;min-width:60px}
.fill{display:block;height:100%}.fill.old{background:#9ca3af}.fill.new{background:#2563eb}
.val{width:38px;font-size:11px;color:#374151;flex-shrink:0;text-align:right}
.arrow{color:#9ca3af;flex-shrink:0}
.delta{width:54px;font-size:12px;font-weight:600;flex-shrink:0;text-align:right}
.delta.up{color:#16a34a}.delta.down{color:#dc2626}.delta.flat{color:#9ca3af}
.subnote{font-size:11px;color:#6b7280;margin:-2px 0 6px 146px}
.note{font-size:11px;color:#6b7280;margin:6px 0 0}
table{border-collapse:collapse;width:auto;font-size:12px;margin:4px 0}
th,td{border:1px solid #e5e7eb;padding:3px 10px;text-align:left} th{background:#f3f4f6}
.meta{color:#6b7280;font-size:12px}
"""  # noqa: E501  # page HTML kept byte-identical


def _load(path: str | None) -> Any:
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--before-librarian")
    ap.add_argument("--after-librarian")
    ap.add_argument("--before-benchmark")
    ap.add_argument("--after-benchmark")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="RLM eval comparison")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    parts = [f"<h1>{html.escape(args.title)}</h1>"]
    if args.note:
        parts.append(f'<p class="meta">{html.escape(args.note)}</p>')
    bl, al = _load(args.before_librarian), _load(args.after_librarian)
    if bl is not None and al is not None:
        parts.append(librarian_section(bl, al))
    bb, ab = _load(args.before_benchmark), _load(args.after_benchmark)
    if bb is not None and ab is not None:
        parts.append(benchmark_section(bb, ab))
    doc = (
        f"<!doctype html><meta charset=utf-8><title>{html.escape(args.title)}</title>"
        f"<style>{CSS}</style>{''.join(parts)}"
    )
    Path(args.out).write_text(doc)
    print(f"wrote {args.out} ({len(doc)} bytes)")


if __name__ == "__main__":
    main()
