"""Render eval results to a single self-contained HTML artifact (no external deps).

Inputs:
  --librarian  kb_ask_eval JSON (aggregate + rows)   [optional]
  --benchmark  benchmark.py results JSON (list of task records) [optional]
  --out        output .html path
  --title      report title

The HTML embeds all CSS inline and draws bars with <div> widths, so it opens
anywhere with no network. Designed to be regenerated as new runs land.
"""

import argparse
import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _bar(pct: float | None, label: str, color: str = "#3b82f6") -> str:
    pct = 0 if pct is None else pct
    return (
        f'<div class="barrow"><span class="lbl">{html.escape(label)}</span>'
        f'<span class="track"><span class="fill" '
        f'style="width:{pct:.0f}%;background:{color}"></span></span>'
        f'<span class="val">{pct:.1f}%</span></div>'
    )


def _metric_color(key: str, pct: float | None) -> str:
    good = {"completion_pct", "ground_cite_pct", "refusal_correct_pct"}
    bad = {"fabrication_pct", "infra_fail_pct", "degenerate_pct"}
    if pct is None:
        return "#9ca3af"
    if key in good:
        return "#16a34a" if pct >= 70 else "#f59e0b" if pct >= 40 else "#dc2626"
    if key in bad:
        return "#dc2626" if pct >= 20 else "#f59e0b" if pct >= 5 else "#16a34a"
    return "#3b82f6"


def librarian_section(data: dict[str, Any]) -> str:
    agg = {
        k: data.get(k)
        for k in (
            "completion_pct",
            "ground_cite_pct",
            "refusal_correct_pct",
            "fabrication_pct",
            "infra_fail_pct",
            "degenerate_pct",
        )
    }
    rows = data.get("rows", [])
    n = data.get("n", len(rows))
    bars = "".join(
        _bar(v, k.replace("_pct", "").replace("_", " "), _metric_color(k, v))
        for k, v in agg.items()
    )

    # failure taxonomy
    uncited = [r for r in rows if r.get("completed") and not r.get("ground_cited")]
    infra = [r for r in rows if r.get("infra_fail")]
    fabricated = [r for r in rows if r.get("fabricated")]
    degenerate = [r for r in rows if r.get("degenerate")]
    # latency buckets
    elapsed = [
        r.get("raw", {}).get("elapsed_s")
        for r in rows
        if r.get("raw", {}).get("elapsed_s")
    ]
    buckets: defaultdict[str, int] = defaultdict(int)
    for e in elapsed:
        b = (
            "<60s"
            if e < 60
            else "60-180s"
            if e < 180
            else "180-400s"
            if e < 400
            else "400-600s"
            if e < 600
            else ">=600s"
        )
        buckets[b] += 1
    order = ["<60s", "60-180s", "180-400s", "400-600s", ">=600s"]
    maxb = max(buckets.values()) if buckets else 1
    lat = "".join(
        f'<div class="barrow"><span class="lbl">{b}</span>'
        f'<span class="track"><span class="fill" '
        f'style="width:{100 * buckets.get(b, 0) / maxb:.0f}%;background:#6366f1">'
        f"</span></span>"
        f'<span class="val">{buckets.get(b, 0)}</span></div>'
        for b in order
    )

    def row_table(rs: list[dict[str, Any]]) -> str:
        out = [
            "<table><tr><th>covered?</th><th>outcome</th><th>elapsed</th><th>cites</th><th>question</th></tr>"
        ]
        for r in rs:
            raw = r.get("raw", {})
            outcome = (
                "uncited"
                if r.get("completed") and not r.get("ground_cited")
                else "cited"
                if r.get("ground_cited")
                else "INFRA"
                if r.get("infra_fail")
                else "DEGEN"
                if r.get("degenerate")
                else "refused"
                if r.get("refused")
                else "fail"
            )
            cov = "cov" if r.get("refusal_correct") is None else "UNCOV"
            el = raw.get("elapsed_s")
            el_s = f"{el:.0f}s" if el else "-"
            ncite = len(raw.get("citations") or [])
            q = html.escape((r.get("question") or "")[:80])
            out.append(
                f'<tr><td>{cov}</td><td class="o-{outcome}">{outcome}</td>'
                f'<td>{el_s}</td><td>{ncite}</td><td class="q">{q}</td></tr>'
            )
        out.append("</table>")
        return "".join(out)

    return f"""
    <h2>KB-librarian /ask eval &mdash; n={n}</h2>
    <div class="grid">
      <div class="card"><h3>Headline metrics</h3>{bars}</div>
      <div class="card"><h3>Latency distribution (completed asks)</h3>{lat}
        <p class="note">{len(elapsed)} timed asks; the &gt;=600s bucket is the over-read timeout.</p></div>
    </div>
    <div class="card"><h3>Failure taxonomy</h3>
      <p><b>{len(uncited)}</b> completed-but-uncited &middot; <b>{len(infra)}</b> infra/timeout &middot;
         <b>{len(degenerate)}</b> degeneration (no-answer spin) &middot;
         <b>{len(fabricated)}</b> fabricated-on-uncovered</p>
    </div>
    <details open><summary>Completed-but-uncited ({len(uncited)})</summary>{row_table(uncited)}</details>
    <details><summary>Infra/timeout failures ({len(infra)})</summary>{row_table(infra)}</details>
    <details><summary>Degenerations &mdash; no-answer reasoning spin ({len(degenerate)})</summary>{row_table(degenerate)}</details>
    <details><summary>Fabrications on uncovered ({len(fabricated)})</summary>{row_table(fabricated)}</details>
    """  # noqa: E501  # page HTML kept byte-identical


def benchmark_section(results: list[dict[str, Any]]) -> str:
    by_type: defaultdict[str, dict[str, Any]] = defaultdict(
        lambda: {"n": 0, "correct": 0, "timeout": 0, "error": 0, "secs": []}
    )
    for r in results:
        t = r.get("type", "unknown")
        d = by_type[t]
        d["n"] += 1
        if r.get("correct") is True:
            d["correct"] += 1
        err = r.get("error", "") or ""
        if "timeout" in err:
            d["timeout"] += 1
        elif r.get("correct") is False and err:
            d["error"] += 1
        if r.get("seconds"):
            d["secs"].append(r["seconds"])
    rows = []
    for t in sorted(by_type):
        d = by_type[t]
        acc = 100 * d["correct"] / d["n"] if d["n"] else 0
        avg = sum(d["secs"]) / len(d["secs"]) if d["secs"] else 0
        col = "#16a34a" if acc >= 70 else "#f59e0b" if acc >= 40 else "#dc2626"
        rows.append(
            f'<div class="barrow"><span class="lbl">{html.escape(t)} (n={d["n"]})'
            f"</span>"
            f'<span class="track"><span class="fill" '
            f'style="width:{acc:.0f}%;background:{col}"></span></span>'
            f'<span class="val">{acc:.0f}% &middot; '
            f"{d['timeout']}to/{d['error']}err &middot; {avg:.0f}s</span></div>"
        )
    total_n = sum(d["n"] for d in by_type.values())
    total_c = sum(d["correct"] for d in by_type.values())
    overall = 100 * total_c / total_n if total_n else 0
    return f"""
    <h2>benchmark.py capability suites &mdash; overall {overall:.1f}% ({total_c}/{total_n})</h2>
    <div class="card"><h3>Per-suite accuracy (bar) &middot; timeouts/errors &middot; avg latency</h3>
      {"".join(rows)}</div>
    """  # noqa: E501  # page HTML kept byte-identical


CSS = """
body{font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px;color:#111}
h1{font-size:22px} h2{font-size:18px;margin-top:28px;border-bottom:2px solid #eee;padding-bottom:4px}
h3{font-size:14px;margin:0 0 10px} .grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.card{border:1px solid #e5e7eb;border-radius:8px;padding:14px;margin:10px 0;background:#fafafa}
.barrow{display:flex;align-items:center;gap:8px;margin:4px 0}
.lbl{width:190px;font-size:12px;color:#374151;text-align:right;flex-shrink:0}
.track{flex:1;background:#eceff3;border-radius:4px;height:16px;overflow:hidden}
.fill{display:block;height:100%}
.val{width:150px;font-size:12px;color:#374151;flex-shrink:0}
.note{font-size:11px;color:#6b7280;margin:6px 0 0}
table{border-collapse:collapse;width:100%;font-size:12px;margin:8px 0}
th,td{border:1px solid #e5e7eb;padding:3px 6px;text-align:left} th{background:#f3f4f6}
td.q{color:#374151} .o-uncited{color:#b45309;font-weight:600} .o-INFRA{color:#dc2626;font-weight:600}
.o-cited{color:#16a34a} .o-refused{color:#2563eb} .o-fail{color:#dc2626} .o-DEGEN{color:#9333ea;font-weight:600}
details{margin:8px 0} summary{cursor:pointer;font-weight:600;font-size:13px}
.meta{color:#6b7280;font-size:12px}
"""  # noqa: E501  # page HTML kept byte-identical


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--librarian")
    ap.add_argument("--benchmark")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="RLM eval report")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    parts = [f"<h1>{html.escape(args.title)}</h1>"]
    if args.note:
        parts.append(f'<p class="meta">{html.escape(args.note)}</p>')
    if args.librarian and Path(args.librarian).exists():
        parts.append(librarian_section(json.loads(Path(args.librarian).read_text())))
    if args.benchmark and Path(args.benchmark).exists():
        parts.append(benchmark_section(json.loads(Path(args.benchmark).read_text())))
    doc = (
        f"<!doctype html><meta charset=utf-8><title>{html.escape(args.title)}</title>"
        f"<style>{CSS}</style>{''.join(parts)}"
    )
    Path(args.out).write_text(doc)
    print(f"wrote {args.out} ({len(doc)} bytes)")


if __name__ == "__main__":
    main()
