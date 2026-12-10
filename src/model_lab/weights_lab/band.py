from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from model_lab.weights_lab.vram import CARD_MIB

HIGHER_IS_BETTER = {
    "pp_tps": True,
    "tg_tps": True,
    "acceptance": True,
    "mean_len": True,
    "ms_per_cycle": False,
    "vram_peak_mib": False,
    "pp512_tps": True,
    "tg128_tps": True,
}
SERVER_METRICS = ("pp_tps", "tg_tps", "ms_per_cycle", "acceptance", "mean_len")
SHORT_PROMPT_TOKENS = 1024
FIT_CASE = "depth_262k_g"
EMBED_RESERVE_MIB = 1024
REQUIRED_MARGIN_MIB = 1024
FLOOR_MARGIN_MIB = 512
DEPTH_TOLERANCE = 0.02


@dataclass(frozen=True)
class Obs:
    source: str
    case: str
    depth: int
    metric: str
    arm: str
    pair: int
    value: float


def _pair_of(tag: str) -> int:
    return int(tag[1:])


def server_observations(record: Mapping[str, Any]) -> list[Obs]:
    arm, pair = record["tag"][0], _pair_of(record["tag"])
    out: list[Obs] = []
    for c in record["cases"]:
        t = c["timings"]
        for metric in SERVER_METRICS:
            if metric == "pp_tps" and t["prompt_n"] < SHORT_PROMPT_TOKENS:
                continue
            if metric in t["metrics"]:
                out.append(
                    Obs(
                        "server",
                        c["case"],
                        t["prompt_n"] if c["depth"] else 0,
                        metric,
                        arm,
                        pair,
                        float(t["metrics"][metric]),
                    )
                )
        if c.get("vram_peak_mib") is not None:
            out.append(
                Obs(
                    "server",
                    c["case"],
                    t["prompt_n"] if c["depth"] else 0,
                    "vram_peak_mib",
                    arm,
                    pair,
                    float(c["vram_peak_mib"]),
                )
            )
    return out


def bench_observations(record: Mapping[str, Any]) -> list[Obs]:
    arm, pair = record["tag"][0], _pair_of(record["tag"])
    return [
        Obs(
            "llama-bench",
            f"{r['test']}@d{r['n_depth']}",
            int(r["n_depth"]),
            f"{r['test']}_tps",
            arm,
            pair,
            float(st.median(r["samples_ts"])),
        )
        for r in record["results"]
    ]


def load_records(session: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    raw = session / "raw"
    servers = [json.loads(p.read_text()) for p in sorted(raw.glob("server-*.json"))]
    benches = [json.loads(p.read_text()) for p in sorted(raw.glob("bench-*.json"))]

    def clean(rs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [r for r in rs if not r.get("loadavg", {}).get("contended")]

    return clean(servers), clean(benches)


def load_failures(session: Path) -> list[dict[str, Any]]:
    return [
        json.loads(p.read_text())
        for p in sorted((session / "raw").glob("failure-*.json"))
    ]


def observations(
    servers: Iterable[Mapping[str, Any]], benches: Iterable[Mapping[str, Any]]
) -> list[Obs]:
    out: list[Obs] = []
    for s in servers:
        out += server_observations(s)
    for b in benches:
        out += bench_observations(b)
    return out


def _key(o: Obs) -> tuple[str, str, str]:
    return (o.source, o.case, o.metric)


def pair_deltas_pct(obs: Sequence[Obs]) -> list[float]:
    by_pair: dict[int, dict[str, float]] = defaultdict(dict)
    for o in obs:
        by_pair[o.pair][o.arm] = o.value
    return [
        100.0 * (v["b"] - v["a"]) / v["a"]
        for _, v in sorted(by_pair.items())
        if "a" in v and "b" in v and v["a"] != 0
    ]


@dataclass(frozen=True)
class BandRow:
    source: str
    case: str
    metric: str
    depth: int
    n: int
    median: float
    min: float
    max: float
    spread_pct: float
    pair_deltas_pct: list[float]
    band_pct: float


def build_band(obs: Sequence[Obs]) -> list[BandRow]:
    groups: dict[tuple[str, str, str], list[Obs]] = defaultdict(list)
    for o in obs:
        groups[_key(o)].append(o)
    rows: list[BandRow] = []
    for (source, case, metric), g in groups.items():
        values = [o.value for o in g]
        med = st.median(values)
        deltas = pair_deltas_pct(g)
        rows.append(
            BandRow(
                source=source,
                case=case,
                metric=metric,
                depth=int(st.median(o.depth for o in g)),
                n=len(values),
                median=med,
                min=min(values),
                max=max(values),
                spread_pct=100.0 * (max(values) - min(values)) / med if med else 0.0,
                pair_deltas_pct=deltas,
                band_pct=max((abs(d) for d in deltas), default=0.0),
            )
        )
    return sorted(rows, key=lambda r: (r.depth, r.source, r.case, r.metric))


def hash_check(servers: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    seen: dict[str, set[str]] = defaultdict(set)
    for s in servers:
        for c in s["cases"]:
            if c["greedy"] and c["timings"]["content_hash"]:
                seen[c["case"]].add(c["timings"]["content_hash"])
    return {k: sorted(v) for k, v in sorted(seen.items())}


@dataclass(frozen=True)
class Fit:
    case: str
    depth: int | None
    card_mib: int
    peak_total_mib: int | None
    desktop_mib: int | None
    model_mib: int | None
    embed_reserve_mib: int
    margin_mib: int | None
    required_mib: int
    floor_mib: int
    verdict: str
    oom: tuple[str, ...] = ()


def fit_verdict(
    servers: Sequence[Mapping[str, Any]],
    arm: str | None = None,
    embed_reserve: int = EMBED_RESERVE_MIB,
    required: int = REQUIRED_MARGIN_MIB,
    floor: int = FLOOR_MARGIN_MIB,
    card: int = CARD_MIB,
    failures: Sequence[Mapping[str, Any]] = (),
) -> Fit | None:
    oom = tuple(
        sorted(
            f["tag"]
            for f in failures
            if f["oom"] and (arm is None or f["tag"][0] == arm)
        )
    )
    if oom:
        return Fit(
            FIT_CASE,
            None,
            card,
            None,
            None,
            None,
            embed_reserve,
            None,
            required,
            floor,
            "FAIL",
            oom,
        )
    peaks: list[tuple[int, int, int, int]] = []
    for s in servers:
        if arm is not None and s["tag"][0] != arm:
            continue
        reserve = 0 if s["vram"].get("embed_resident") else embed_reserve
        for c in s["cases"]:
            if c["case"] == FIT_CASE and c.get("vram_peak_mib") is not None:
                peaks.append(
                    (
                        int(c["vram_peak_mib"]) + reserve,
                        int(c["vram_peak_mib"]),
                        int(s["vram"]["desktop_mib"]),
                        int(c["timings"]["prompt_n"]),
                    )
                )
    if not peaks:
        return None
    charged, peak, desktop, depth = max(peaks)
    margin = card - charged
    verdict = (
        "PASS" if margin >= required else ("MARGINAL" if margin >= floor else "FAIL")
    )
    return Fit(
        FIT_CASE,
        depth,
        card,
        peak,
        desktop,
        peak - desktop,
        charged - peak,
        margin,
        required,
        floor,
        verdict,
    )


@dataclass(frozen=True)
class Comparison:
    source: str
    case: str
    metric: str
    depth: int
    band_pct: float
    median_delta_pct: float
    pair_deltas_pct: list[float]
    verdict: str


def compare(band: Sequence[Mapping[str, Any]], obs: Sequence[Obs]) -> list[Comparison]:
    by_key = {(r["source"], r["case"], r["metric"]): r for r in band}
    groups: dict[tuple[str, str, str], list[Obs]] = defaultdict(list)
    for o in obs:
        groups[_key(o)].append(o)
    unexpected = sorted(
        k for k in set(groups) - set(by_key) if {o.arm for o in groups[k]} == {"a", "b"}
    )
    if unexpected:
        raise ValueError(f"results the band has no row for: {unexpected}")
    out: list[Comparison] = []
    for key, g in sorted(groups.items()):
        row = by_key.get(key)
        deltas = pair_deltas_pct(g)
        if row is None or not deltas:
            continue
        for o in g:
            if abs(o.depth - row["depth"]) > DEPTH_TOLERANCE * row["depth"]:
                raise ValueError(
                    f"{key} ran at {o.depth} tokens, the band at {row['depth']}"
                )
        med = st.median(deltas)
        better = (med > 0) == HIGHER_IS_BETTER[key[2]]
        if abs(med) <= row["band_pct"]:
            verdict = "within"
        else:
            verdict = "better" if better else "worse"
        out.append(
            Comparison(
                key[0],
                key[1],
                key[2],
                row["depth"],
                row["band_pct"],
                med,
                deltas,
                verdict,
            )
        )
    return out


def _fmt(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.3f}" if abs(v) < 10 else f"{v:.2f}"


def _depth(d: int) -> str:
    return f"{d:,}"


def band_markdown(
    rows: Sequence[BandRow], fit: Fit | None, hashes: Mapping[str, list[str]]
) -> str:
    lines = [
        "| depth (tokens) | source | case | metric | n | median | min | max | spread | "
        "A/A band |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {_depth(r.depth)} | {r.source} | {r.case} | {r.metric} | {r.n} | "
            f"{_fmt(r.median)} "
            f"| {_fmt(r.min)} | {_fmt(r.max)} | {r.spread_pct:.2f}% | "
            f"±{r.band_pct:.2f}% |"
        )
    if fit is None:
        lines += ["", f"**Fit: FAIL.** No run finished {FIT_CASE} (OOM or crash)."]
    elif fit.oom:
        lines += ["", f"**Fit: FAIL.** Out of memory in {', '.join(fit.oom)}."]
    else:
        lines += [
            "",
            f"**Fit: {fit.verdict}.** Peak {fit.peak_total_mib} MiB used at "
            f"{fit.depth} tokens "
            f"({fit.case}), {fit.desktop_mib} MiB of it the desktop; margin "
            f"{fit.card_mib} - {fit.peak_total_mib} - {fit.embed_reserve_mib} (:8084 "
            "bge-m3) = "
            f"**{fit.margin_mib} MiB** against {fit.required_mib} MiB required "
            f"(floor {fit.floor_mib} MiB).",
        ]
    lines += ["", "| greedy case | distinct content hashes |", "|---|---|"]
    lines += [f"| {k} | {', '.join(v)} |" for k, v in hashes.items()]
    return "\n".join(lines) + "\n"


def compare_markdown(rows: Sequence[Comparison], fit: Fit | None) -> str:
    lines = [
        "| depth | source | case | metric | B vs A (median) | pairs | A/A band | "
        "verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in rows:
        pairs = " ".join(f"{d:+.2f}" for d in c.pair_deltas_pct)
        lines.append(
            f"| {_depth(c.depth)} | {c.source} | {c.case} | {c.metric} | "
            f"{c.median_delta_pct:+.2f}% "
            f"| {pairs} | ±{c.band_pct:.2f}% | {c.verdict} |"
        )
    if fit is None:
        lines += [
            "",
            f"**Fit (arm b): FAIL.** No arm b run finished {FIT_CASE} (OOM or crash).",
        ]
    elif fit.oom:
        lines += ["", f"**Fit (arm b): FAIL.** Out of memory in {', '.join(fit.oom)}."]
    else:
        lines += ["", f"**Fit (arm b): {fit.verdict}**, margin {fit.margin_mib} MiB."]
    return "\n".join(lines) + "\n"


BENCH_DEPTH_FOR_CASE = {
    "short_code_g": 0,
    "short_math_g": 0,
    "smoke_budget_s": 0,
    "depth_32k_g": 32768,
    "depth_128k_g": 131072,
    "depth_262k_g": 262144,
}


def _cell(
    rows: Mapping[tuple[str, str, str], Mapping[str, Any]], key: tuple[str, str, str]
) -> str:
    r = rows.get(key)
    if r is None:
        return "-"
    return f"{_fmt(float(r['median']))} ±{float(r['band_pct']):.1f}%"


def summary_markdown(bands: Sequence[tuple[str, Mapping[str, Any]]]) -> str:
    lines: list[str] = []
    for label, data in bands:
        rows = {(r["source"], r["case"], r["metric"]): r for r in data["rows"]}
        cases = sorted(
            {r["case"] for r in data["rows"] if r["source"] == "server"},
            key=lambda c: (next(r["depth"] for r in data["rows"] if r["case"] == c), c),
        )
        lines += [
            f"### {label}",
            "",
            "| case | depth (tokens) | llama-bench pp512 tok/s | llama-bench tg128 "
            "tok/s "
            "| server pp tok/s | server tg tok/s | ms per spec cycle | drafter "
            "acceptance "
            "| peak VRAM MiB |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for case in cases:
            depth = next(r["depth"] for r in data["rows"] if r["case"] == case)
            bd = BENCH_DEPTH_FOR_CASE.get(case)
            pp = (
                _cell(rows, ("llama-bench", f"pp512@d{bd}", "pp512_tps"))
                if bd is not None
                else "-"
            )
            tg = (
                _cell(rows, ("llama-bench", f"tg128@d{bd}", "tg128_tps"))
                if bd is not None
                else "-"
            )
            lines.append(
                f"| {case} | {depth:,} | {pp} | {tg} "
                + " ".join(
                    f"| {_cell(rows, ('server', case, m))}"
                    for m in (
                        "pp_tps",
                        "tg_tps",
                        "ms_per_cycle",
                        "acceptance",
                        "vram_peak_mib",
                    )
                )
                + " |"
            )
        fit = data.get("fit")
        if fit and fit.get("oom"):
            lines += ["", f"Fit: **FAIL**, out of memory in {', '.join(fit['oom'])}."]
        elif fit:
            lines += [
                "",
                f"Fit: **{fit['verdict']}**, {fit['margin_mib']} MiB left at "
                f"{fit['depth']:,} tokens "
                f"(peak {fit['peak_total_mib']} MiB, desktop {fit['desktop_mib']} MiB, "
                f"{fit['embed_reserve_mib']} MiB :8084 reserve; pass needs "
                f"{fit['required_mib']}).",
            ]
        lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.band")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="noise band from an A/A session")
    b.add_argument("session", type=Path)
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare", help="an A/B session against a stored band")
    c.add_argument("session", type=Path)
    c.add_argument("--band", type=Path, required=True)
    sm = sub.add_parser("summary", help="one table per stored band")
    sm.add_argument("bands", nargs="+", help="label=path/to/band.json")
    sm.add_argument("--out", type=Path)
    for p in (b, c):
        p.add_argument("--embed-reserve-mib", type=int, default=EMBED_RESERVE_MIB)
        p.add_argument("--required-margin-mib", type=int, default=REQUIRED_MARGIN_MIB)
    args = ap.parse_args(argv)

    if args.cmd == "summary":
        pairs = [item.split("=", 1) for item in args.bands]
        md = summary_markdown(
            [(lbl, json.loads(Path(p).read_text())) for lbl, p in pairs]
        )
        if args.out:
            args.out.write_text(md)
        sys.stdout.write(md)
        return 0
    rows_in = (
        json.loads(args.band.read_text()).get("rows") if args.cmd == "compare" else [0]
    )
    if not isinstance(rows_in, list) or not rows_in:
        sys.stderr.write(f"{args.band} has no rows\n")
        return 1
    servers, benches = load_records(args.session)
    failures = load_failures(args.session)
    obs = observations(servers, benches)
    meta = json.loads((args.session / "session.json").read_text())
    baseline = {
        "profile": meta["profile"]["name"],
        "arm": meta["arms"][0],
        "pins": (meta.get("pins") or [None])[0],
    }
    if args.cmd == "build":
        pins = meta.get("pins") or []
        if (
            meta["arms"][0] | {"label": "b"} != meta["arms"][1]
            or len(pins) != 2
            or not isinstance(pins[0], list)
            or not pins[0]
            or pins[0] != pins[1]
        ):
            sys.stderr.write(
                "a noise band needs the same model, drafter and pins on both arms\n"
            )
            return 2
        rows = build_band(obs)
        fit = fit_verdict(
            servers,
            embed_reserve=args.embed_reserve_mib,
            required=args.required_margin_mib,
            failures=failures,
        )
        hashes = hash_check(servers)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "band.json").write_text(
            json.dumps(
                {
                    "session": str(args.session),
                    "baseline": baseline,
                    "rows": [asdict(r) for r in rows],
                    "fit": asdict(fit) if fit else None,
                    "greedy_hashes": hashes,
                },
                indent=2,
            )
            + "\n"
        )
        md = band_markdown(rows, fit, hashes)
        (args.out / "band.md").write_text(md)
    else:
        band = json.loads(args.band.read_text())
        theirs = band.get("baseline") or {}
        same = (
            theirs.get("profile") == baseline["profile"]
            and theirs.get("arm") == baseline["arm"]
            and baseline["pins"] is not None
            and theirs.get("pins") == baseline["pins"]
        )
        if not same:
            sys.stderr.write(
                f"band baseline {theirs} does not match arm a {baseline}\n"
            )
            return 2
        rows_c = compare(band["rows"], obs)
        fit = fit_verdict(
            servers,
            arm="b",
            embed_reserve=args.embed_reserve_mib,
            required=args.required_margin_mib,
            failures=failures,
        )
        missing = sorted(
            {(r["source"], r["case"], r["metric"]) for r in band["rows"]}
            - {(c.source, c.case, c.metric) for c in rows_c}
        )
        (args.session / "compare.json").write_text(
            json.dumps(
                {
                    "band": str(args.band),
                    "complete": not missing,
                    "missing": missing,
                    "rows": [asdict(r) for r in rows_c],
                    "fit": asdict(fit) if fit else None,
                },
                indent=2,
            )
            + "\n"
        )
        md = compare_markdown(rows_c, fit)
        if missing:
            md = (
                f"**INCOMPLETE:** {len(missing)} of {len(band['rows'])} band rows "
                "have no paired result.\n\n" + md
            )
        (args.session / "compare.md").write_text(md)
        if missing:
            sys.stdout.write(md)
            sys.stderr.write(
                f"{len(missing)} band rows have no paired result: {missing}\n"
            )
            return 1
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
