from __future__ import annotations

import hashlib
import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from model_lab.weights_lab.hashing import HashCache
from model_lab.weights_lab.manifest import Manifest
from model_lab.weights_lab.tier0 import sources
from model_lab.weights_lab.tier0.chat import (
    IM_END,
    IM_START,
    THINK_CLOSE,
    THINK_OPEN,
    completion_tail,
    generation_prompt,
    render_messages,
)
from model_lab.weights_lab.tier0.config import SliceConfig, Tier0Config
from model_lab.weights_lab.tier0.tapio import Piece, Range, TapSeq, spec_bytes

Tokenizer = Callable[[Sequence[Sequence[Piece]]], list[list[int]]]
TraceRole = Literal["rushing-fail", "fail", "pass"]
WindowKind = Literal["hotspot", "head"]


class BuildError(RuntimeError):
    pass


@dataclass(frozen=True)
class TraceRow:
    question_id: str
    sample: int
    passed: bool
    messages: tuple[Mapping[str, str], ...]
    reasoning: str
    content: str


@dataclass(frozen=True)
class TraceEntry:
    item: str
    sample: int
    passed: bool
    role: TraceRole
    window: WindowKind
    prompt_tokens: int
    reasoning_tokens: int
    stop_pos: int | None
    matched: tuple[tuple[int, int, int], ...] = ()


@dataclass(frozen=True)
class SliceEntry:
    slice: str
    index: int
    source: str
    greedy: bool


@dataclass
class Tier0Spec:
    seqs: list[TapSeq] = field(default_factory=list)
    traces: dict[int, TraceEntry] = field(default_factory=dict)
    slices: dict[int, SliceEntry] = field(default_factory=dict)
    watch: list[int] = field(default_factory=list)
    greedy_n: int = 0
    skipped: list[str] = field(default_factory=list)

    def to_bytes(self) -> bytes:
        return spec_bytes(self.seqs, self.watch, self.greedy_n)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def max_len(self) -> int:
        return max(
            len(s.tokens) + (self.greedy_n if s.greedy else 0) for s in self.seqs
        )

    def to_json(self) -> dict[str, object]:
        return {
            "sha256": self.sha256(),
            "watch": self.watch,
            "greedy_n": self.greedy_n,
            "skipped": self.skipped,
            "seqs": [
                {
                    "n_tokens": len(s.tokens),
                    "score": [list(r) for r in s.ranges],
                    "greedy": s.greedy,
                    "ref": s.ref,
                    "trace": asdict(self.traces[i]) if i in self.traces else None,
                    "slice": asdict(self.slices[i]) if i in self.slices else None,
                }
                for i, s in enumerate(self.seqs)
            ],
        }

    def add(self, seq: TapSeq) -> int:
        self.seqs.append(seq)
        return len(self.seqs) - 1


def load_trace_rows(data: bytes, model: str) -> list[TraceRow]:
    rows = []
    for line in data.decode().splitlines():
        r = json.loads(line)
        if r["model"] != model:
            continue
        rows.append(
            TraceRow(
                str(r["question_id"]),
                int(r["sample"]),
                bool(r["passed"]),
                tuple(r["messages"]),
                r["reasoning"],
                r["content"],
            )
        )
    rows.sort(key=lambda r: (r.question_id, r.sample))
    return rows


def rushing_fails(lengths: Mapping[int, tuple[bool, int]], ratio: float) -> set[int]:
    """FAIL samples whose reasoning is at most 1/ratio of the PASS median."""
    passes = [n for ok, n in lengths.values() if ok]
    if not passes:
        return set()
    median = statistics.median(passes)
    return {s for s, (ok, n) in lengths.items() if not ok and n * ratio <= median}


Window = tuple[int, int, int]


def trace_windows(
    role: TraceRole, reasoning: int, depths: Sequence[int], window: int
) -> tuple[WindowKind, tuple[Window, ...]]:
    """Reasoning-relative (depth, begin, end) windows of scored positions;
    position k predicts reasoning token k, and position `reasoning` predicts
    </think>. A rushing FAIL gets the window that ends at its own stop, and a
    PASS gets one window per rushing-FAIL depth it reasons past, so each stop is
    compared with PASS tokens at the same depth."""
    past = sorted({d for d in depths if d < reasoning})
    if role == "rushing-fail":
        ends = [(reasoning, reasoning + 1)]
        kind: WindowKind = "hotspot"
    elif role == "pass" and past:
        ends = [(d, d + 1) for d in past]
        kind = "hotspot"
    else:
        ends = [(reasoning, min(window, reasoning + 1))]
        kind = "head"
    return kind, tuple((d, max(0, e - window), e) for d, e in ends)


def merge_ranges(ranges: Sequence[Range]) -> tuple[Range, ...]:
    out: list[Range] = []
    for b, e in sorted(ranges):
        if out and b <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((b, e))
    return tuple(out)


def add_traces(
    spec: Tier0Spec, cfg: Tier0Config, rows: Sequence[TraceRow], tokenize: Tokenizer
) -> None:
    by_item: dict[str, list[TraceRow]] = {}
    for r in rows:
        by_item.setdefault(r.question_id, []).append(r)
    docs: list[list[Piece]] = []
    chosen: list[TraceRow] = []
    bad = [
        f"{item} ({'not in the traces' if not group else 'not mixed PASS/FAIL'})"
        for item in cfg.traces.items
        for group in [by_item.get(item, [])]
        if not any(r.passed for r in group) or all(r.passed for r in group)
    ]
    if bad:
        raise BuildError(f"self-contrast items need PASS and FAIL traces: {bad}")
    for item in cfg.traces.items:
        for r in by_item[item]:
            docs.append(generation_prompt(r.messages, cfg.traces.effort))
            docs.append([(r.reasoning, False)])
            docs.append(completion_tail(r.content))
            chosen.append(r)
    toks = tokenize(docs)
    by_trace = {
        (r.question_id, r.sample): (toks[3 * i], toks[3 * i + 1], toks[3 * i + 2])
        for i, r in enumerate(chosen)
    }
    for item in cfg.traces.items:
        group = [r for r in chosen if r.question_id == item]
        if not group:
            continue
        lengths = {
            r.sample: (r.passed, len(by_trace[(item, r.sample)][1])) for r in group
        }
        rushing = rushing_fails(lengths, cfg.traces.rushing_ratio)
        depths = [lengths[s][1] for s in rushing]
        for r in group:
            prompt, reasoning, tail = by_trace[(item, r.sample)]
            role: TraceRole = (
                "pass"
                if r.passed
                else "rushing-fail"
                if r.sample in rushing
                else "fail"
            )
            kind, windows = trace_windows(
                role, len(reasoning), depths, cfg.traces.window
            )
            tokens = [*prompt, *reasoning, *tail]
            p0 = len(prompt) - 1
            end = max(e for _, _, e in windows)
            ranges = merge_ranges([(p0 + b, p0 + e) for _, b, e in windows])
            seq = TapSeq(tuple(tokens[: p0 + end + 1]), ranges)
            stop = p0 + len(reasoning)
            idx = spec.add(seq)
            spec.traces[idx] = TraceEntry(
                item,
                r.sample,
                r.passed,
                role,
                kind,
                len(prompt),
                len(reasoning),
                stop if stop < p0 + end else None,
                windows if kind == "hotspot" else (),
            )


def chunk_round_robin(
    docs: Sequence[Sequence[int]], ctx: int, count: int
) -> list[tuple[int, list[int]]]:
    per_doc = [
        [list(d[i : i + ctx]) for i in range(0, len(d) - ctx + 1, ctx)] for d in docs
    ]
    out: list[tuple[int, list[int]]] = []
    k = 0
    while len(out) < count:
        progressed = False
        for di, chunks in enumerate(per_doc):
            if k < len(chunks) and len(out) < count:
                out.append((di, chunks[k]))
                progressed = True
        if not progressed:
            break
        k += 1
    return out


def slice_docs(
    sc: SliceConfig, ds: sources.Dataset, cache: HashCache, cfg: Tier0Config
) -> tuple[list[str], list[list[Piece]]]:
    if sc.kind in ("perplexity-chunks", "documents"):
        names = [str(f.path) for f in ds.files]
        texts = [sources.read_file(f, cache).decode() for f in ds.files]
        return names, [[(t, False)] for t in texts]
    if sc.kind == "chunks":
        if ds.git is None:
            raise BuildError(f"slice {sc.id}: dataset {ds.id} has no git source")
        blobs = sources.read_git(ds.git)
        return list(blobs), [[(b.decode(), False)] for b in blobs.values()]
    if sc.kind == "pass-traces":
        rows = load_trace_rows(sources.read_file(ds.files[0], cache), cfg.traces.model)
        rows = [r for r in rows if r.passed][: sc.count]
        return (
            [f"{r.question_id}/s{r.sample}" for r in rows],
            [
                [
                    *generation_prompt(r.messages, cfg.traces.effort),
                    (r.reasoning, False),
                ]
                for r in rows
            ],
        )
    raise BuildError(f"slice {sc.id}: kind {sc.kind} has no flat documents")


Segment = tuple[list[Piece], bool]


def transcript_segments(msgs: Sequence[Mapping[str, str]]) -> list[Segment]:
    """Render a transcript as segments, marking the assistant replies (with their
    closing ``<|im_end|>``) as scored. Every boundary sits next to a special
    token, so tokenizing segments apart matches tokenizing the whole."""
    segs: list[Segment] = [(render_messages([], "high"), False)]
    for m in msgs:
        if m["role"] == "assistant":
            segs.append(
                ([(f"{IM_START}assistant\n{THINK_OPEN}{THINK_CLOSE}", True)], False)
            )
            segs.append(([(m["content"].strip(), False), (IM_END, True)], True))
            segs.append(([("\n", False)], False))
        else:
            segs.append((render_messages([m], "high")[1:], False))
    return segs


def transcript_docs(
    ds: sources.Dataset, cache: HashCache
) -> list[tuple[str, list[Segment]]]:
    if ds.tar is None:
        raise BuildError(f"dataset {ds.id} has no tar source")
    members = sources.read_tar(ds.tar, cache)
    return [
        (m.name, transcript_segments(transcript_messages(members[m.name])))
        for m in ds.tar.members
    ]


def transcript_messages(data: bytes) -> list[dict[str, str]]:
    iterations = [
        r
        for r in (json.loads(line) for line in data.decode().splitlines())
        if r.get("type") == "iteration"
    ]
    if not iterations:
        raise BuildError("transcript has no iterations")
    last = iterations[-1]
    messages = [{"role": m["role"], "content": m["content"]} for m in last["prompt"]]
    messages.append({"role": "assistant", "content": last["response"]})
    return messages


def add_slice(
    spec: Tier0Spec,
    sc: SliceConfig,
    names: Sequence[str],
    toks: Sequence[Sequence[int]],
) -> None:
    if sc.kind in ("perplexity-chunks", "chunks"):
        if sc.kind == "perplexity-chunks":
            flat = [t for d in toks for t in d]
            picked = [(0, flat[i * sc.ctx : (i + 1) * sc.ctx]) for i in range(sc.count)]
            picked = [(d, c) for d, c in picked if len(c) == sc.ctx]
        else:
            picked = chunk_round_robin(toks, sc.ctx, sc.count)
    else:
        picked = [(i, list(t[: sc.ctx])) for i, t in enumerate(toks)][: sc.count]
    if len(picked) < sc.count:
        spec.skipped.append(f"slice {sc.id}: {len(picked)} of {sc.count} sequences")
    for n, (doc, chunk) in enumerate(picked):
        if len(chunk) < sc.score_last + 1:
            spec.skipped.append(f"slice {sc.id}: {names[doc]} has {len(chunk)} tokens")
            continue
        end = len(chunk) - 1
        seq = TapSeq.span(
            chunk, end - sc.score_last, end, greedy=n < sc.greedy, ref=True
        )
        idx = spec.add(seq)
        spec.slices[idx] = SliceEntry(sc.id, n, names[doc], seq.greedy)


def scored_ranges(
    lengths: Sequence[int], scored: Sequence[bool], cut: int, limit: int
) -> tuple[Range, ...]:
    """Positions that predict the tokens of each scored segment, shifted left by
    ``cut`` dropped tokens, clipped to the window, and capped at the last
    ``limit`` positions."""
    ranges: list[Range] = []
    at = 0
    for n, flag in zip(lengths, scored, strict=True):
        if flag:
            b, e = max(at - 1 - cut, 0), at + n - 1 - cut
            if e > b:
                ranges.append((b, e))
        at += n
    kept: list[Range] = []
    for b, e in reversed(ranges):
        if limit <= 0:
            break
        kept.append((max(b, e - limit), e))
        limit -= kept[-1][1] - kept[-1][0]
    return tuple(reversed(kept))


def add_transcripts(
    spec: Tier0Spec,
    sc: SliceConfig,
    docs: Sequence[tuple[str, Sequence[Segment]]],
    tokenize: Tokenizer,
) -> None:
    """Score every assistant reply in the last ``ctx`` tokens of each transcript,
    capped at ``score_last`` positions, and run the greedy continuation from the
    point where the final reply starts. Positions predicting a user or tool turn
    are left out: after a reply ends, the model puts nearly all its mass on
    ``<|endoftext|>`` there."""
    docs = docs[: sc.count]
    all_toks = tokenize([p for _, segs in docs for p, _ in segs])
    at = 0
    for n, (name, segs) in enumerate(docs):
        toks, at = all_toks[at : at + len(segs)], at + len(segs)
        flat = [t for d in toks for t in d]
        tokens = flat[-sc.ctx :]
        cut = len(flat) - len(tokens)
        ranges = scored_ranges(
            [len(d) for d in toks], [f for _, f in segs], cut, sc.score_last
        )
        if not ranges:
            spec.skipped.append(f"slice {sc.id}: {name} has no scored reply")
            continue
        idx = spec.add(TapSeq(tuple(tokens), ranges, ref=True))
        spec.slices[idx] = SliceEntry(sc.id, n, name, False)
        if n < sc.greedy:
            head = sum(len(d) for d in toks[:-2])
            prefix = flat[:head][-(sc.ctx - spec.greedy_n) :]
            p = len(prefix) - 1
            idx = spec.add(TapSeq.span(prefix, p, p, greedy=True, ref=True))
            spec.slices[idx] = SliceEntry(sc.id, n, name, True)


def build_spec(
    cfg: Tier0Config, manifest: Manifest, cache: HashCache, tokenize: Tokenizer
) -> Tier0Spec:
    spec = Tier0Spec(greedy_n=cfg.greedy_tokens)
    watch = tokenize([[(w, True)] for w in cfg.watch])
    for w, ids in zip(cfg.watch, watch, strict=True):
        if len(ids) != 1:
            raise BuildError(f"watch token {w!r} is {len(ids)} tokens")
    spec.watch = [ids[0] for ids in watch]
    trace_ds = sources.dataset(manifest, cfg.traces.dataset)
    rows = load_trace_rows(
        sources.read_file(trace_ds.files[0], cache), cfg.traces.model
    )
    add_traces(spec, cfg, rows, tokenize)
    for sc in cfg.slices:
        ds = sources.dataset(manifest, sc.dataset)
        if sc.kind == "transcripts":
            add_transcripts(spec, sc, transcript_docs(ds, cache), tokenize)
        else:
            names, docs = slice_docs(sc, ds, cache, cfg)
            add_slice(spec, sc, names, tokenize(docs))
    return spec


def save_spec(spec: Tier0Spec, root: Path) -> Path:
    d = root / spec.sha256()[:16]
    d.mkdir(parents=True, exist_ok=True)
    (d / "spec.bin").write_bytes(spec.to_bytes())
    (d / "spec.json").write_text(json.dumps(spec.to_json(), indent=1))
    return d
