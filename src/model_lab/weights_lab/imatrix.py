"""A reasoning-domain imatrix from hcq8's own PASS traces (ADR-0009 §3 item 3).

`corpus` renders each passing trace through the model's own chat template, so the
text holds the special tokens llama-imatrix parses with `--parse-special`.
`command` builds the llama-imatrix run, and `check` reads its log for the experts
the corpus left with partial data or none.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.parser import Parser
from jinja2.runtime import Macro
from jinja2.sandbox import ImmutableSandboxedEnvironment
from numpy.typing import NDArray

from model_lab.weights_lab.edits import SCHEMA_VERSION, cost_record, price
from model_lab.weights_lab.gguf_io import _index
from model_lab.weights_lab.manifest import DEFAULT_MANIFEST, Model, load_manifest
from model_lab.weights_lab.profiles import BF16_KLD, PROFILES
from model_lab.weights_lab.requant import LLAMA_BIN, REPO, split_siblings
from model_lab.weights_lab.serve import SERVE_262K_SERVER

TRACES = Path.home() / "qwen4-bench" / "eval" / "lab" / "lcb-hard-traces.jsonl"
DEFAULT_OUT = REPO / ".models" / "weights-lab" / "imatrix"
DEFAULT_CTX = 4096
PARTIAL_RE = re.compile(r"entry '\s*(\S+)' has partial data \(([\d.]+)%\)")
NO_DATA_RE = re.compile(
    r"entry '\s*(\S+)' has no data - skipping|no data for tensor (\S+)"
)
DONE_RE = re.compile(r"^llama_perf_context_print:")
WRITE_FAILED_RE = re.compile(r"failed to (?:open file .* for )?write GGUF data")
STORED_RE = re.compile(r"storing only (\d+) out of (\d+) entries")
PLACEMENT = {
    "bf16": [*BF16_KLD.flags],
    "q4_k_s-hcq8": SERVE_262K_SERVER.placement_flags(),
}


class _Generation(Extension):
    """The `{% generation %}` block of Hugging Face chat templates, which marks the
    assistant's tokens for training masks and renders its body unchanged."""

    tags = {"generation"}

    def parse(self, parser: Parser) -> nodes.Node:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        call = self.call_method("_render")
        return nodes.CallBlock(call, [], [], body).set_lineno(lineno)

    def _render(self, caller: Macro) -> str:
        return str(caller())


def _raise(message: str) -> None:
    raise ValueError(f"chat template: {message}")


def _tojson(value: Any, indent: int | None = None) -> str:
    return json.dumps(value, ensure_ascii=False, indent=indent)


def chat_template(path: Path) -> str:
    """The chat template a GGUF file carries."""
    f = GGUFReader(path).fields.get("tokenizer.chat_template")
    if f is None:
        raise ValueError(f"{path} has no tokenizer.chat_template")
    return bytes(f.parts[f.data[0]]).decode()


def render(template: str, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> str:
    """Render messages the way the Hugging Face tokenizer does: trimmed blocks, a
    sandbox, and the template helpers it provides."""
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _Generation],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    return env.from_string(template).render(messages=list(messages), **kwargs)


@dataclass
class Corpus:
    text: str
    traces: list[dict[str, Any]] = field(default_factory=list)


def build_corpus(
    traces: Iterable[Mapping[str, Any]], template: str, model: str = "hcq8"
) -> Corpus:
    """Render every passing trace of model as one full conversation: the prompt,
    the reasoning and the answer, with the settings it was sampled under."""
    out = Corpus("")
    parts = []
    for t in traces:
        if t.get("model") != model or t.get("passed") is not True:
            continue
        reasoning, content = t.get("reasoning"), t.get("content")
        if not isinstance(reasoning, str) or not isinstance(content, str):
            raise ValueError(
                f"{t.get('question_id')}: a trace needs reasoning and content"
            )
        reply = {
            "role": "assistant",
            "reasoning_content": reasoning,
            "content": content,
        }
        kwargs = dict(t.get("settings", {}).get("chat_template_kwargs", {}))
        parts.append(
            render(
                template, [*t["messages"], reply], add_generation_prompt=False, **kwargs
            )
        )
        out.traces.append(
            {
                k: t.get(k)
                for k in ("question_id", "sample", "seed", "completion_tokens")
            }
        )
    if not parts:
        raise ValueError(f"no passing {model} traces")
    out.text = "".join(parts)
    return out


def imatrix_command(
    model: Model,
    corpus: Path,
    out: Path,
    *,
    binary: Path = LLAMA_BIN / "llama-imatrix",
    ctx: int = DEFAULT_CTX,
    nextn: bool = False,
) -> list[str]:
    """llama-imatrix over the corpus with special tokens parsed, placed the way the
    model is placed for its own runs on this card."""
    first, shards = split_siblings(list(model.load))
    cmd = [str(binary), "-m", str(first)]
    if shards:
        cmd += ["--shard", ",".join(str(p) for p in shards)]
    cmd += ["-f", str(corpus), "-o", str(out), "--parse-special", "-c", str(ctx)]
    cmd += PLACEMENT.get(model.id, [])
    if nextn:
        if not any(".nextn." in t.name for t in _index(first, str(first))):
            raise ValueError(
                f"llama-imatrix looks for NextN tensors only in {first.name}, "
                "which has none, so --nextn would collect nothing"
            )
        cmd.append("--nextn")
    return cmd


def unit_command(name: str, cmd: Sequence[str], log: Path, need_mib: int) -> list[str]:
    """The imatrix run as a transient unit queued in the GPU lane, logging to log."""
    inner = (
        f"{{ gpu-policy run --need {need_mib} --wait -- {shlex.join(cmd)} "
        f"|| {{ s=$?; echo FAILED; exit $s; }}; }} >> {shlex.quote(str(log))} 2>&1"
    )
    return [
        "systemd-run",
        "--user",
        f"--unit=wl-imatrix-{name}",
        "-p",
        "LimitNOFILE=1048576",
        f"--working-directory={REPO}",
        "bash",
        "-c",
        inner,
    ]


@dataclass(frozen=True)
class Coverage:
    partial: dict[str, float]
    no_data: list[str]
    stored: tuple[int, int] | None
    finished: bool
    failed: bool

    def summary(self) -> str:
        if self.failed or not self.finished:
            return "the run did not finish: " + (
                "it FAILED" if self.failed else "no final save in the log"
            )
        lines = [
            f"{len(self.partial)} entries with partial data, "
            f"{len(self.no_data)} with none"
        ]
        if self.stored:
            lines.append(f"stored {self.stored[0]} of {self.stored[1]} entries")
        for name, pct in sorted(self.partial.items(), key=lambda kv: kv[1]):
            lines.append(f"  {pct:6.2f}%  {name}")
        lines += [f"  no data  {name}" for name in self.no_data]
        return "\n".join(lines)


def coverage(log: str, imatrix: Path | None = None) -> Coverage:
    """The experts the corpus never routed to: they leave their tensor's entry
    partial, and llama-quantize then has no importance data for them.

    The partial entries come from the per-expert counts in the final imatrix,
    which also shows the final save succeeded; without it the run counts as
    unfinished. The log names the entries with no data at all, which the imatrix
    leaves out; each save warns again, so only the last save's warnings count."""
    partial: dict[str, float] = {}
    no_data: list[str] = []
    stored = None
    finished = failed = False
    for line in log.splitlines():
        pct: float | None = None
        if m := PARTIAL_RE.search(line):
            name, pct = m.group(1), float(m.group(2))
        elif m := NO_DATA_RE.search(line):
            name = m.group(1) or m.group(2)
        else:
            if m := STORED_RE.search(line):
                stored = (int(m.group(1)), int(m.group(2)))
            finished |= DONE_RE.match(line) is not None
            failed |= line.strip() == "FAILED" or bool(WRITE_FAILED_RE.search(line))
            continue
        if name in partial or name in no_data:
            partial, no_data, stored = {}, [], None
        if pct is None:
            no_data.append(name)
        else:
            partial[name] = pct
    if imatrix is None:
        return Coverage(partial, no_data, stored, False, failed)
    try:
        counts = _counts(imatrix)
    except (OSError, ValueError):
        return Coverage(partial, no_data, stored, False, failed)
    partial = {
        name: 100.0 * float((c != 0).mean())
        for name, c in counts.items()
        if c.size > 1 and (c == 0).any()
    }
    no_data = [n for n in no_data if n not in counts]
    return Coverage(partial, no_data, stored, finished, failed)


def _counts(path: Path) -> dict[str, NDArray[np.float32]]:
    reader = GGUFReader(path)
    kind = reader.fields.get("general.type")
    if kind is None or bytes(kind.parts[kind.data[0]]) != b"imatrix":
        raise ValueError(f"{path} is not an imatrix")
    if "imatrix.chunk_count" not in reader.fields:
        raise ValueError(f"{path} records no chunks")
    by_name = {t.name: t for t in reader.tensors}
    counts = {}
    for name, t in by_name.items():
        if not name.endswith(".counts"):
            continue
        base = name.removesuffix(".counts")
        sums = by_name.get(f"{base}.in_sum2")
        f32 = GGMLQuantizationType.F32
        if sums is None or (t.tensor_type, sums.tensor_type) != (f32, f32):
            raise ValueError(f"{path} has no F32 sums and counts for {base}")
        c = np.asarray(t.data, np.float32).reshape(-1)
        if c.size == 0 or int(sums.n_elements) % c.size:
            raise ValueError(f"{path} has sums that do not fit the counts of {base}")
        counts[base] = c
    if not counts:
        raise ValueError(f"{path} holds no counts")
    return counts


def _write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(text)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.imatrix")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="render the corpus and print the imatrix run")
    p.add_argument("--name", required=True)
    p.add_argument("--traces", type=Path, default=TRACES)
    p.add_argument("--trace-model", default="hcq8")
    p.add_argument("--template-from", default="q4_k_s-hcq8")
    p.add_argument("--model", default="bf16", choices=sorted(PLACEMENT))
    p.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    p.add_argument("--nextn", action="store_true")
    p.add_argument("--profile", default="serve-262k", choices=sorted(PROFILES))
    p.add_argument(
        "--need", type=int, default=30000, help="MiB the lane must have free"
    )
    p.add_argument("--binary", type=Path, default=LLAMA_BIN / "llama-imatrix")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    c = sub.add_parser("check", help="summarize a finished run's expert coverage")
    c.add_argument("log", type=Path)
    c.add_argument("imatrix", type=Path)
    args = parser.parse_args(argv)
    if args.cmd == "check":
        cov = coverage(args.log.read_text(errors="replace"), args.imatrix)
        print(cov.summary())
        return 0 if cov.finished and not cov.failed else 1
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", args.name):
        parser.error("--name takes lower-case letters, digits, '.', '_' and '-'")
    manifest = load_manifest(args.manifest)
    template = chat_template(manifest.model(args.template_from).load[0])
    trace_bytes = args.traces.read_bytes()
    rows = [json.loads(line) for line in trace_bytes.decode().splitlines() if line]
    corpus = build_corpus(rows, template, args.trace_model)
    run = args.out_dir / args.name
    text_path = run / "corpus.txt"
    out = run / "imatrix.gguf"
    try:
        cmd = imatrix_command(
            manifest.model(args.model),
            text_path,
            out,
            binary=args.binary,
            ctx=args.ctx,
            nextn=args.nextn,
        )
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    served = manifest.model(args.template_from)
    profile = PROFILES[args.profile]
    totals, _ = price(list(served.load), profile, {})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run.mkdir(mode=0o700)
    _write_private(text_path, corpus.text)
    log = REPO / "logs" / f"wl-imatrix-{args.name}.log"
    unit = unit_command(args.name, cmd, log, args.need)
    meta = {
        "schema_version": SCHEMA_VERSION,
        "kind": "imatrix",
        "generator": "model_lab.weights_lab.imatrix",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "profile": profile.name,
        "served": served.id,
        "cost": cost_record(profile, totals, totals),
        "imatrix": str(out),
        "traces": {"path": str(args.traces), "sha256": _sha(trace_bytes)},
        "trace_model": args.trace_model,
        "template_from": args.template_from,
        "template_sha256": _sha(template.encode()),
        "corpus_sha256": _sha(corpus.text.encode()),
        "included": corpus.traces,
        "command": cmd,
        "unit": unit,
        "log": str(log),
    }
    _write_private(run / "corpus.json", json.dumps(meta, indent=1) + "\n")
    print(
        f"{len(corpus.traces)} passing {args.trace_model} traces, "
        f"{len(corpus.text):,} characters, in {text_path}"
    )
    print("command: " + shlex.join(cmd))
    print("run it in the GPU lane: " + shlex.join(unit))
    if not args.nextn:
        print(
            "no --nextn: the MTP block gets no imatrix data; serve-262k never loads it"
        )
    print(f"then: python -m model_lab.weights_lab.imatrix check {log} {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
