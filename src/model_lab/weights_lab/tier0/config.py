from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

import yaml

DEFAULT_CONFIG = Path(__file__).with_name("tier0.yaml")

SliceKind = Literal[
    "perplexity-chunks", "chunks", "pass-traces", "transcripts", "documents"
]
SLICE_KINDS: tuple[SliceKind, ...] = (
    "perplexity-chunks",
    "chunks",
    "pass-traces",
    "transcripts",
    "documents",
)


EXTRA_ARG_FLAGS = frozenset(
    {
        "-ngl",
        "--gpu-layers",
        "--n-gpu-layers",
        "-fa",
        "--flash-attn",
        "-ot",
        "--override-tensor",
        "-t",
        "--threads",
        "-tb",
        "--threads-batch",
        "--no-mmap",
        "--mlock",
        "-nkvo",
        "--no-kv-offload",
        "-ctk",
        "--cache-type-k",
        "-ctv",
        "--cache-type-v",
    }
)


def _is_number(a: str) -> bool:
    try:
        float(a)
    except ValueError:
        return False
    return True


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class TraceConfig:
    dataset: str
    model: str
    items: tuple[str, ...]
    effort: str
    rushing_ratio: float
    window: int
    decision_margin: float


@dataclass(frozen=True)
class SliceConfig:
    id: str
    dataset: str
    kind: SliceKind
    ctx: int
    count: int
    score_last: int
    greedy: int


@dataclass(frozen=True)
class Bf16Config:
    dataset: str
    slice: str


@dataclass(frozen=True)
class RunConfig:
    batch: int
    ubatch: int
    need_mib: int
    extra_args: tuple[str, ...]


@dataclass(frozen=True)
class Tier0Config:
    model: str
    traces: TraceConfig
    watch: tuple[str, ...]
    greedy_tokens: int
    slices: tuple[SliceConfig, ...]
    bf16: Bf16Config
    run: RunConfig

    def with_items(self, items: tuple[str, ...]) -> Tier0Config:
        if not items or len(set(items)) != len(items):
            raise ConfigError(f"--items: expected distinct item ids, got {items!r}")
        t = self.traces
        return Tier0Config(
            self.model,
            TraceConfig(
                t.dataset,
                t.model,
                items,
                t.effort,
                t.rushing_ratio,
                t.window,
                t.decision_margin,
            ),
            self.watch,
            self.greedy_tokens,
            self.slices,
            self.bf16,
            self.run,
        )

    def summary(self) -> dict[str, object]:
        return asdict(self)

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()

    def slice(self, slice_id: str) -> SliceConfig:
        for s in self.slices:
            if s.id == slice_id:
                return s
        raise KeyError(slice_id)


def _m(value: object, where: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{where}: expected a mapping")
    return cast(Mapping[str, object], value)


def _int(obj: Mapping[str, object], key: str, where: str, minimum: int = 1) -> int:
    v = obj.get(key)
    if not isinstance(v, int) or isinstance(v, bool) or v < minimum:
        raise ConfigError(f"{where}.{key}: expected an integer >= {minimum}")
    return v


def _float(obj: Mapping[str, object], key: str, where: str) -> float:
    v = obj.get(key)
    if not isinstance(v, int | float) or isinstance(v, bool) or v <= 0:
        raise ConfigError(f"{where}.{key}: expected a positive number")
    return float(v)


def _str(obj: Mapping[str, object], key: str, where: str) -> str:
    v = obj.get(key)
    if not isinstance(v, str) or not v:
        raise ConfigError(f"{where}.{key}: expected a string")
    return v


def _strs(value: object, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{where}: expected a non-empty list")
    return tuple(str(v) for v in value)


def parse_config(raw: object) -> Tier0Config:
    top = _m(raw, "config")
    t = _m(top.get("traces"), "traces")
    traces = TraceConfig(
        _str(t, "dataset", "traces"),
        _str(t, "model", "traces"),
        _strs(t.get("items"), "traces.items"),
        _str(t, "effort", "traces"),
        _float(t, "rushing_ratio", "traces"),
        _int(t, "window", "traces"),
        _float(t, "decision_margin", "traces"),
    )
    slices = []
    raw_slices = top.get("slices")
    if not isinstance(raw_slices, list) or not raw_slices:
        raise ConfigError("slices: expected a non-empty list")
    for i, rs in enumerate(raw_slices):
        s = _m(rs, f"slices[{i}]")
        kind = _str(s, "kind", f"slices[{i}]")
        if kind not in SLICE_KINDS:
            raise ConfigError(f"slices[{i}].kind: {kind!r} not in {SLICE_KINDS}")
        sc = SliceConfig(
            _str(s, "id", f"slices[{i}]"),
            _str(s, "dataset", f"slices[{i}]"),
            kind,
            _int(s, "ctx", f"slices[{i}]", 2),
            _int(s, "count", f"slices[{i}]"),
            _int(s, "score_last", f"slices[{i}]"),
            _int(s, "greedy", f"slices[{i}]", 0),
        )
        if sc.score_last > sc.ctx - 1 or sc.greedy > sc.count:
            raise ConfigError(f"slices[{i}]: score_last or greedy out of range")
        slices.append(sc)
    if len({s.id for s in slices}) != len(slices):
        raise ConfigError("slices: duplicate id")
    b = _m(top.get("bf16"), "bf16")
    r = _m(top.get("run"), "run")
    extra = r.get("extra_args", [])
    if not isinstance(extra, list) or not all(isinstance(a, str) for a in extra):
        raise ConfigError("run.extra_args: expected a list of strings")
    flags = [a for a in extra if a.startswith("-") and not _is_number(a)]
    if bad := sorted(set(flags) - EXTRA_ARG_FLAGS):
        raise ConfigError(
            f"run.extra_args: {', '.join(bad)} not allowed; the model files come "
            "only from the manifest and --shard"
        )
    cfg = Tier0Config(
        _str(top, "model", "config"),
        traces,
        _strs(top.get("watch"), "watch"),
        _int(top, "greedy_tokens", "config"),
        tuple(slices),
        Bf16Config(_str(b, "dataset", "bf16"), _str(b, "slice", "bf16")),
        RunConfig(
            _int(r, "batch", "run"),
            _int(r, "ubatch", "run"),
            _int(r, "need_mib", "run"),
            tuple(str(a) for a in extra),
        ),
    )
    cfg.slice(cfg.bf16.slice)
    return cfg


def load_config(path: Path = DEFAULT_CONFIG) -> Tier0Config:
    return parse_config(yaml.safe_load(path.read_text()))
