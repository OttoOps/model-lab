from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType

from model_lab.weights_lab.layout import n_bytes
from model_lab.weights_lab.manifest import DEFAULT_MANIFEST, load_manifest
from model_lab.weights_lab.profiles import FFN_EXPS_REGEX, PROFILES, Device, Profile

SCHEMA_VERSION = 1
DEFAULT_OUT_DIR = (
    Path(__file__).resolve().parents[3] / "docs" / "weights-lab" / "bytemaps"
)

Placement = Literal["GPU", "CPU", "not-loaded"]
LayerClass = Literal["input", "repeating", "output"]
ReadRule = Literal["full", "routed-expert", "row-gather", "not-loaded"]
GroupKey = Literal["component", "ggml_type"]

SUPPORTED_ARCHITECTURES = ("qwen4exp",)
INPUT_TENSORS = ("token_embd", "per_layer_token_embd", "pos_embd", "token_types")
LAYER_RE = re.compile(r"^blk\.(\d+)\.")
ROUTED_RE = re.compile(FFN_EXPS_REGEX)

ASSUMPTIONS = (
    "Bytes read per token are for one decoded token at batch size 1: every weight a "
    "token touches "
    "is read once. KV cache, recurrent state and activations are not counted.",
    "Routed expert tensors (ffn_{gate,up,down}_exps) count "
    "expert_used_count/expert_count of their bytes "
    "(8/256 here). Experts of a speculative batch can differ per token, so a drafted "
    "batch reads more.",
    "Shared expert tensors (*_shexp), routers (ffn_gate_inp) and every other weight "
    "count in full.",
    "token_embd is a row gather: one row of n_embd values per token.",
    "per_layer_token_embd (the engram n-gram table) is a row gather of (ple.ngram_size "
    "- 1) x "
    "ple.heads_per_ngram rows per token, once per token whatever ple.layers holds "
    "(qwen4exp.cpp build_inp_ple).",
    "The MTP block (layers at or above block_count - nextn_predict_layers) is not "
    "loaded unless the "
    "profile loads MTP (llama_model_base::nextn_flags adds TENSOR_SKIP), so it holds "
    "no memory and "
    "reads no bytes.",
    "GPU- and CPU-resident bytes are the bytes assigned to each device's buffers. How "
    "much of the CPU "
    "share sits in host RAM depends on the run's --load-mode and --lazy-mode "
    "(serve-262k: mmap with "
    "--lazy-mode off; bf16-kld: the defaults), which the byte map does not model.",
    "Placement follows llama_model_loader: the first --override-tensor regex that "
    "matches wins; "
    "otherwise the input layer stays on the CPU and layer il is on the GPU when "
    "il >= max(n_layer_all + 1 - n_gpu_layers, 0), the output layer counting as il = "
    "n_layer_all.",
)


@dataclass(frozen=True)
class ModelShape:
    architecture: str
    n_layer_all: int
    n_layer_nextn: int
    expert_count: int
    expert_used_count: int
    ple_rows_per_token: int

    @property
    def first_mtp_layer(self) -> int:
        return self.n_layer_all - self.n_layer_nextn


@dataclass(frozen=True)
class TensorRecord:
    name: str
    file: str
    ggml_type: str
    shape: tuple[int, ...]
    data_offset: int
    n_bytes: int
    layer: int | None
    layer_class: LayerClass
    component: str
    placement: Placement
    read_rule: ReadRule
    bytes_per_token: int


@dataclass(frozen=True)
class SourceFile:
    path: str
    size: int
    n_tensors: int


@dataclass(frozen=True)
class RawTensor:
    name: str
    file: str
    ggml_type: str
    shape: tuple[int, ...]
    data_offset: int
    n_bytes: int


@dataclass(frozen=True)
class GroupTotals:
    name: str
    tensors: int
    bytes: int
    gpu_bytes: int
    cpu_bytes: int
    not_loaded_bytes: int
    gpu_bytes_per_token: int
    cpu_bytes_per_token: int

    @classmethod
    def of(cls, name: str, records: Sequence[TensorRecord]) -> GroupTotals:
        return cls(
            name=name,
            tensors=len(records),
            bytes=sum(r.n_bytes for r in records),
            gpu_bytes=_sum(records, "n_bytes", placement="GPU"),
            cpu_bytes=_sum(records, "n_bytes", placement="CPU"),
            not_loaded_bytes=_sum(records, "n_bytes", placement="not-loaded"),
            gpu_bytes_per_token=_sum(records, "bytes_per_token", placement="GPU"),
            cpu_bytes_per_token=_sum(records, "bytes_per_token", placement="CPU"),
        )


@dataclass(frozen=True)
class ByteMap:
    model: str
    profile: Profile
    shape: ModelShape
    files: tuple[SourceFile, ...]
    tensors: tuple[TensorRecord, ...]

    def totals(self) -> dict[str, int]:
        t = self.tensors
        return {
            "file_bytes": sum(f.size for f in self.files),
            "tensor_bytes": sum(r.n_bytes for r in t),
            "gpu_resident_bytes": _sum(t, "n_bytes", placement="GPU"),
            "cpu_resident_bytes": _sum(t, "n_bytes", placement="CPU"),
            "not_loaded_bytes": _sum(t, "n_bytes", placement="not-loaded"),
            "bytes_per_token": sum(r.bytes_per_token for r in t),
            "gpu_bytes_per_token": _sum(t, "bytes_per_token", placement="GPU"),
            "cpu_bytes_per_token": _sum(t, "bytes_per_token", placement="CPU"),
        }

    def retyped(
        self,
        types: Mapping[str, str],
        offsets: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> ByteMap:
        """The byte map with some tensors in other ggml types, at new data offsets
        and with new file sizes when given, priced by the same rules."""
        missing = set(types) - {r.name for r in self.tensors}
        if missing:
            raise ValueError(f"no tensor {sorted(missing)[0]}")
        offsets = offsets or {}
        records = []
        for r in self.tensors:
            ggml_type = types.get(r.name, r.ggml_type)
            raw = RawTensor(
                name=r.name,
                file=r.file,
                ggml_type=ggml_type,
                shape=r.shape,
                data_offset=offsets.get(r.name, r.data_offset),
                n_bytes=n_bytes(r.shape, GGMLQuantizationType[ggml_type]),
            )
            records.append(classify(raw, self.profile, self.shape))
        files = tuple(
            replace(f, size=(sizes or {}).get(f.path, f.size)) for f in self.files
        )
        return replace(self, files=files, tensors=tuple(records))

    def breakdown(self, key: GroupKey) -> list[GroupTotals]:
        groups: dict[str, list[TensorRecord]] = defaultdict(list)
        for r in self.tensors:
            groups[getattr(r, key)].append(r)
        totals = [GroupTotals.of(name, records) for name, records in groups.items()]
        return sorted(totals, key=lambda g: (-g.bytes, g.name))

    def to_json(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA_VERSION,
            "generator": {
                "module": "model_lab.weights_lab.bytemap",
                "gguf": version("gguf"),
            },
            "model": self.model,
            "profile": self.profile.as_dict(),
            "model_shape": asdict(self.shape),
            "assumptions": list(ASSUMPTIONS),
            "files": [asdict(f) for f in self.files],
            "totals": self.totals(),
            "by_component": [asdict(g) for g in self.breakdown("component")],
            "by_ggml_type": [asdict(g) for g in self.breakdown("ggml_type")],
            "tensors": [{**asdict(r), "shape": list(r.shape)} for r in self.tensors],
        }


def _sum(records: Iterable[TensorRecord], attr: str, placement: Placement) -> int:
    return sum(int(getattr(r, attr)) for r in records if r.placement == placement)


def _field(reader: GGUFReader, key: str) -> object | None:
    f = reader.fields.get(key)
    return None if f is None else f.contents()


def _int_field(reader: GGUFReader, key: str, default: int | None = None) -> int:
    value = _field(reader, key)
    if value is None:
        if default is None:
            raise ValueError(f"missing metadata {key}")
        return default
    if not isinstance(value, int):
        raise ValueError(f"metadata {key} is not an integer")
    return value


def read_shape(reader: GGUFReader) -> ModelShape:
    arch = _field(reader, "general.architecture")
    if not isinstance(arch, str):
        raise ValueError("the first file has no general.architecture")
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"architecture {arch!r} is not modelled; supported: "
            f"{', '.join(SUPPORTED_ARCHITECTURES)}"
        )
    ngram = _int_field(reader, f"{arch}.ple.ngram_size", 0)
    heads = _int_field(reader, f"{arch}.ple.heads_per_ngram", 0)
    return ModelShape(
        architecture=arch,
        n_layer_all=_int_field(reader, f"{arch}.block_count"),
        n_layer_nextn=_int_field(reader, f"{arch}.nextn_predict_layers", 0),
        expert_count=_int_field(reader, f"{arch}.expert_count", 0),
        expert_used_count=_int_field(reader, f"{arch}.expert_used_count", 0),
        ple_rows_per_token=max(ngram - 1, 0) * heads,
    )


def read_tensors(reader: GGUFReader, file_label: str) -> list[RawTensor]:
    return [
        RawTensor(
            name=t.name,
            file=file_label,
            ggml_type=t.tensor_type.name,
            shape=tuple(int(d) for d in t.shape),
            data_offset=int(t.data_offset),
            n_bytes=int(t.n_bytes),
        )
        for t in reader.tensors
    ]


def layer_of(name: str) -> int | None:
    m = LAYER_RE.match(name)
    return int(m.group(1)) if m else None


def layer_class(name: str) -> LayerClass:
    if LAYER_RE.match(name):
        return "repeating"
    if name.split(".", 1)[0] in INPUT_TENSORS:
        return "input"
    return "output"


def component(name: str, shape: ModelShape) -> str:
    layer = layer_of(name)
    base = name.split(".", 1)[0]
    if layer is None:
        return {
            "token_embd": "token_embedding",
            "per_layer_token_embd": "engram_table",
            "output": "output_head",
        }.get(
            base, "output_hyper_connection" if base.startswith("output_hc") else "other"
        )
    if shape.n_layer_nextn and layer >= shape.first_mtp_layer:
        return "mtp_block"
    rest = name[len(f"blk.{layer}.") :]
    if ROUTED_RE.search(name):
        return "routed_experts"
    if "_shexp" in rest:
        return "shared_expert"
    if rest.startswith("ffn_gate_inp"):
        return "router"
    if rest.startswith("ffn_"):
        return "dense_ffn"
    if rest.startswith("attn_qkv_gate"):
        return "linear_attention"
    if rest.startswith(("attn_", "indexer.")):
        return "attention"
    if rest.startswith("ssm_"):
        return "linear_attention"
    if rest.startswith("hc_"):
        return "hyper_connection"
    if rest.startswith("ple_"):
        return "ple_mixer"
    return "other"


def place(
    name: str, cls: LayerClass, layer: int | None, profile: Profile, shape: ModelShape
) -> Device:
    for override in profile.overrides:
        if re.search(override.pattern, name):
            return override.device
    if cls == "input":
        return "CPU"
    il = layer if cls == "repeating" and layer is not None else shape.n_layer_all
    i_gpu_start = max(shape.n_layer_all + 1 - profile.n_gpu_layers, 0)
    act_gpu_layers = min(profile.n_gpu_layers, shape.n_layer_all + 1)
    return "GPU" if il >= i_gpu_start and il - i_gpu_start < act_gpu_layers else "CPU"


def per_token(raw: RawTensor, shape: ModelShape) -> tuple[ReadRule, int]:
    if ROUTED_RE.search(raw.name):
        n_expert = raw.shape[-1]
        if n_expert != shape.expert_count or raw.n_bytes % n_expert:
            raise ValueError(
                f"{raw.name}: {n_expert} experts in shape, {shape.expert_count} in "
                f"metadata"
            )
        return "routed-expert", raw.n_bytes // n_expert * shape.expert_used_count
    base = raw.name.split(".", 1)[0]
    if raw.name.endswith(".weight") and base in ("token_embd", "per_layer_token_embd"):
        rows_per_token = 1 if base == "token_embd" else shape.ple_rows_per_token
        if rows_per_token <= 0:
            raise ValueError(
                f"{raw.name}: no ple.ngram_size/ple.heads_per_ngram metadata for the "
                f"gather"
            )
        n_rows = raw.shape[1]
        if len(raw.shape) != 2 or raw.n_bytes % n_rows:
            raise ValueError(f"{raw.name}: not a 2D row table")
        return "row-gather", raw.n_bytes // n_rows * rows_per_token
    return "full", raw.n_bytes


def classify(raw: RawTensor, profile: Profile, shape: ModelShape) -> TensorRecord:
    layer = layer_of(raw.name)
    cls = layer_class(raw.name)
    skipped = (
        layer is not None
        and shape.n_layer_nextn > 0
        and layer >= shape.first_mtp_layer
        and not profile.load_mtp
    )
    placement: Placement
    rule: ReadRule
    if skipped:
        placement, rule, bpt = "not-loaded", "not-loaded", 0
    else:
        placement = place(raw.name, cls, layer, profile, shape)
        rule, bpt = per_token(raw, shape)
    return TensorRecord(
        name=raw.name,
        file=raw.file,
        ggml_type=raw.ggml_type,
        shape=raw.shape,
        data_offset=raw.data_offset,
        n_bytes=raw.n_bytes,
        layer=layer,
        layer_class=cls,
        component=component(raw.name, shape),
        placement=placement,
        read_rule=rule,
        bytes_per_token=bpt,
    )


def _is_ple_only(reader: GGUFReader) -> bool:
    return (
        len(reader.tensors) == 1
        and reader.tensors[0].name == "per_layer_token_embd.weight"
    )


def _check_split_numbering(
    paths: Sequence[Path], readers: Sequence[GGUFReader]
) -> None:
    if _int_field(readers[0], "split.count", 1) <= 1:
        return
    for i, (path, reader) in enumerate(zip(paths, readers, strict=True)):
        if i > 0 and _is_ple_only(reader):
            continue
        number = _int_field(reader, "split.no", -1)
        if number != i:
            raise ValueError(f"{path} has split.no {number}, expected {i}")


def build_bytemap(
    paths: Sequence[Path], profile: Profile, model: str | None = None
) -> ByteMap:
    if not paths:
        raise ValueError("no GGUF files given")
    readers = [GGUFReader(p) for p in paths]
    shape = read_shape(readers[0])
    if (
        _int_field(readers[0], "split.count", 1) > 1
        and _field(readers[0], "split.tensors.count") is None
    ):
        raise ValueError(f"{paths[0]} is split but has no split.tensors.count")
    _check_split_numbering(paths, readers)
    declared = _int_field(
        readers[0], "split.tensors.count", sum(len(r.tensors) for r in readers)
    )
    raws: list[RawTensor] = []
    files: list[SourceFile] = []
    seen: set[str] = set()
    for path, reader in zip(paths, readers, strict=True):
        tensors = read_tensors(reader, str(path))
        for t in tensors:
            if t.name in seen:
                raise ValueError(f"{t.name} appears in more than one file")
            seen.add(t.name)
        raws.extend(tensors)
        files.append(SourceFile(str(path), path.stat().st_size, len(tensors)))
    if len(raws) != declared:
        raise ValueError(
            f"{len(raws)} tensors in the given files, the first shard declares "
            f"{declared}: a shard is missing"
        )
    if "output.weight" not in seen:
        raise ValueError("no output.weight: tied embeddings are not modelled")
    return ByteMap(
        model=model or paths[0].name,
        profile=profile,
        shape=shape,
        files=tuple(files),
        tensors=tuple(classify(r, profile, shape) for r in raws),
    )


def _gib(n: int) -> str:
    return f"{n / 2**30:,.2f} GiB"


def _per_token(n: int) -> str:
    for unit, scale in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if n >= scale:
            return f"{n / scale:,.2f} {unit}"
    return f"{n} B"


def _table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(r) + " |" for r in rows)
    return lines


def to_markdown(bm: ByteMap) -> str:
    t = bm.totals()
    s = bm.shape
    lines = [
        f"# Byte map: {bm.model}, profile {bm.profile.name}",
        "",
        "Generated by `python -m model_lab.weights_lab.bytemap`; do not edit by hand.",
        "",
        f"- Architecture `{s.architecture}`: {s.n_layer_all} blocks ({s.n_layer_nextn} "
        f"MTP), "
        f"{s.expert_used_count} of {s.expert_count} routed experts per token, "
        f"{s.ple_rows_per_token} engram rows per token.",
        f"- Profile source: {bm.profile.source}",
        f"- Profile flags: `{' '.join(bm.profile.flags)}`",
        "",
        "## Files",
        "",
        *_table(
            ["file", "bytes", "tensors"],
            ([f"`{f.path}`", f"{f.size:,}", str(f.n_tensors)] for f in bm.files),
        ),
        "",
        "## Totals",
        "",
        *_table(
            ["quantity", "bytes", "size"],
            [
                ["file bytes", f"{t['file_bytes']:,}", _gib(t["file_bytes"])],
                ["tensor bytes", f"{t['tensor_bytes']:,}", _gib(t["tensor_bytes"])],
                [
                    "GPU-resident bytes",
                    f"{t['gpu_resident_bytes']:,}",
                    _gib(t["gpu_resident_bytes"]),
                ],
                [
                    "CPU-resident bytes",
                    f"{t['cpu_resident_bytes']:,}",
                    _gib(t["cpu_resident_bytes"]),
                ],
                [
                    "not loaded (MTP)",
                    f"{t['not_loaded_bytes']:,}",
                    _gib(t["not_loaded_bytes"]),
                ],
                [
                    "bytes read per token",
                    f"{t['bytes_per_token']:,}",
                    _per_token(t["bytes_per_token"]),
                ],
                [
                    "  of which GPU",
                    f"{t['gpu_bytes_per_token']:,}",
                    _per_token(t["gpu_bytes_per_token"]),
                ],
                [
                    "  of which CPU",
                    f"{t['cpu_bytes_per_token']:,}",
                    _per_token(t["cpu_bytes_per_token"]),
                ],
            ],
        ),
    ]
    sections: tuple[tuple[GroupKey, str], ...] = (
        ("component", "By component"),
        ("ggml_type", "By ggml type"),
    )
    for key, title in sections:
        lines += [
            "",
            f"## {title}",
            "",
            *_table(
                [
                    key,
                    "tensors",
                    "GPU",
                    "CPU",
                    "not loaded",
                    "GPU read/token",
                    "CPU read/token",
                ],
                (
                    [
                        g.name,
                        str(g.tensors),
                        _gib(g.gpu_bytes),
                        _gib(g.cpu_bytes),
                        _gib(g.not_loaded_bytes),
                        _per_token(g.gpu_bytes_per_token),
                        _per_token(g.cpu_bytes_per_token),
                    ]
                    for g in bm.breakdown(key)
                ),
            ),
        ]
    lines += ["", "## Assumptions", "", *(f"- {a}" for a in ASSUMPTIONS), ""]
    return "\n".join(lines)


def render(bm: ByteMap) -> tuple[str, str]:
    return json.dumps(bm.to_json(), indent=1) + "\n", to_markdown(bm)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m model_lab.weights_lab.bytemap",
        description="Per-tensor byte map of a GGUF model under a serving profile.",
    )
    parser.add_argument(
        "gguf",
        nargs="*",
        type=Path,
        help="GGUF files loaded together, first shard first",
    )
    parser.add_argument(
        "--model", help="a model id from the manifest, in place of GGUF paths"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="serve-262k")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--name", help="output basename (default <model>.<profile>)")
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare with the files in --out-dir, write nothing",
    )
    args = parser.parse_args(argv)

    if bool(args.gguf) == bool(args.model):
        parser.error("give either GGUF paths or --model")
    if args.model:
        paths = [
            f.path for f in load_manifest(args.manifest).model(args.model).load_files()
        ]
        label = args.model
    else:
        paths = list(args.gguf)
        label = paths[0].name
    bm = build_bytemap(paths, PROFILES[args.profile], label)
    name = args.name or f"{label}.{args.profile}"
    outputs = dict(zip((f"{name}.json", f"{name}.md"), render(bm), strict=True))

    if args.check:
        stale = [
            n
            for n, text in outputs.items()
            if not (args.out_dir / n).exists() or (args.out_dir / n).read_text() != text
        ]
        for n in stale:
            print(f"differs: {args.out_dir / n}", file=sys.stderr)
        if not stale:
            print(f"reproduced: {', '.join(str(args.out_dir / n) for n in outputs)}")
        return 1 if stale else 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for n, text in outputs.items():
        (args.out_dir / n).write_text(text)
        print(args.out_dir / n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
