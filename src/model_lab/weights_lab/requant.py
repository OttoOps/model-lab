"""Plans to requantize hcq8 tensors from local BF16 with llama-quantize.

A plan names a type for every tensor of the source, writes them as an anchored
`--tensor-type-file`, and prices the hcq8 working copy with its targets grafted in,
from the file headers alone, before llama-quantize runs. `Editor.requant` then
grafts the targets from the file the command writes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType, GGUFValueType

from model_lab.weights_lab.edits import ENGRAM, FROZEN_RE, cost_record, price
from model_lab.weights_lab.gguf_io import DEFAULT_JOBS, _index
from model_lab.weights_lab.layout import Layout, n_bytes
from model_lab.weights_lab.manifest import DEFAULT_MANIFEST, Model, load_manifest
from model_lab.weights_lab.profiles import PROFILES, Profile

PLAN_SCHEMA = 1
REPO = Path(__file__).resolve().parents[3]
LLAMA_BIN = (
    Path.home() / ".cache" / "weights-lab" / "llama.cpp-8e0ada4d3" / "build" / "bin"
)
DEFAULT_OUT = REPO / ".models" / "weights-lab" / "requant"
DEFAULT_FTYPE = "Q4_K_S"
MAX_BUFFER_MIB = 2048
FLOATS = {"F32", "F16", "BF16"}
SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
WRITES = frozenset(
    [
        "F32",
        "F16",
        "BF16",
        "Q1_0",
        "Q2_0",
        "Q4_0",
        "Q4_1",
        "Q5_0",
        "Q5_1",
        "Q8_0",
        "MXFP4",
        "Q2_K",
        "Q3_K",
        "Q4_K",
        "Q5_K",
        "Q6_K",
        "TQ1_0",
        "TQ2_0",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ1_S",
        "IQ1_M",
        "IQ4_NL",
        "IQ4_XS",
    ]
)
NEEDS_IMATRIX = frozenset({"IQ3_XXS", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ1_M", "IQ1_S"})
KERNEL_NEEDS_IMATRIX = frozenset({"IQ2_XXS", "IQ2_XS", "IQ1_S"})
OWN_SCALES = frozenset({"token_embd.weight", "output.weight"})
UNIT_CAPS = ("-p", "LimitNOFILE=1048576", "-p", "CPUQuota=400%", "-p", "MemoryMax=8G")


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class Change:
    pattern: str
    qtype: str

    @classmethod
    def parse(cls, text: str) -> Change:
        pattern, sep, qtype = text.rpartition("=")
        if not sep or not pattern:
            raise PlanError(f"{text!r} is not REGEX=TYPE")
        try:
            name = GGMLQuantizationType[qtype.upper()].name
        except KeyError:
            raise PlanError(f"{qtype!r} is not a ggml type") from None
        if name not in WRITES:
            raise PlanError(f"llama-quantize cannot write {name}")
        re.compile(pattern)
        return cls(pattern, name)


def split_siblings(paths: Sequence[Path]) -> tuple[Path, list[Path]]:
    """The first file and the files llama.cpp does not find from it on its own,
    which go to --shard."""
    first, *rest = paths
    m = SPLIT_RE.match(first.name)
    out = []
    for p in rest:
        s = SPLIT_RE.match(p.name)
        sibling = (
            m is not None
            and s is not None
            and p.parent == first.parent
            and (s.group(1), s.group(3)) == (m.group(1), m.group(3))
        )
        if not sibling:
            out.append(p)
    return first, out


def _split_files(first: Path) -> list[Path]:
    """The files llama.cpp loads from first: itself, or the splits its
    `split.count` names."""
    count = _split_field(first, "split.count") or 1
    if count == 1:
        return [first]
    if _split_field(first, "split.no") != 0:
        raise PlanError(f"{first.name} is not the first split")
    m = SPLIT_RE.match(first.name)
    if m is None:
        raise PlanError(f"{first.name} declares {count} splits but is not named as one")
    files = [
        first.with_name(f"{m.group(1)}-{i:05d}-of-{count:05d}.gguf")
        for i in range(1, count + 1)
    ]
    n_tensors = 0
    for i, p in enumerate(files):
        if not p.exists():
            continue
        if _split_field(p, "split.no") != i:
            raise PlanError(f"{p.name} is not split {i + 1} of {count}")
        n_tensors += len(GGUFReader(p).tensors)
    declared = _split_field(first, "split.tensors.count")
    if declared is not None and declared != n_tensors:
        raise PlanError(
            f"{first.name} declares {declared} tensors; its splits hold {n_tensors}"
        )
    return files


def _split_field(path: Path, key: str) -> int | None:
    """A split key as the loader reads it: u16, but the tensor count is i32."""
    field = GGUFReader(path).fields.get(key)
    if field is None:
        return None
    want = GGUFValueType.INT32 if key == "split.tensors.count" else GGUFValueType.UINT16
    if field.types != [want]:
        raise PlanError(f"{path.name} stores {key} as {field.types}, not {want.name}")
    return int(field.parts[field.data[0]][0])


def _pins(model: Model) -> list[dict[str, Any]]:
    return [
        {"path": str(f.path), "sha256": f.sha256, "size": f.size}
        for f in model.load_files()
    ]


def _types(paths: Sequence[Path]) -> dict[str, tuple[str, tuple[int, ...]]]:
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for p in paths:
        for t in _index(p, str(p)):
            shape = list(t.shape)
            while len(shape) > 1 and shape[-1] == 1:
                shape.pop()
            out[t.name] = (t.ggml_type, tuple(shape))
    return out


def build_plan(
    base: Model,
    source: Model,
    changes: Sequence[Change],
    *,
    whole: bool = False,
    profile: Profile = PROFILES["serve-262k"],
    imatrix: Path | None = None,
    out_dir: Path,
    name: str,
    binary: Path = LLAMA_BIN / "llama-quantize",
    threads: int = DEFAULT_JOBS,
    ftype: str = DEFAULT_FTYPE,
) -> dict[str, Any]:
    """Plan a requantization of source into base's types, with changes applied.

    The targets are the tensors the changes match, or with whole every quantized
    tensor but the engram table. Each target must be quantized in base, so that
    llama-quantize quantizes it; float tensors it leaves alone are refused.
    """
    if bool(changes) == whole:
        raise PlanError("give --tensor-type changes or --all, not both or neither")
    base_paths = list(base.load)
    src_paths = list(source.load)
    have = _types(base_paths)
    src = _types(src_paths)
    for n, (q, _) in src.items():
        if q not in FLOATS:
            raise PlanError(
                f"{source.id} holds {n} as {q}; a requant starts from 16- or 32-bit "
                "weights, never --allow-requantize"
            )
    first = src_paths[0]
    loads = _split_files(first)
    if src_paths != loads:
        raise PlanError(
            f"llama-quantize loads {[p.name for p in loads]} from {first.name}, "
            f"not {[p.name for p in src_paths]}"
        )
    if set(src) != set(have):
        diff = sorted(set(src) ^ set(have))
        raise PlanError(f"{source.id} and {base.id} differ in tensors: {diff[:5]}")
    for n, (_, shape) in src.items():
        if have[n][1] != shape:
            raise PlanError(
                f"{n} is {list(shape)} in {source.id}, {list(have[n][1])} in {base.id}"
            )
    types = {n: q for n, (q, _) in have.items()}
    targets: list[str] = []
    used = set()
    for n in src:
        for c in changes:
            if re.search(c.pattern, n):
                used.add(c.pattern)
                targets.append(n)
                types[n] = c.qtype
                break
    if whole:
        targets = [n for n in src if have[n][0] not in FLOATS and n != ENGRAM]
    unused = [c.pattern for c in changes if c.pattern not in used]
    if unused:
        raise PlanError(f"{unused[0]!r} matches no tensor")
    for n in targets:
        if n == ENGRAM or FROZEN_RE.search(n):
            raise PlanError(f"{n} stays stock; the plan cannot target it")
        if have[n][0] in FLOATS:
            raise PlanError(
                f"{n} is {have[n][0]} in {base.id}, which llama-quantize does not "
                "quantize, so the plan could not predict its type"
            )
        try:
            n_bytes(have[n][1], GGMLQuantizationType[types[n]])
        except ValueError as e:
            raise PlanError(f"{n}: {e}; llama-quantize would fall back") from None
    for n, (q, _) in have.items():
        if n in targets or q in FLOATS:
            continue
        if q not in WRITES:
            raise PlanError(
                f"{n} is {q} in {base.id}, which llama-quantize cannot write"
            )
    for n, q in types.items():
        needs = q in NEEDS_IMATRIX or (q, ftype.upper()) == ("Q2_K", "Q2_K_S")
        needs = (needs and n not in OWN_SCALES) or q in KERNEL_NEEDS_IMATRIX
        if needs and imatrix is None:
            raise PlanError(f"{n}: llama-quantize needs an imatrix for {q}")
    type_lines = "".join(f"^{re.escape(n)}$={types[n].lower()}\n" for n in src)
    run_dir = out_dir / name
    type_file = run_dir / "types.txt"
    output = run_dir / f"{name}.gguf"
    command = [
        str(binary),
        "--tensor-type-file",
        str(type_file),
        "--max-buffer-size",
        str(MAX_BUFFER_MIB),
    ]
    if imatrix is not None:
        command += ["--imatrix", str(imatrix)]
    command += [str(first), str(output), ftype, str(threads)]
    if "--allow-requantize" in command:
        raise PlanError("a plan never passes --allow-requantize")
    unit = [
        "systemd-run",
        "--user",
        f"--unit=wl-requant-{name}",
        *UNIT_CAPS,
        f"--working-directory={REPO}",
        *command,
    ]
    before, after = price(base_paths, profile, {n: types[n] for n in targets})
    out_bytes = sum(_repacked_size(p, types) for p in src_paths)
    return {
        "schema_version": PLAN_SCHEMA,
        "generator": "model_lab.weights_lab.requant",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": name,
        "profile": profile.name,
        "base": {"id": base.id, "files": _pins(base)},
        "source": {"id": source.id, "files": _pins(source)},
        "changes": [{"pattern": c.pattern, "type": c.qtype} for c in changes],
        "all": whole,
        "imatrix": None
        if imatrix is None
        else {"path": str(imatrix), "sha256": _sha_or_none(imatrix)},
        "targets": targets,
        "types": types,
        "type_file": {
            "path": str(type_file),
            "sha256": hashlib.sha256(type_lines.encode()).hexdigest(),
            "text": type_lines,
        },
        "command": command,
        "unit": unit,
        "output": {"path": str(output), "bytes_about": out_bytes},
        "cost": cost_record(profile, before, after),
    }


def _repacked_size(path: Path, types: dict[str, str]) -> int:
    lay = Layout.read(path)
    return lay.packed({i.name: GGMLQuantizationType[types[i.name]] for i in lay.infos})[
        1
    ]


def _sha_or_none(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def write_plan(plan: dict[str, Any]) -> Path:
    """Write types.txt and plan.json into the plan's run directory."""
    run_dir = Path(plan["type_file"]["path"]).parent
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(mode=0o700)
    Path(plan["type_file"]["path"]).write_text(plan["type_file"]["text"])
    out = run_dir / "plan.json"
    out.write_text(json.dumps(plan, indent=1) + "\n")
    return out


def _mib(n: int) -> str:
    return f"{n / 2**20:+,.2f} MiB"


def describe(plan: dict[str, Any]) -> str:
    cost = plan["cost"]
    d = cost["delta"]
    targets = plan["targets"]
    shown = ", ".join(targets[:6]) + (
        f", ... ({len(targets)} in all)" if len(targets) > 6 else ""
    )
    bpt, vram = cost["delta_bytes_per_token"], cost["delta_vram_bytes"]
    after = cost["after"]
    out = plan["output"]
    lines = [
        f"plan {plan['name']}: {plan['source']['id']} -> {plan['base']['id']} types, "
        f"profile {cost['profile']}",
        f"targets: {shown}",
        f"delta bytes/token: {bpt:+,} B ({_mib(bpt)})",
        f"delta VRAM (GPU-resident): {vram:+,} B ({_mib(vram)})",
        f"delta CPU-resident: {d['cpu_resident_bytes']:+,} B",
        f"delta file: {d['file_bytes']:+,} B",
        f"after: {after['bytes_per_token']:,} B/token, "
        f"{after['gpu_resident_bytes']:,} B on the GPU",
        f"llama-quantize writes about {out['bytes_about'] / 2**30:.2f} GiB to "
        f"{out['path']}",
        "command: " + shlex.join(plan["command"]),
        "run it capped: " + shlex.join(plan["unit"]),
    ]
    if plan["imatrix"] is None:
        lines.append("no --imatrix: the quantizer weights every column equally")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m model_lab.weights_lab.requant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="plan and price a requant from BF16")
    p.add_argument("--base", default="q4_k_s-hcq8")
    p.add_argument("--source", default="bf16")
    p.add_argument("--tensor-type", action="append", default=[], metavar="REGEX=TYPE")
    p.add_argument(
        "--all", action="store_true", help="requantize every quantized tensor"
    )
    p.add_argument("--imatrix", type=Path)
    p.add_argument("--name", required=True)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--profile", default="serve-262k", choices=sorted(PROFILES))
    p.add_argument("--binary", type=Path, default=LLAMA_BIN / "llama-quantize")
    p.add_argument("--threads", type=int, default=DEFAULT_JOBS)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument(
        "--dry-run", action="store_true", help="print the plan, write nothing"
    )
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", args.name):
        parser.error("--name takes lower-case letters, digits, '.', '_' and '-'")
    manifest = load_manifest(args.manifest)
    try:
        plan = build_plan(
            manifest.model(args.base),
            manifest.model(args.source),
            [Change.parse(t) for t in args.tensor_type],
            whole=args.all,
            profile=PROFILES[args.profile],
            imatrix=args.imatrix,
            out_dir=args.out_dir,
            name=args.name,
            binary=args.binary,
            threads=args.threads,
        )
    except PlanError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    print(describe(plan))
    if not args.dry_run:
        print(f"wrote {write_plan(plan)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
