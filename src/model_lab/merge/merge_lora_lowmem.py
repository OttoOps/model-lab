"""Low-memory LoRA merge for dense models (gemma-4-12b-it).

Adapted from src/model_lab/gemma4_moe_fused/merge.py's shard-by-shard approach.
Memory-maps the base safetensors and iterates keys in layer-sized chunks,
so peak RAM is ~one layer (~500 MB) + adapter (~500 MB), not the full 23 GB model.

Usage:
    python -m model_lab.merge.merge_lora_lowmem \
        --base google/gemma-4-12B-it-qat-q4_0-unquantized \
        --adapter .models/gemma-4-12B-dpo/snapshots/snapshot-0026-planned \
        --output .models/gemma-4-12B-dpo-s26-merged

Output is a standard HF dir ready for convert_hf_to_gguf.py.
"""

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

_ADAPTER_PREFIX = "base_model.model."


def _base_key_of(lora_key: str) -> str:
    k = (
        lora_key[len(_ADAPTER_PREFIX) :]
        if lora_key.startswith(_ADAPTER_PREFIX)
        else lora_key
    )
    return (
        k.replace(".lora_A.weight", ".weight")
        .replace(".lora_B.weight", ".weight")
        .replace(".lora_embedding_A", ".weight")
        .replace(".lora_embedding_B", ".weight")
    )


def _load_adapter(
    adapter_dir: Path,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    r = cfg["r"]
    alpha = cfg["lora_alpha"]
    scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    A, B = {}, {}
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as f:
        for k in f.keys():  # noqa: SIM118
            if ".base_layer.weight" in k:
                continue
            bk = _base_key_of(k)
            if k.endswith(".lora_A.weight") or k.endswith(".lora_embedding_A"):
                A[bk] = f.get_tensor(k)
            elif k.endswith(".lora_B.weight") or k.endswith(".lora_embedding_B"):
                B[bk] = f.get_tensor(k)
            else:
                raise SystemExit(f"unexpected adapter key: {k}")
    if set(A) != set(B):
        raise SystemExit(f"A/B key mismatch: {set(A) ^ set(B)}")
    return scaling, A, B


def _resolve_base(base: str) -> Path:
    """Resolve a HF model id or path to the directory containing safetensors."""
    p = Path(base)
    if p.is_dir():
        return p
    # HF cache layout: ~/.cache/huggingface/hub/models--org--name/snapshots/<hash>/
    cache = Path.home() / ".cache/huggingface/hub"
    slug = f"models--{base.replace('/', '--')}"
    model_dir = cache / slug
    if not model_dir.exists():
        raise SystemExit(f"not found locally: {base} (looked in {model_dir})")
    snapshots = sorted((model_dir / "snapshots").iterdir())
    if not snapshots:
        raise SystemExit(f"no snapshots in {model_dir / 'snapshots'}")
    return snapshots[-1]


def _layer_group(key: str) -> str:
    """Group keys by layer number, or 'other' for non-layer keys."""
    parts = key.split(".")
    for i, p in enumerate(parts):
        if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
            return f"layer_{int(parts[i + 1]):03d}"
    return "other"


def merge(base: str, adapter_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    scaling, A, B = _load_adapter(adapter_dir)
    print(f"adapter: {len(A)} LoRA targets, scaling={scaling:.4f}")

    base_dir = _resolve_base(base)
    base_files = sorted(base_dir.glob("model-*.safetensors")) or sorted(
        base_dir.glob("model.safetensors")
    )
    if not base_files:
        raise SystemExit(f"no safetensors in {base_dir}")

    # Collect all keys across all base shards, grouped by layer
    all_keys = {}  # key -> shard_path
    for sf in base_files:
        with safe_open(sf, framework="pt") as f:
            for k in f.keys():  # noqa: SIM118
                all_keys[k] = sf

    # Group keys by layer
    groups: dict[str, list[str]] = {}
    for k in sorted(all_keys.keys()):
        g = _layer_group(k)
        groups.setdefault(g, []).append(k)

    merged_keys = 0
    weight_map = {}
    group_names = sorted(groups.keys())

    # Detect tied-weight LoRA targets (e.g. lm_head -> embed_tokens in Gemma)
    src: str | Path
    tied_targets = {}
    _TIED_SOURCES = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    for tgt, src in _TIED_SOURCES.items():
        if tgt in A and tgt not in all_keys and src in all_keys:
            tied_targets[tgt] = src

    for gi, gname in enumerate(group_names):
        keys = groups[gname]
        shard_name = f"model-{gi + 1:05d}-of-{len(group_names):05d}.safetensors"
        tensors = {}

        for key in keys:
            shard_path = all_keys[key]
            with safe_open(shard_path, framework="pt") as f:
                w = f.get_tensor(key)

            if key in A:
                a, b = A[key].float(), B[key].float()
                delta = scaling * (b @ a)
                if delta.shape != w.shape:
                    delta = delta.T
                if delta.shape != w.shape:
                    raise SystemExit(
                        f"shape mismatch {key}: base {tuple(w.shape)} "
                        f"vs delta {tuple(delta.shape)}"
                    )
                w = w + delta.to(w.dtype)
                merged_keys += 1
                del a, b, delta, A[key], B[key]

            # Emit untied weight for any tied LoRA target sourced from this key
            for tgt, src in tied_targets.items():
                if src == key and tgt in A:
                    a, b = A[tgt].float(), B[tgt].float()
                    with safe_open(shard_path, framework="pt") as f:
                        base_w = f.get_tensor(key)
                    td = scaling * (b @ a)
                    if td.shape != base_w.shape:
                        td = td.T
                    if td.shape != base_w.shape:
                        raise SystemExit(
                            f"shape mismatch {tgt}: base {tuple(base_w.shape)} "
                            f"vs delta {tuple(td.shape)}"
                        )
                    tensors[tgt] = base_w + td.to(base_w.dtype)
                    weight_map[tgt] = shard_name
                    merged_keys += 1
                    del a, b, td, base_w, A[tgt], B[tgt]
                    print(f"    untied {tgt} from {src}")

            tensors[key] = w
            weight_map[key] = shard_name

        save_file(tensors, out_dir / shard_name)
        del tensors
        print(
            f"  [{gi + 1}/{len(group_names)}] {shard_name} ({gname}): "
            f"{len(keys)} tensors"
        )

    expected = len(_load_adapter(adapter_dir)[1])
    if merged_keys != expected:
        leftover = set(A.keys())
        raise SystemExit(
            f"merged {merged_keys}/{expected} but adapter has targets not in base: "
            f"{leftover}"
        )

    # Write shard index
    index = {
        "metadata": {
            "total_size": sum(
                f.stat().st_size for f in out_dir.glob("model-*.safetensors")
            )
        },
        "weight_map": weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    # Copy config (patched for llama.cpp) + tokenizer from adapter dir
    for src in (base_dir, adapter_dir):
        for f in src.iterdir():
            if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
                continue
            if f.name == "adapter_config.json" or f.name == "adapter_model.safetensors":
                continue
            if f.name.startswith("trainer_state") or f.name == "README.md":
                continue
            if not f.is_file():
                continue
            dest = out_dir / f.name
            if f.name == "config.json":
                conf = json.loads(f.read_text())
                conf["architectures"] = ["Gemma4ForConditionalGeneration"]
                if tied_targets:
                    conf["tie_word_embeddings"] = False
                dest.write_text(json.dumps(conf, indent=2))
            elif not dest.exists():
                shutil.copy2(f, dest)

    print(f"merged {merged_keys} LoRA targets -> {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Low-memory LoRA merge for dense models")
    ap.add_argument(
        "--base",
        default="google/gemma-4-12B-it-qat-q4_0-unquantized",
        help="HF model id or local path to base model",
    )
    ap.add_argument("--adapter", required=True, help="path to LoRA adapter dir")
    ap.add_argument("--output", required=True, help="output dir for merged HF model")
    args = ap.parse_args()
    merge(args.base, Path(args.adapter), Path(args.output))


if __name__ == "__main__":
    main()
