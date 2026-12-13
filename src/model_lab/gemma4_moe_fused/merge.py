"""Merge a fused-MoE QLoRA adapter into the gemma-4 base and emit a GGUF-ready HF dir.

`LoraMoeFusedLinear.merge()` is NotImplementedError upstream, so we merge at the
state-dict level (CPU, shard-by-shard, low RAM): for every base weight W with a LoRA A/B
pair,

    W' = W + (alpha/r) * delta    delta = B @ A        (2D: attn + dense mlp)
                                  delta = bmm(B, A)    (3D: fused experts, per-expert)

Then UNFUSE the expert keys back to the converter-native gemma-4 layout: llama.cpp's
Gemma4 converter reads `model.layers.{i}.experts.{gate_up,down}_proj` (a fused 3D tensor
with NO `.weight` suffix - see convert_hf_to_gguf.py filter_tensors). Our fused base
added that suffix (see src/model_lab/gemma4_moe_fused/convert.py), so merging is the
moment to strip it back off.

    python -m model_lab.gemma4_moe_fused.merge \
        --base .models/gemma-4-19B-REAP-fused \
        --adapter .models/gemma-4-19B-REAP-sft \
        --output .models/gemma-4-19B-REAP-sft-merged

Output is a standard HF dir ready for: convert_hf_to_gguf.py <output> --outtype bf16.
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# gemma-4 fused expert weights carry a `.weight` suffix our convert.py added; the
# llama.cpp Gemma4 converter wants the raw 3D param name. Strip the suffix on these keys
# only.
_EXPERT_SUFFIXES = (".experts.gate_up_proj.weight", ".experts.down_proj.weight")
_ADAPTER_PREFIX = "base_model.model."


def _unfuse_key(key: str) -> str:
    for suf in _EXPERT_SUFFIXES:
        if key.endswith(suf):
            return key[: -len(".weight")]
    return key


def _base_key_of(lora_key: str) -> str:
    """`base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight` ->
    `model.layers.0.self_attn.q_proj.weight`."""
    k = (
        lora_key[len(_ADAPTER_PREFIX) :]
        if lora_key.startswith(_ADAPTER_PREFIX)
        else lora_key
    )
    return k.replace(".lora_A.weight", ".weight").replace(".lora_B.weight", ".weight")


def _module_of(base_key: str) -> str:
    """Strip leading `model.` and trailing `.weight` -> the PEFT module name used by
    rank/alpha patterns."""
    m = base_key
    if m.startswith("model."):
        m = m[len("model.") :]
    return m[: -len(".weight")] if m.endswith(".weight") else m


def _scaling_for(module: str, cfg: dict[str, Any]) -> float:
    r: int = cfg["r"]
    alpha: float = cfg["lora_alpha"]
    for pat, pr in (cfg.get("rank_pattern") or {}).items():
        if module.endswith(pat) or pat in module:
            r = pr
            break
    for pat, pa in (cfg.get("alpha_pattern") or {}).items():
        if module.endswith(pat) or pat in module:
            alpha = pa
            break
    return alpha / r


def _load_adapter(
    adapter_dir: Path,
) -> "tuple[dict[str, Any], dict[str, torch.Tensor], dict[str, torch.Tensor]]":
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    if cfg.get("use_rslora"):
        raise SystemExit(
            "use_rslora=True changes scaling to alpha/sqrt(r); not handled - extend "
            "_scaling_for"
        )
    A, B = {}, {}
    with safe_open(adapter_dir / "adapter_model.safetensors", framework="pt") as f:
        for k in f.keys():  # noqa: SIM118  # safe_open has keys() but no __iter__
            bk = _base_key_of(k)
            if k.endswith(".lora_A.weight"):
                A[bk] = f.get_tensor(k)
            elif k.endswith(".lora_B.weight"):
                B[bk] = f.get_tensor(k)
            else:
                raise SystemExit(f"unexpected adapter key (not lora_A/lora_B): {k}")
    if set(A) != set(B):
        raise SystemExit(f"A/B key mismatch: {set(A) ^ set(B)}")
    return cfg, A, B


def _delta(a: torch.Tensor, b: torch.Tensor, scaling: float) -> torch.Tensor:
    a = a.float()
    b = b.float()
    # fused experts: (E, r, in) x (E, out, r) -> (E, out, in)
    # linear: (r, in) x (out, r) -> (out, in)
    d = torch.bmm(b, a) if a.ndim == 3 else b @ a
    return scaling * d


def merge(
    base_dir: Path, adapter_dir: Path, out_dir: Path, keep_fused: bool = False
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg, A, B = _load_adapter(adapter_dir)
    print(f"adapter: {len(A)} LoRA targets")

    shards = sorted(base_dir.glob("model-*.safetensors")) or sorted(
        base_dir.glob("*.safetensors")
    )
    if not shards:
        raise SystemExit(f"no *.safetensors in {base_dir}")

    merged_keys = 0
    renamed_keys = 0
    new_weight_map = {}
    for shard in shards:
        tensors = {}
        with safe_open(shard, framework="pt") as f:
            meta = f.metadata() or {}
            for key in f.keys():  # noqa: SIM118  # safe_open has keys() but no __iter__
                w = f.get_tensor(key)
                if key in A:
                    s = _scaling_for(_module_of(key), cfg)
                    d = _delta(A[key], B[key], s).to(w.dtype)
                    if d.shape != w.shape:
                        raise SystemExit(
                            f"shape mismatch {key}: base {tuple(w.shape)} "
                            f"vs delta {tuple(d.shape)}"
                        )
                    w = w + d
                    merged_keys += 1
                # keep_fused: leave expert keys as `.weight` (the fused 4-bit training
                # layout); otherwise strip `.weight` for the llama.cpp GGUF converter.
                nk = key if keep_fused else _unfuse_key(key)
                renamed_keys += nk != key
                tensors[nk] = w
                new_weight_map[nk] = shard.name
        save_file(tensors, out_dir / shard.name, metadata={"format": "pt", **meta})
        print(f"  {shard.name}: {len(tensors)} tensors")

    if merged_keys != len(A):
        raise SystemExit(
            f"merged {merged_keys} keys but adapter had {len(A)} - "
            "base/adapter key mismatch"
        )

    # Rewrite the shard index with the unfused keys.
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        index["weight_map"] = new_weight_map
        (out_dir / index_path.name).write_text(json.dumps(index, indent=2))

    # Copy config / tokenizer / everything else. In GGUF mode config.json is rewritten
    # for the converter; in keep_fused mode it is copied verbatim (stays
    # Gemma4ForCausalLM for training).
    for f in base_dir.iterdir():
        if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
            continue
        if f.name == "config.json" and not keep_fused:
            conf = json.loads(f.read_text())
            # llama.cpp registers the Gemma4 converter under the ConditionalGeneration
            # arch string.
            conf["architectures"] = ["Gemma4ForConditionalGeneration"]
            (out_dir / f.name).write_text(json.dumps(conf, indent=2))
        elif f.is_file():
            shutil.copy2(f, out_dir / f.name)

    what = "kept fused" if keep_fused else "unfused"
    print(
        f"merged {merged_keys} LoRA targets, {what} {renamed_keys} expert keys "
        f"-> {out_dir}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=".models/gemma-4-19B-REAP-fused")
    ap.add_argument("--adapter", default=".models/gemma-4-19B-REAP-sft")
    ap.add_argument("--output", default=".models/gemma-4-19B-REAP-sft-merged")
    ap.add_argument(
        "--keep-fused",
        action="store_true",
        help="keep the fused .weight expert layout + CausalLM arch (for 4-bit DPO "
        "training) instead of the unfused GGUF-converter layout",
    )
    args = ap.parse_args()
    merge(
        Path(args.base),
        Path(args.adapter),
        Path(args.output),
        keep_fused=args.keep_fused,
    )


if __name__ == "__main__":
    main()
