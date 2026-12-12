"""Streaming W4A16 quantizer with MoE unfuse - shard-by-shard, ~4GB peak RAM.

Processes one safetensors shard at a time (memory-mapped) so it works for
models that exceed GPU or system RAM (35B MoE on a 32GB box). Unfuses 3D
packed expert tensors into per-expert keys that vLLM's FusedMoE weight_loader
expects for compressed-tensors format.

RTN (round-to-nearest) quantization is purely per-tensor: symmetric int4,
group_size=32, memoryless_minmax observer. No calibration data, no
cross-tensor dependencies.

Output config uses Qwen3_5MoeForConditionalGeneration (the registered arch in
stock vLLM) with weight keys prefixed as model.language_model.* so no vLLM
patches are needed to serve the result.

Fused expert tensors:
  experts.gate_up_proj.weight (E, 2*I, H) -> E x gate_proj (I, H) + up_proj (I, H)
  experts.down_proj.weight    (E, H, I)   -> E x down_proj (H, I)

Usage:
    python -m model_lab.merge.quant_w4a16_ct_streamed \
        --in  .models/qwen36-35b-a3b-text-fused \
        --out /srv/models/qwen36-35b-a3b-w4a16-g32-ct-vllm
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors import safe_open
from safetensors.torch import save_file

GROUP_SIZE = 32
NUM_BITS = 4  # body weight width; lm_head width is set separately (--lm-head-bits)

_SKIP_SUBSTR = ("lm_head", "embed_tokens", "layernorm", "norm")

# --quant-lm-head drops lm_head from both skip sets below. It is 0.509B params on
# Qwen3.6 (vocab 248,320 x hidden 2,048), read as bf16 on EVERY forward, and the MTP
# drafter pays it again per draft step. vLLM serves a quantized head fine
# (qwen3_5.py:487 passes quant_config into ParallelLMHead; ParallelLMHead is
# dispatched through the LINEAR branch at compressed_tensors.py:178, and 4-bit
# weight-only routes to WNA16/Marlin).
# MEASURED on RTX 5090, 1024-tok prompt / 256-tok greedy decode, vs the bf16-head
# build:
#   no spec:   237.3 vs 211.6 tok/s at concurrency 1 (+12%), 1020 vs 996 at 8. n=1.
#   MTP k=3:   mean 267.3 vs 250.5 over 3 reps at concurrency 1; per-seed deltas
#              +14.3%, +7.4%, -0.4%. NOT resolvable at n=3 - treat the decode win as
#              0..+10%.
#   Model load 19.86 vs 20.98 GiB; KV pool 290,858 vs 197,591 tokens at ctx 98304.
# So the durable win is ~1.1 GiB of VRAM, not throughput. The risk is quality, not
# support: the head maps hidden states straight to logits, so RTN error hits token
# choice directly instead of being absorbed downstream. NOT yet gated - the 50-ask
# librarian run was stopped at 16/150 rows (all OK-cited). Gate before promoting.
_SKIP_SUBSTR_NO_LM_HEAD = tuple(s for s in _SKIP_SUBSTR if s != "lm_head")

# vLLM builds these as plain unquantized Linear; quantizing them makes the
# checkpoint's weight_packed unmatchable against a bf16 param.
_SKIP_SUFFIX = (".mlp.gate.weight", ".shared_expert_gate.weight")

# Default vision config from Qwen/Qwen3.6-35B-A3B (needed to instantiate
# the ConditionalGeneration wrapper even for text-only serving)
_DEFAULT_VISION_CONFIG = {
    "deepstack_visual_indexes": [],
    "depth": 27,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "model_type": "qwen3_5_moe",
    "num_heads": 16,
    "num_position_embeddings": 2304,
    "out_hidden_size": 2048,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}


def _should_quantize(key: str, w: torch.Tensor, quant_lm_head: bool = False) -> bool:
    skip = _SKIP_SUBSTR_NO_LM_HEAD if quant_lm_head else _SKIP_SUBSTR
    return (
        key.endswith(".weight")
        and w.ndim == 2
        and not key.endswith(_SKIP_SUFFIX)
        and not any(s in key for s in skip)
    )


def _quantize_rtn(
    w: torch.Tensor, num_bits: int = NUM_BITS
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int group RTN -> (weight_packed int32, weight_scale).

    memoryless_minmax observer (Google-exact): scale = max(|w|) / (qmax + 0.5)
    per group, i.e. 4-bit -> /7.5, 8-bit -> /127.5. Emits the compressed-tensors
    pack-quantized layout: int32 holding 32//num_bits ints along the input dim,
    shape (out_features, in_features / (32//num_bits)); scales are
    (out_features, in_features / group_size).
    """
    qmax = (1 << (num_bits - 1)) - 1
    qmin = -(1 << (num_bits - 1))
    divisor = qmax + 0.5
    rows, cols = w.shape
    if cols % GROUP_SIZE:
        raise ValueError(f"in_features {cols} not divisible by group_size {GROUP_SIZE}")

    orig_dtype = w.dtype
    grouped = w.float().reshape(-1, GROUP_SIZE)
    scales = grouped.abs().amax(dim=1, keepdim=True).clamp(min=1e-10) / divisor
    wq = (grouped / scales).round().clamp(qmin, qmax).to(torch.int8)

    wq = wq.reshape(rows, cols)
    scales = scales.reshape(rows, cols // GROUP_SIZE).to(orig_dtype)

    packed = pack_to_int32(wq, num_bits).contiguous()
    return packed, scales.contiguous()


def _unfuse_and_quantize_experts(
    key: str,
    w: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Unfuse a 3D fused expert tensor into per-expert quantized tensors."""
    results = {}
    raw_prefix = key.rsplit(".experts.", 1)[0] + ".experts"
    prefix = _remap_key(raw_prefix)

    if ".gate_up_proj.weight" in key:
        num_experts = w.shape[0]
        half = w.shape[1] // 2
        for i in range(num_experts):
            gate = w[i, :half, :]
            up = w[i, half:, :]
            gp, gs = _quantize_rtn(gate)
            up_p, up_s = _quantize_rtn(up)
            results[f"{prefix}.{i}.gate_proj.weight_packed"] = gp
            results[f"{prefix}.{i}.gate_proj.weight_scale"] = gs
            results[f"{prefix}.{i}.up_proj.weight_packed"] = up_p
            results[f"{prefix}.{i}.up_proj.weight_scale"] = up_s
        return results

    if ".down_proj.weight" in key:
        num_experts = w.shape[0]
        for i in range(num_experts):
            dp, ds = _quantize_rtn(w[i])
            results[f"{prefix}.{i}.down_proj.weight_packed"] = dp
            results[f"{prefix}.{i}.down_proj.weight_scale"] = ds
        return results

    raise ValueError(f"unexpected fused expert key: {key}")


def _is_fused_expert(key: str) -> bool:
    return ".experts.gate_up_proj.weight" in key or ".experts.down_proj.weight" in key


def _remap_key(key: str) -> str:
    """Remap text-only keys to ConditionalGeneration layout.

    model.layers.*       -> model.language_model.layers.*
    lm_head.*            -> lm_head.*  (WeightsMapper handles the rest)
    """
    if key.startswith("model."):
        return "model.language_model." + key[len("model.") :]
    return key


def quantize_streamed(src: Path, dst: Path, lm_head_bits: int = 16) -> None:
    quant_lm_head = lm_head_bits != 16
    dst.mkdir(parents=True, exist_ok=True)

    shard_files = sorted(src.glob("model-*.safetensors"))
    if not shard_files:
        shard_files = sorted(src.glob("model.safetensors"))
    if not shard_files:
        raise SystemExit(f"no safetensors in {src}")

    weight_map = {}
    stats = {"quantized": 0, "unfused_experts": 0, "passthrough": 0}

    for si, sf in enumerate(shard_files):
        shard_name = sf.name
        tensors = {}

        with safe_open(sf, framework="pt") as f:
            keys = list(f.keys())
            for key in keys:
                w = f.get_tensor(key)

                if _is_fused_expert(key):
                    expert_tensors = _unfuse_and_quantize_experts(key, w)
                    tensors.update(expert_tensors)
                    stats["unfused_experts"] += 1
                elif _should_quantize(key, w, quant_lm_head):
                    bits = lm_head_bits if "lm_head" in key else NUM_BITS
                    packed, scales = _quantize_rtn(w, bits)
                    base = key.rsplit(".weight", 1)[0]
                    out_base = _remap_key(base)
                    tensors[f"{out_base}.weight_packed"] = packed
                    tensors[f"{out_base}.weight_scale"] = scales
                    stats["quantized"] += 1
                else:
                    tensors[_remap_key(key)] = w
                    stats["passthrough"] += 1

                del w

        for tk in tensors:
            weight_map[tk] = shard_name
        save_file(tensors, dst / shard_name)
        del tensors
        print(
            f"  [{si + 1}/{len(shard_files)}] {shard_name}: "
            f"{len(keys)} in -> "
            f"{sum(1 for k in weight_map if weight_map[k] == shard_name)} out",
            flush=True,
        )

    index = {
        "metadata": {
            "total_size": sum(f.stat().st_size for f in dst.glob("model-*.safetensors"))
        },
        "weight_map": weight_map,
    }
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))

    # Build ConditionalGeneration config wrapping the text config
    text_cfg = json.loads((src / "config.json").read_text())
    text_cfg.pop("architectures", None)

    def _weights(bits: int) -> dict[str, Any]:
        return {
            "num_bits": bits,
            "type": "int",
            "symmetric": True,
            "strategy": "group",
            "group_size": GROUP_SIZE,
            "observer": "memoryless_minmax",
        }

    # "Linear" matches by module CLASS name (find_matched_target tries the layer name
    # first, then module.__class__.__name__). vLLM's head is a ParallelLMHead, whose
    # class name does not contain "Linear", so it never matches and the scheme lookup
    # silently returns None -> unquantized head -> "no parameter named
    # 'lm_head.weight_packed'" at load. A bare "lm_head" target does NOT fix it either:
    # the head's prefix is model.language_model.lm_head, so only a regex tail-match
    # hits.
    # W8 head needs its own group (different width from the W4 body); W4 head can ride
    # group_0 since it shares the body's width.
    head_own_group = lm_head_bits == 8
    config_groups = {
        "group_0": {
            "targets": ["Linear"]
            + ([r"re:.*lm_head$"] if quant_lm_head and not head_own_group else []),
            "weights": _weights(NUM_BITS),
        }
    }
    if head_own_group:
        config_groups["group_1"] = {
            "targets": [r"re:.*lm_head$"],
            "weights": _weights(lm_head_bits),
        }

    quant_cfg = {
        "config_groups": config_groups,
        "format": "pack-quantized",
        "ignore": [
            *([] if quant_lm_head else ["lm_head"]),
            "re:visual.*",
            "re:.*mlp.gate$",
            "re:.*shared_expert_gate$",
        ],
        "quant_method": "compressed-tensors",
        "version": "0.8.0",
    }

    out_cfg = {
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": text_cfg,
        "vision_config": _DEFAULT_VISION_CONFIG,
        "quantization_config": quant_cfg,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "tie_word_embeddings": False,
    }
    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")

    for f in src.iterdir():
        if f.suffix == ".safetensors" or f.name in (
            "model.safetensors.index.json",
            "config.json",
        ):
            continue
        if not f.is_file():
            continue
        dest = dst / f.name
        if not dest.exists():
            shutil.copy2(f, dest)

    print(
        f"\n{stats['quantized']} linear + {stats['unfused_experts']} fused-expert "
        f"tensors quantized, {stats['passthrough']} passthrough -> {dst}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument(
        "--lm-head-bits",
        type=int,
        choices=[4, 8, 16],
        default=None,
        help="lm_head weight width: 16=bf16 (default), 8=W8 (near-lossless, "
        "~0.5GB saved), 4=W4 (~0.73GB saved, gate quality first)",
    )
    ap.add_argument(
        "--quant-lm-head",
        action="store_true",
        help="deprecated alias for --lm-head-bits 4",
    )
    args = ap.parse_args()
    lm_head_bits = args.lm_head_bits
    if lm_head_bits is None:
        lm_head_bits = 4 if args.quant_lm_head else 16
    quantize_streamed(Path(args.src), Path(args.dst), lm_head_bits)


if __name__ == "__main__":
    main()
