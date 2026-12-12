"""Extract the text tower from a Gemma-4 Unified HF model into a vLLM-servable
Gemma4ForCausalLM checkpoint.

vLLM cannot load `Gemma4ForConditionalGeneration` / model_type `gemma4_unified`
(the multimodal wrapper). Serving any merged dense gemma-4 (v13, the DPO/KTO
candidates) therefore needs the LANGUAGE tower pulled out:

  - weights: keep `model.language_model.*`, strip the `language_model.` segment
    (-> `model.*`); drop the audio/vision tensors (embed_audio, embed_vision,
    vision_embedder). lm_head is tied to embed_tokens, so none is emitted.
  - config : the merged config's nested `text_config`, relabelled
    architectures=['Gemma4ForCausalLM'] (model_type stays `gemma4_unified_text`).
  - copy tokenizer / chat_template / generation_config verbatim.

This was previously an ad-hoc one-off; committed + validated here (extracting
v13-merged reproduces the known-good inference-server v13-text-native checkpoint).

    python -m model_lab.merge.extract_text_tower \
        --in .models/gnosis-medpolicy-0.2-dpo-s40-merged \
        --out .models/gnosis-medpolicy-0.2-dpo-s40-text
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file

from model_lab.merge._config_utils import strip_null_moe_keys

_LM_PREFIX = "model.language_model."
_DROP_PREFIXES = (
    "model.embed_audio",
    "model.embed_vision",
    "model.vision_embedder",
    "model.audio_tower",
    "model.vision_tower",
)
_COPY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "chat_template.jinja",
    "generation_config.json",
    "special_tokens_map.json",
)
_SHARD_BYTES = 5_000_000_000  # ~5GB shards, matching the source layout


def _remap(key: str) -> str | None:
    """text-tower key (or None to drop)."""
    if any(key.startswith(p) for p in _DROP_PREFIXES):
        return None
    if key.startswith(_LM_PREFIX):
        return "model." + key[len(_LM_PREFIX) :]
    if key == "lm_head.weight":
        return None  # tied to embed_tokens
    return None  # anything else is multimodal scaffolding -> drop


def _shard_files(src: Path) -> list[Path]:
    idx = src / "model.safetensors.index.json"
    if idx.exists():
        with open(idx) as index_in:
            weight_map = json.load(index_in)["weight_map"]
        return sorted({src / name for name in weight_map.values()})
    return [src / "model.safetensors"]


def extract(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)

    # config: promote text_config, relabel arch
    with open(src / "config.json") as cfg_in:
        cfg = json.load(cfg_in)
    tc = cfg.get("text_config")
    if tc is None:
        raise SystemExit(
            f"{src}/config.json has no text_config - not a Gemma4 Unified model"
        )
    tc = dict(tc)
    tc["architectures"] = ["Gemma4ForCausalLM"]
    tc.setdefault("model_type", "gemma4_unified_text")
    if "dtype" in cfg and "dtype" not in tc:
        tc["dtype"] = cfg["dtype"]
    dropped: list[str] | int
    # dense model: drop null expert-sizing keys (HF warning)
    dropped = strip_null_moe_keys(tc)
    if dropped:
        print(f"  stripped null MoE keys: {', '.join(dropped)}")
    with open(dst / "config.json", "w") as cfg_out:
        json.dump(tc, cfg_out, indent=2)

    # weights: stream shards, remap, repack into ~5GB shards
    weight_map: dict[str, str]
    weight_map, kept, dropped = {}, 0, 0
    buf: dict[str, Any]
    buf, buf_bytes, shard_no = {}, 0, 1
    shard_names: list[str] = []

    def flush() -> None:
        nonlocal buf, buf_bytes, shard_no
        if not buf:
            return
        name = f"model-{shard_no:05d}.safetensors"
        save_file(buf, str(dst / name), metadata={"format": "pt"})
        for k in buf:
            weight_map[k] = name
        shard_names.append(name)
        buf, buf_bytes, shard_no = {}, 0, shard_no + 1

    for shard in _shard_files(src):
        with safe_open(str(shard), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118
                new = _remap(key)
                if new is None:
                    dropped += 1
                    continue
                t = f.get_tensor(key)
                buf[new] = t
                buf_bytes += t.numel() * t.element_size()
                kept += 1
                if buf_bytes >= _SHARD_BYTES:
                    flush()
    flush()

    # rename shards to the conventional NN-of-MM and write the index
    total = len(shard_names)
    rename = {}
    for i, old in enumerate(shard_names, 1):
        new = f"model-{i:05d}-of-{total:05d}.safetensors"
        if new != old:
            (dst / old).rename(dst / new)
        rename[old] = new
    weight_map = {k: rename[v] for k, v in weight_map.items()}
    with open(dst / "model.safetensors.index.json", "w") as index_out:
        json.dump(
            {"metadata": {"format": "pt"}, "weight_map": weight_map},
            index_out,
            indent=2,
        )

    for fn in _COPY_FILES:
        if (src / fn).exists():
            shutil.copy2(src / fn, dst / fn)

    print(
        json.dumps(
            {
                "src": str(src),
                "dst": str(dst),
                "kept": kept,
                "dropped": dropped,
                "shards": total,
            },
            indent=2,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    args = ap.parse_args()
    extract(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
