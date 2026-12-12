"""Quantize a native-config Gemma-4 text tower to W4A16 (compressed-tensors)
for the vLLM served Gnosis model.

This is the Google-EXACT int4 scheme (`gemma-4-*-qat-w4a16-ct`), NOT the
Q4_0/GGUF convention: num_bits 4, group_size 32, strategy=group, symmetric,
type=int, observer=memoryless_minmax (scale = max(|w|) / 7.5), ignore lm_head.
It is DATA-FREE round-to-nearest (the memoryless observer needs no calibration
forward passes), so no dataset is required.

Input MUST be a native-config Gemma4ForCausalLM checkpoint (head_dim 256,
num_key_value_heads 8, no swa_*/v_head_dim) - i.e. the output of
`src/model_lab/merge/extract_text_tower.py` on a *-merged dense gemma-4, which
promotes the merged config's native `text_config` verbatim. The produced checkpoint
keeps those native field names and gains a `quantization_config` block, so it is
DIRECTLY vLLM-servable (no separate sglang-translated -> -ct-vllm rebuild like
the v13 path needed, because the v13 -text dir was hand-translated for sglang;
extract_text_tower.py output is already native).

Prior art: this reproduces the ad-hoc `gemma-4-12B-it-sft-kb-v13-w4a16-g32-ct`
producer (memory `project_int4-quant-v13-w4a16`), now committed.

Run with the inference-server quant venv (transformers 5.12.1 + llmcompressor 0.12.0 +
compressed-tensors 0.17.1; the released llmcompressor pins transformers<5 and
cannot load gemma4 - see the memory for the --no-deps install recipe):

    /srv/src/inference-server/.venv-quant/bin/python -m model_lab.merge.quant_w4a16_ct \
        --in  .models/gnosis-medpolicy-0.2-text \
        --out /srv/models/gnosis-medpolicy-0.2-w4a16-g32-ct-vllm

GPU: data-free RTN still materializes the model; load to cuda. Stop the
inference server first to free VRAM, and run scripts/ops/vram_guard.sh as a
backstop (the host-RAM path swap-thrashes a 23GB model on the 31GB box).
"""

import argparse
import json
from pathlib import Path

import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationScheme,
    QuantizationStrategy,
    QuantizationType,
)
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_lab.merge._config_utils import strip_null_moe_keys_file


def build_modifier() -> QuantizationModifier:
    """W4A16 group_size=32 symmetric int, memoryless_minmax - Google-exact."""
    weights = QuantizationArgs(
        num_bits=4,
        type=QuantizationType.INT,
        symmetric=True,
        strategy=QuantizationStrategy.GROUP,
        group_size=32,
        observer="memoryless_minmax",
    )
    scheme = QuantizationScheme(targets=["Linear"], weights=weights)
    return QuantizationModifier(
        config_groups={"group_0": scheme},
        ignore=["lm_head"],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    ap.add_argument(
        "--device",
        default="cuda",
        help="device_map for load (default cuda; the box can't host a 23GB CPU load)",
    )
    args = ap.parse_args()

    src, dst = str(Path(args.src).expanduser()), str(Path(args.dst).expanduser())

    print(f"[quant] loading {src} (bfloat16, device_map={args.device}) ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        src,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
    )
    tok = AutoTokenizer.from_pretrained(src)

    print("[quant] running data-free W4A16-ct oneshot ...", flush=True)
    oneshot(
        model=model,
        tokenizer=tok,
        recipe=build_modifier(),
        output_dir=dst,
        save_compressed=True,
    )

    # save_pretrained re-serializes the dense gemma-4 config's null expert-sizing
    # keys; strip them so the HF model card doesn't flag "num_experts" (cosmetic).
    dropped = strip_null_moe_keys_file(Path(dst) / "config.json")
    if dropped:
        print(f"[quant] stripped null MoE keys: {', '.join(dropped)}", flush=True)

    # sanity: the saved config must keep native dims AND carry quantization_config
    cfg = json.load(open(Path(dst) / "config.json"))  # noqa: SIM115  # see #4
    qc = cfg.get("quantization_config", {})
    w = (qc.get("config_groups", {}).get("group_0", {}) or {}).get("weights", {})
    print(
        json.dumps(
            {
                "dst": dst,
                "arch": cfg.get("architectures"),
                "head_dim": cfg.get("head_dim"),
                "num_key_value_heads": cfg.get("num_key_value_heads"),
                "quant_method": qc.get("quant_method"),
                "format": qc.get("format"),
                "ignore": qc.get("ignore"),
                "group_size": w.get("group_size"),
                "num_bits": w.get("num_bits"),
                "observer": w.get("observer"),
                "ct_version": qc.get("version"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
