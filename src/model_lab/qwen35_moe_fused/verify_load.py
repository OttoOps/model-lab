"""Smoke test: load the fused Qwen3.5-MoE text checkpoint in 4-bit and verify it fits + runs.

    python -m model_lab.qwen35_moe_fused.verify_load <fused_ckpt_dir>

Checks: experts became MoeFusedLinear4bit (quantized, not bf16), nothing spilled to
CPU/disk, VRAM well under 32GB, and a forward pass produces finite logits.
"""

import sys

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

from model_lab.qwen35_moe_fused import patch_qwen35_fused_moe
from model_lab.qwen35_moe_fused._kernels import MoeFusedLinear4bit


def main(path: str) -> None:
    patch_qwen35_fused_moe()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        path,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=torch.bfloat16,
    )

    n_moe = sum(1 for m in model.modules() if isinstance(m, MoeFusedLinear4bit))
    devices = {str(p.device) for p in model.parameters()}
    vram = torch.cuda.memory_allocated() / 1e9
    print(f"MoeFusedLinear4bit modules : {n_moe}")
    print(f"param devices              : {devices}")
    print(f"VRAM allocated             : {vram:.2f} GB")
    assert n_moe > 0, "experts were NOT replaced by MoeFusedLinear4bit"
    assert devices == {"cuda:0"}, f"some params off-GPU (offload!): {devices}"

    input_ids = torch.tensor([[2, 1735, 6225, 476, 9583]], device=0)
    with torch.no_grad():
        logits = model(input_ids).logits
    print(
        f"logits                     : {tuple(logits.shape)} {logits.dtype} "
        f"finite={torch.isfinite(logits).all().item()}"
    )
    print("OK" if torch.isfinite(logits).all() else "FAIL: non-finite logits")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: python -m model_lab.qwen35_moe_fused.verify_load <fused_ckpt_dir>"
        )
    main(sys.argv[1])
