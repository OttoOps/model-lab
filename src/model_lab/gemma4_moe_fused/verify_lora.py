"""Smoke test: apply QLoRA (incl. fused experts) to the 4-bit model and run a backward
pass.

    python -m model_lab.gemma4_moe_fused.verify_lora <fused_ckpt_dir>

Confirms experts get wrapped by LoraMoeFusedLinear, trainable params are sane, and
gradients flow through the expert-LoRA grouped-GEMM (the part the whole port exists to
enable).
"""

import sys  # noqa: I001  # _kernels puts the kernel repo on sys.path, see #26

import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from model_lab.gemma4_moe_fused import patch_gemma4_fused_moe
from model_lab.gemma4_moe_fused._kernels import MoeFusedLinear4bit  # noqa: F401
from qwen3_moe_fused.lora import patch_lora_config, LoraMoeFusedLinear


def main(path: str) -> None:
    patch_gemma4_fused_moe()
    patch_lora_config()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        path, quantization_config=bnb_config, device_map={"": 0}, dtype=torch.bfloat16
    )
    model.config.use_cache = False
    # Gradient checkpointing is REQUIRED: without it the dequantized expert weights for
    # all 30 layers (~34GB) are retained for backward -> OOM. Recompute per layer
    # instead.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        use_rslora=True,
        # attn + dense MLP (Linear4bit -> std PEFT) and experts gate_up/down
        # (MoeFusedLinear4bit -> LoraMoeFusedLinear)
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "gate_up_proj",
        ],
    )
    model = get_peft_model(model, cfg)

    n_expert_lora = sum(1 for m in model.modules() if isinstance(m, LoraMoeFusedLinear))
    print(f"LoraMoeFusedLinear (expert LoRA) modules : {n_expert_lora}")
    model.print_trainable_parameters()

    input_ids = torch.randint(0, 1000, (1, 16), device=0)
    out = model(input_ids=input_ids, labels=input_ids)
    out.loss.backward()

    grad_ok = False
    for name, p in model.named_parameters():
        if (
            p.requires_grad
            and "lora_A" in name
            and "experts" in name
            and p.grad is not None
        ):
            print(f"expert-LoRA grad OK : {name}  grad_norm={p.grad.norm().item():.4g}")
            grad_ok = True
            break

    print(f"loss = {out.loss.item():.4f}")
    print("EXPERT-LORA BACKWARD OK" if grad_ok else "FAIL: no expert-LoRA gradient")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "usage: python -m model_lab.gemma4_moe_fused.verify_lora <fused_ckpt_dir>"
        )
    main(sys.argv[1])
