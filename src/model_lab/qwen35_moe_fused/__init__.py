"""Fused, 4-bit-quantizable MoE experts for Qwen3.6-35B-A3B (arch qwen3_5_moe) so it
QLoRA-trains on a 32GB GPU. Port of gemma4_moe_fused to the qwen3_5_moe architecture;
DeltaNet/attention/shared-expert Linears go through the stock bnb path untouched.

Usage (call patches BEFORE from_pretrained):

    from qwen35_moe_fused import patch_qwen35_fused_moe
    patch_qwen35_fused_moe()
    model = AutoModelForCausalLM.from_pretrained(
        fused_ckpt, quantization_config=bnb_4bit, device_map={"": 0}
    )
"""

from .modular import Qwen3_5MoeFusedExperts, patch_qwen35_experts
from .quantizer import patch_bnb_quantizer_v5


def patch_qwen35_fused_moe() -> None:
    """Apply all patches needed to load/train Qwen3.5-MoE with fused 4-bit experts."""
    patch_qwen35_experts()
    patch_bnb_quantizer_v5()


__all__ = [
    "Qwen3_5MoeFusedExperts",
    "patch_qwen35_experts",
    "patch_bnb_quantizer_v5",
    "patch_qwen35_fused_moe",
]
