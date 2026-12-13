"""Fused, 4-bit-quantizable MoE experts for gemma-4 so the pruned 19B QLoRA-trains on a
32GB GPU.

See docs/blog/moe-4bit-port.md. Usage (call patches BEFORE from_pretrained):

    from gemma4_moe_fused import patch_gemma4_fused_moe
    patch_gemma4_fused_moe()
    model = AutoModelForCausalLM.from_pretrained(
        fused_ckpt, quantization_config=bnb_4bit, device_map={"": 0}
    )
"""

from .modular import Gemma4MoeFusedExperts, patch_gemma4_experts
from .quantizer import patch_bnb_quantizer_v5


def patch_gemma4_fused_moe() -> None:
    """Apply all patches needed to load/train gemma-4 with fused 4-bit experts."""
    patch_gemma4_experts()
    patch_bnb_quantizer_v5()


__all__ = [
    "Gemma4MoeFusedExperts",
    "patch_gemma4_experts",
    "patch_bnb_quantizer_v5",
    "patch_gemma4_fused_moe",
]
