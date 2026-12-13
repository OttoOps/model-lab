"""Drop-in fused replacement for transformers' Qwen3_5MoeExperts (Qwen3.6-35B-A3B).

Same situation as the gemma-4 port (src/model_lab/gemma4_moe_fused/modular.py):
transformers stores experts as bare 3D nn.Parameters (gate_up_proj (E, 2I, H), down_proj
(E, H, I)) inside Qwen3_5MoeExperts, bitsandbytes only quantizes nn.Linear, so ~32B
expert params stay bf16 (~64GB) and overflow the 32GB card. Swap them for two
MoeFusedLinear modules (grouped-GEMM, nf4-quantizable), keeping the exact math: fused
gate+up -> chunk -> act(gate)*up -> down, weighted by the router's top-k weights.
Router, shared expert, and DeltaNet/attention layers are untouched (plain nn.Linear ->
stock bnb path).
"""

from typing import TYPE_CHECKING

import torch
import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as q35
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeExperts

from ._kernels import MoeFusedLinear, get_expert_offsets_and_idx

if TYPE_CHECKING:
    from transformers import Qwen3_5MoeTextConfig


class Qwen3_5MoeFusedExperts(Qwen3_5MoeExperts):  # type: ignore[misc]  # transformers resolves as Any
    """Same interface as Qwen3_5MoeExperts, but quantizable and grouped-GEMM driven."""

    def __init__(self, config: "Qwen3_5MoeTextConfig") -> None:
        # Skip Qwen3_5MoeExperts.__init__ (it allocates the bare 3D Parameters we
        # replace).
        nn.Module.__init__(self)
        # @use_experts_implementation normally stashes config on the module; we bypass
        # that wrapper (our own forward), so set it here in case anything reads
        # experts.config.
        self.config = config
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        # qwen fuses gate+up into one tensor (out = 2*I); these names match the
        # checkpoint keys (after the rename in convert.py appends `.weight`).
        self.gate_up_proj = MoeFusedLinear(
            self.hidden_dim, 2 * self.intermediate_dim, self.num_experts
        )
        self.down_proj = MoeFusedLinear(
            self.intermediate_dim, self.hidden_dim, self.num_experts
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(
        self,
        hidden_states: torch.Tensor,  # (M, H)
        top_k_index: torch.Tensor,  # (M, K)
        top_k_weights: torch.Tensor,  # (M, K)
    ) -> torch.Tensor:  # (M, H)
        M, H = hidden_states.shape
        K = top_k_index.shape[-1]

        # Expand each token to its K selected experts, then sort by expert for coalesced
        # weight access (same scheme as Qwen3MoeFusedSparseMoeBlock).
        x = hidden_states.unsqueeze(1).expand(M, K, H).reshape(M * K, H)
        selected = top_k_index.reshape(M * K)
        m_offsets, sort_idx, inv_sort_idx = get_expert_offsets_and_idx(
            selected, self.num_experts
        )
        x = x[sort_idx]

        gate, up = self.gate_up_proj(x, m_offsets).chunk(2, dim=-1)
        x = self.act_fn(gate) * up
        x = self.down_proj(x, m_offsets)

        # Unsort, regroup per token, weight by the router probs, sum over the K experts.
        x = x[inv_sort_idx].view(M, K, H)
        x = (x * top_k_weights.to(x.dtype).unsqueeze(-1)).sum(dim=1)
        return x.to(hidden_states.dtype)


def patch_qwen35_experts() -> None:
    """Make new Qwen3.5-MoE models build fused experts. Call BEFORE from_pretrained.

    Qwen3_5MoeSparseMoeBlock.__init__ resolves `Qwen3_5MoeExperts` from the module
    global, so rebinding it here swaps in the fused version for every MoE layer.
    """
    q35.Qwen3_5MoeExperts = Qwen3_5MoeFusedExperts
