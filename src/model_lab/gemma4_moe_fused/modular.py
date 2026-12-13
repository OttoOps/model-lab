"""Drop-in fused replacement for transformers' Gemma4TextExperts.

transformers' Gemma4TextExperts stores experts as bare 3D nn.Parameters (gate_up_proj
(E, 2I, H), down_proj (E, H, I)) and loops over experts. bitsandbytes 4-bit only
quantizes nn.Linear, so those Parameters stay bf16 (~34GB) and overflow a 32GB GPU. We
swap them for two MoeFusedLinear modules (grouped-GEMM, nf4-quantizable), keeping
gemma's exact math: fused gate+up -> chunk -> act(gate)*up -> down, weighted by the
router's top-k weights. Router and dense MLP are untouched. See
docs/blog/moe-4bit-port.md.
"""

from typing import TYPE_CHECKING

import torch
import transformers.models.gemma4.modeling_gemma4 as g4
from torch import nn
from transformers.activations import ACT2FN
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts

from ._kernels import MoeFusedLinear, get_expert_offsets_and_idx

if TYPE_CHECKING:
    from transformers import Gemma4TextConfig


class Gemma4MoeFusedExperts(Gemma4TextExperts):  # type: ignore[misc]  # transformers resolves as Any
    """Same interface as Gemma4TextExperts, but quantizable and grouped-GEMM driven."""

    def __init__(self, config: "Gemma4TextConfig") -> None:
        # Skip Gemma4TextExperts.__init__ (it allocates the bare 3D Parameters we are
        # replacing).
        nn.Module.__init__(self)
        # The v5 @use_experts_implementation wrapper normally stashes config on the
        # module; we bypass that wrapper (our own forward), so set it here in case
        # anything reads experts.config.
        self.config = config
        self.num_experts = config.num_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        # gemma fuses gate+up into one tensor (out = 2*I); these names match the
        # checkpoint keys (after the rename in convert.py appends `.weight`).
        self.gate_up_proj = MoeFusedLinear(
            self.hidden_dim, 2 * self.intermediate_dim, self.num_experts
        )
        self.down_proj = MoeFusedLinear(
            self.intermediate_dim, self.hidden_dim, self.num_experts
        )
        self.act_fn = ACT2FN[config.hidden_activation]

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


def patch_gemma4_experts() -> None:
    """Make new Gemma4 models build fused experts. Call BEFORE from_pretrained.

    Gemma4TextDecoderLayer.__init__ resolves `Gemma4TextExperts` from the module global,
    so rebinding it here swaps in the fused version for every MoE layer.
    """
    g4.Gemma4TextExperts = Gemma4MoeFusedExperts
