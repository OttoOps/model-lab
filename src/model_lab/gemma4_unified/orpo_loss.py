"""Pure ORPO loss (Hong et al.) as a function of two scalar sequence log-probs.

ORPO is reference-model-free: the loss depends only on the policy's own
length-normalized log-probs of the chosen and rejected completions. Keeping it
pure (scalars in, scalar out) lets it be unit-tested without loading a model,
and lets train_orpo.py reuse the DPO separate-backward trick via orpo_coeffs.
"""

import torch
import torch.nn.functional as F


def _log_odds(lp: "torch.Tensor") -> "torch.Tensor":
    """log(P/(1-P)) for log-prob lp = log P. Stable via log1p(-exp). lp must be < 0."""
    lp = lp.clamp(max=-1e-6)  # guard exp(lp) -> 1.0 (P -> 1) which would diverge
    return lp - torch.log1p(-torch.exp(lp))


def orpo_loss(
    s_c: "torch.Tensor", s_r: "torch.Tensor", len_c: int, len_r: int, lam: float
) -> "torch.Tensor":
    """ORPO loss. s_c, s_r are SUM completion log-probs (tensors); len_* are token
    counts."""
    lpc = s_c / len_c
    lpr = s_r / len_r
    l_or = -F.logsigmoid(_log_odds(lpc) - _log_odds(lpr))
    l_nll = -lpc
    return l_nll + lam * l_or


def orpo_coeffs(
    s_c: float, s_r: float, len_c: int, len_r: int, lam: float
) -> tuple[float, float]:
    """Return (dL/ds_c, dL/ds_r) as Python floats, for the separate-backward step."""
    sc = torch.tensor(float(s_c), requires_grad=True)
    sr = torch.tensor(float(s_r), requires_grad=True)
    orpo_loss(sc, sr, len_c, len_r, lam).backward()
    return sc.grad.item(), sr.grad.item()
