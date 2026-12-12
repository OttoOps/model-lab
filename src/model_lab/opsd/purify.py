"""Purified OPSD target math.

Shen et al. arXiv:2607.02234, docs/research/opsd-pmi-paper.md.

All tensors are log-probs (or raw residuals) with vocab on the last dim.
"""

import torch
from torch import Tensor


def center_clip(residual: Tensor, c: float = 10.0) -> Tensor:
    """Mean-center over vocab, then tanh soft-clip to (-c, c).

    Paper eq. for clip_c(center(.)).
    """
    centered = residual - residual.mean(dim=-1, keepdim=True)
    return c * torch.tanh(centered / c)


def purified_logits(
    logp0: Tensor, logpT: Tensor, logpref: Tensor, beta: float = 1.0, c: float = 10.0
) -> Tensor:
    """Logits of the purified target.

    log pi_0 + (1/beta) clip_c(center(log pi_T - log pi_ref)). Softmax these to get
    P_target. When teacher == probe the residual centers to 0 and the target reduces
    to the base distribution.
    """
    return logp0 + center_clip(logpT - logpref, c) / beta


def jsd(logp: Tensor, logq: Tensor) -> Tensor:
    """Jensen-Shannon divergence per position (nats), from log-probs.

    Bounded by ln 2.
    """
    p, q = logp.exp(), logq.exp()
    m = 0.5 * (p + q)
    logm = m.clamp_min(1e-38).log()
    kl_pm = (p * (logp - logm)).sum(-1)
    kl_qm = (q * (logq - logm)).sum(-1)
    return 0.5 * (kl_pm + kl_qm)
