"""Pure loss/span helpers for span-masked confab DPO (v0.4). No torch-model deps.

Mirrors src/model_lab/gemma4_unified/orpo_loss.py: the math lives in tiny functions
tested against autograd on CPU, so train_dpo.py can stay a thin driver.
"""

import math

import torch
import torch.nn.functional as F


def diff_span(a: list[int], b: list[int]) -> tuple[int, int, int, int]:
    """Maximal differing block of token-id lists a vs b after LCP + common suffix.
    Returns (a_start, a_end, b_start, b_end).
    Identical -> empty a-span (len(a),len(a),...)."""
    n, m = len(a), len(b)
    p = 0
    while p < n and p < m and a[p] == b[p]:
        p += 1
    s = 0
    while s < (n - p) and s < (m - p) and a[n - 1 - s] == b[m - 1 - s]:
        s += 1
    return (p, n - s, p, m - s)


def pair_spans(
    c_ids: list[int],
    r_ids: list[int],
    source: str,
    span_mask: bool,
    route_by_source: bool,
) -> tuple[str, tuple[int, int] | None, tuple[int, int] | None]:
    """Route a pair to span-masked or full-response loss (v0.5 dual-population).

    route_by_source on: swap pairs are span-masked (drop when the diff is empty - not a
    usable minimal pair); every other source trains the full response (engagement pairs
    are cross-trajectory/low-CHES, where whole-response DPO is safe). route_by_source
    off: legacy v0.4 behavior - span_mask governs all pairs uniformly."""
    use_span = (source == "swap") if route_by_source else span_mask
    if not use_span:
        return "keep", None, None
    cs, ce, rs, re = diff_span(c_ids, r_ids)
    if ce <= cs or re <= rs:
        return "drop", None, None
    return "keep", (cs, ce), (rs, re)


def dpop_loss(
    pcv: "torch.Tensor",
    rc: float,
    prv: "torch.Tensor",
    rr: float,
    beta: float,
    dpop_lambda: float,
) -> "torch.Tensor":
    """DPOP loss on (span-restricted) logps. pcv,prv tensors; rc,rr floats."""
    margin = beta * ((pcv - rc) - (prv - rr))
    anchor = dpop_lambda * F.relu(torch.as_tensor(rc, dtype=pcv.dtype) - pcv)
    return -F.logsigmoid(margin) + anchor


def dpop_coeffs(
    pcv: float, rc: float, prv: float, rr: float, beta: float, dpop_lambda: float
) -> tuple[float, float]:
    """Separate-backward coeffs (chosen, rejected) before grad_accum division.
    chosen = d L/d pcv, rejected = d L/d prv."""
    m = beta * ((pcv - rc) - (prv - rr))
    g = beta * (1.0 / (1.0 + math.exp(-m)) - 1.0)  # d(-logsigmoid)/d pcv
    anchor = dpop_lambda if pcv < rc else 0.0  # d(lambda*relu(rc-pcv))/d pcv = -anchor
    return (g - anchor, -g)
