import pytest

pytest.importorskip("torch")

import math

import torch

from model_lab.gemma4_unified.orpo_loss import orpo_coeffs, orpo_loss


def _ref_loss(s_c: float, s_r: float, Lc: int, Lr: int, lam: float) -> float:
    """Independent reference: plain-Python ORPO loss, length-normalized."""
    lpc = min(s_c / Lc, -1e-6)  # mirror production clamp: guard P -> 1 (log of 0)
    lpr = min(s_r / Lr, -1e-6)
    lo_c = lpc - math.log(1.0 - math.exp(lpc))
    lo_r = lpr - math.log(1.0 - math.exp(lpr))
    l_or = -math.log(1.0 / (1.0 + math.exp(-(lo_c - lo_r))))
    return -lpc + lam * l_or


def test_loss_matches_reference() -> None:
    s_c, s_r, Lc, Lr, lam = -12.0, -30.0, 20, 18, 0.1
    got = orpo_loss(torch.tensor(s_c), torch.tensor(s_r), Lc, Lr, lam).item()
    assert abs(got - _ref_loss(s_c, s_r, Lc, Lr, lam)) < 1e-4


def test_prefers_chosen_lowers_loss() -> None:
    lam = 0.1
    worse = orpo_loss(torch.tensor(-25.0), torch.tensor(-30.0), 20, 18, lam).item()
    better = orpo_loss(torch.tensor(-12.0), torch.tensor(-30.0), 20, 18, lam).item()
    assert better < worse


def test_log_odds_clamp_keeps_loss_finite() -> None:
    # lpc == 0 (P -> 1) would diverge without the _log_odds clamp; assert it fires.
    assert torch.isfinite(
        orpo_loss(torch.tensor(0.0), torch.tensor(-30.0), 20, 18, 0.1)
    )


def test_coeffs_match_autograd() -> None:
    s_c, s_r, Lc, Lr, lam = -12.0, -30.0, 20, 18, 0.1
    sc = torch.tensor(s_c, requires_grad=True)
    sr = torch.tensor(s_r, requires_grad=True)
    orpo_loss(sc, sr, Lc, Lr, lam).backward()
    g_c, g_r = orpo_coeffs(s_c, s_r, Lc, Lr, lam)
    assert abs(g_c - sc.grad.item()) < 1e-5
    assert abs(g_r - sr.grad.item()) < 1e-5


def test_train_orpo_parser_defaults() -> None:
    from model_lab.gemma4_unified.train_orpo import make_parser

    ap = make_parser()
    assert ap.get_default("lam") == 0.1
    assert ap.get_default("data").endswith("stutter_pairs.json")
    # ORPO must NOT carry a DPO beta (reference-free)
    assert ap.get_default("beta") is None
