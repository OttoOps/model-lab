import pytest

pytest.importorskip("torch")

import math

import torch

from model_lab.gemma4_unified.confab_dpo_loss import diff_span, dpop_coeffs, dpop_loss


def _vanilla_g(pcv: float, rc: float, prv: float, rr: float, beta: float) -> float:
    m = beta * ((pcv - rc) - (prv - rr))
    return beta * (1.0 / (1.0 + math.exp(-m)) - 1.0)


def test_diff_span_single_token_swap() -> None:
    # shared prefix [1,2,3], differing middle (4 vs 9), shared suffix [5,6]
    a = [1, 2, 3, 4, 5, 6]
    b = [1, 2, 3, 9, 5, 6]
    assert diff_span(a, b) == (3, 4, 3, 4)


def test_diff_span_multitoken_and_unequal_lengths() -> None:
    a = [1, 2, 7, 7, 8, 9]  # differing block len 2 [7,7]
    b = [1, 2, 3, 8, 9]  # differing block len 1 [3]
    assert diff_span(a, b) == (2, 4, 2, 3)


def test_diff_span_identical_returns_empty() -> None:
    a = [1, 2, 3]
    assert diff_span(a, a) == (3, 3, 3, 3)


def test_diff_span_repeated_token_overlap() -> None:
    # shared prefix [1,2], differing middle a[2:3]=[2], b[2:2]=[], shared suffix [3]
    a = [1, 2, 2, 3]
    b = [1, 2, 3]
    assert diff_span(a, b) == (2, 3, 2, 2)

    # shared prefix [1,1], differing middle a[2:3]=[1], b[2:2]=[], no shared suffix
    a = [1, 1, 1]
    b = [1, 1]
    assert diff_span(a, b) == (2, 3, 2, 2)


def test_diff_span_empty_list() -> None:
    # a empty: no common prefix/suffix, differing a[0:0]=[], b[0:2]=[1,2]
    a: list[int] = []
    b = [1, 2]
    assert diff_span(a, b) == (0, 0, 0, 2)

    # b empty: no common prefix/suffix, differing a[0:2]=[1,2], b[0:0]=[]
    a = [1, 2]
    b = []
    assert diff_span(a, b) == (0, 2, 0, 0)


def test_dpop_coeffs_match_autograd_anchor_active() -> None:
    # chosen dropped below ref (pcv < rc) -> anchor fires
    pcv, rc, prv, rr, beta, lam = -14.0, -10.0, -30.0, -28.0, 0.1, 0.5
    tc = torch.tensor(pcv, requires_grad=True)
    tr = torch.tensor(prv, requires_grad=True)
    dpop_loss(tc, rc, tr, rr, beta, lam).backward()
    g_c, g_r = dpop_coeffs(pcv, rc, prv, rr, beta, lam)
    assert abs(g_c - tc.grad.item()) < 1e-5
    assert abs(g_r - tr.grad.item()) < 1e-5


def test_dpop_coeffs_match_autograd_anchor_inactive() -> None:
    # chosen above ref (pcv > rc) -> anchor contributes 0
    pcv, rc, prv, rr, beta, lam = -8.0, -10.0, -30.0, -28.0, 0.1, 0.5
    tc = torch.tensor(pcv, requires_grad=True)
    tr = torch.tensor(prv, requires_grad=True)
    dpop_loss(tc, rc, tr, rr, beta, lam).backward()
    g_c, g_r = dpop_coeffs(pcv, rc, prv, rr, beta, lam)
    assert abs(g_c - tc.grad.item()) < 1e-5
    assert abs(g_r - tr.grad.item()) < 1e-5


def test_dpop_lambda_zero_equals_vanilla_dpo() -> None:
    pcv, rc, prv, rr, beta = -14.0, -10.0, -30.0, -28.0, 0.1
    g_c, g_r = dpop_coeffs(pcv, rc, prv, rr, beta, 0.0)
    g = _vanilla_g(pcv, rc, prv, rr, beta)
    assert abs(g_c - g) < 1e-9 and abs(g_r - (-g)) < 1e-9


def test_anchor_reduces_loss_when_chosen_rises() -> None:
    # raising pcv toward rc lowers the anchor penalty
    hi = dpop_loss(
        torch.tensor(-9.0), -10.0, torch.tensor(-30.0), -28.0, 0.1, 0.5
    ).item()
    lo = dpop_loss(
        torch.tensor(-14.0), -10.0, torch.tensor(-30.0), -28.0, 0.1, 0.5
    ).item()
    assert hi < lo


def test_train_dpo_parser_new_flags_default_off() -> None:
    from model_lab.gemma4_unified.train_dpo import make_parser

    ap = make_parser()
    assert ap.get_default("span_mask") is False
    assert ap.get_default("dpop_lambda") == 0.0
    assert ap.get_default("fdpo_margin") is False


def test_coeffs_reproduce_legacy_g_path() -> None:
    # the exact arithmetic train_dpo used before: g = beta*(sigmoid(margin)-1)
    import math

    pcv, rc, prv, rr, beta = -12.0, -10.0, -30.0, -25.0, 0.1
    margin = beta * ((pcv - rc) - (prv - rr))
    legacy_g = beta * (1.0 / (1.0 + math.exp(-margin)) - 1.0)
    g_c, g_r = dpop_coeffs(pcv, rc, prv, rr, beta, 0.0)
    assert abs(g_c - legacy_g) < 1e-12 and abs(g_r + legacy_g) < 1e-12


def test_pair_spans_routing_swap_gets_span() -> None:
    from model_lab.gemma4_unified.confab_dpo_loss import pair_spans

    c, r = [1, 2, 3, 9, 4], [1, 2, 3, 7, 4]
    act, cs, rs = pair_spans(c, r, "swap", span_mask=True, route_by_source=True)
    assert act == "keep" and cs == (3, 4) and rs == (3, 4)


def test_pair_spans_routing_engagement_gets_full_response() -> None:
    from model_lab.gemma4_unified.confab_dpo_loss import pair_spans

    c, r = [1, 2, 3, 9, 4], [1, 5, 6]
    act, cs, rs = pair_spans(c, r, "engagement", span_mask=True, route_by_source=True)
    assert act == "keep" and cs is None and rs is None


def test_pair_spans_swap_empty_diff_drops() -> None:
    from model_lab.gemma4_unified.confab_dpo_loss import pair_spans

    c = r = [1, 2, 3]
    act, _, _ = pair_spans(c, r, "swap", span_mask=True, route_by_source=True)
    assert act == "drop"


def test_pair_spans_legacy_parity_no_routing() -> None:
    from model_lab.gemma4_unified.confab_dpo_loss import pair_spans

    # route_by_source off: source is IGNORED, span_mask governs (v0.4 behavior)
    c, r = [1, 2, 3, 9, 4], [1, 2, 3, 7, 4]
    act, cs, rs = pair_spans(c, r, "engagement", span_mask=True, route_by_source=False)
    assert act == "keep" and cs == (3, 4)
    act, cs, rs = pair_spans(c, r, "swap", span_mask=False, route_by_source=False)
    assert act == "keep" and cs is None and rs is None
