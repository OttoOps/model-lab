"""Validate the pure KTO loss/gradient scalar against finite differences.

The hand-rolled KTO port (src/model_lab/gemma4_unified/train_kto.py) feeds
`g = dL/dh` into (policy_logp * g).backward(). A sign or factor error there
silently trains the wrong direction, so pin it numerically.
"""

import pytest

pytest.importorskip("bitsandbytes")

import math

from model_lab.gemma4_unified.train_kto import (
    imbalance_warning,
    kto_loss_and_grad,
    shuffle_examples,
)


def _loss(h: float, kl: float, label: bool, beta: float, wd: float, wu: float) -> float:
    if label:
        v = 1.0 / (1.0 + math.exp(-beta * (h - kl)))
        return wd * (1.0 - v)
    v = 1.0 / (1.0 + math.exp(-beta * (kl - h)))
    return wu * (1.0 - v)


def test_grad_matches_finite_difference() -> None:
    beta, wd, wu, eps = 0.1, 2.5, 1.0, 1e-5
    for label in (True, False):
        for h in (-3.0, -0.5, 0.0, 0.5, 3.0):
            for kl in (0.0, 0.4, 1.0):
                _, g = kto_loss_and_grad(h, kl, label, beta, wd, wu)
                num = (
                    _loss(h + eps, kl, label, beta, wd, wu)
                    - _loss(h - eps, kl, label, beta, wd, wu)
                ) / (2 * eps)
                assert abs(g - num) < 1e-4, (
                    f"label={label} h={h} kl={kl}: g={g} num={num}"
                )


def test_loss_direction() -> None:
    beta, wd, wu = 0.1, 1.0, 1.0
    # desirable: grounding above the reference point -> low loss; below -> high loss
    lo, _ = kto_loss_and_grad(5.0, 0.0, True, beta, wd, wu)
    hi, _ = kto_loss_and_grad(-5.0, 0.0, True, beta, wd, wu)
    assert lo < hi
    # undesirable: below reference -> low loss; above -> high loss
    lo2, _ = kto_loss_and_grad(-5.0, 0.0, False, beta, wd, wu)
    hi2, _ = kto_loss_and_grad(5.0, 0.0, False, beta, wd, wu)
    assert lo2 < hi2


def test_grad_descent_sign() -> None:
    """Gradient descent on g must move h toward the low-loss side."""
    beta = 0.1
    # desirable with h below KL: loss decreases as h increases -> dL/dh < 0
    _, g = kto_loss_and_grad(-2.0, 0.0, True, beta, 1.0, 1.0)
    assert g < 0
    # undesirable with h above KL: loss decreases as h decreases -> dL/dh > 0
    _, g = kto_loss_and_grad(2.0, 0.0, False, beta, 1.0, 1.0)
    assert g > 0


def test_shuffle_is_deterministic_permutation() -> None:
    """Resume safety: same data + same seed MUST reproduce the same order, because
    checkpointed ref_logps are index-aligned to the shuffled order."""
    data = list(range(100))
    a = shuffle_examples(list(data), 42)
    b = shuffle_examples(list(data), 42)
    assert a == b
    assert sorted(a) == data
    assert a != data  # actually permutes file order


def test_shuffle_seed_changes_order() -> None:
    data = list(range(100))
    assert shuffle_examples(list(data), 42) != shuffle_examples(list(data), 43)


def test_shuffle_negative_seed_is_noop() -> None:
    data = list(range(10))
    assert shuffle_examples(list(data), -1) == data


def test_imbalance_warning_fires_on_default_weights() -> None:
    """Ethayarajh Eq 9 wants w_D*n_D/(w_U*n_U) in [1, 3/2]; the 1.0/1.0 defaults on
    1:9-imbalanced data silently underweight desirable -> must warn loudly."""
    msg = imbalance_warning(209, 1744, 1.0, 1.0)
    assert msg is not None and "desirable-weight" in msg
    assert "8.34" in msg and "12.52" in msg  # the corrective window for this data


def test_imbalance_warning_silent_when_weighted_into_window() -> None:
    assert imbalance_warning(209, 1744, 10.0, 1.0) is None
    assert imbalance_warning(100, 100, 1.0, 1.0) is None
