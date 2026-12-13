import pytest

pytest.importorskip("torch")

import torch

from model_lab.opsd.purify import center_clip, jsd, purified_logits


def test_center_clip_zero_mean_and_bounded() -> None:
    x = torch.randn(3, 50) * 30
    y = center_clip(x, c=10.0)
    assert torch.allclose(
        center_clip(x - x.mean(-1, keepdim=True), c=10.0), y, atol=1e-5
    )
    assert y.abs().max() < 10.0
    small = torch.randn(3, 50) * 0.01
    assert torch.allclose(
        center_clip(small), small - small.mean(-1, keepdim=True), atol=1e-4
    )


def test_purified_reduces_to_base_when_teacher_equals_probe() -> None:
    logp0 = torch.log_softmax(torch.randn(4, 100), -1)
    lt = torch.log_softmax(torch.randn(4, 100), -1)
    out = purified_logits(logp0, lt, lt)
    assert torch.allclose(torch.log_softmax(out, -1), logp0, atol=1e-5)


def test_jsd_properties() -> None:
    p = torch.log_softmax(torch.randn(5, 64), -1)
    q = torch.log_softmax(torch.randn(5, 64), -1)
    assert torch.allclose(jsd(p, p), torch.zeros(5), atol=1e-6)
    assert torch.allclose(jsd(p, q), jsd(q, p), atol=1e-6)
    # disjoint distributions -> ln 2
    a = torch.full((1, 4), -100.0)
    a[0, 0] = 0.0
    b = torch.full((1, 4), -100.0)
    b[0, 1] = 0.0
    a, b = torch.log_softmax(a, -1), torch.log_softmax(b, -1)
    assert torch.allclose(jsd(a, b), torch.tensor([0.6931]), atol=1e-3)
