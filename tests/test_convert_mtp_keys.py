"""_new_key must produce exactly the layout vLLM's Qwen3_5MoeMTP loader consumes."""

import pytest

pytest.importorskip("torch")

from model_lab.qwen35_moe_fused.convert import _new_key

# Real keys from Qwen/Qwen3.6-35B-A3B model.safetensors.index.json @ 995ad96.
BODY = "model.language_model.layers.0.self_attn.q_proj.weight"
BODY_EXPERTS = "model.language_model.layers.0.mlp.experts.gate_up_proj"
VISION = "model.visual.blocks.0.attn.qkv.weight"
MTP_FC = "mtp.fc.weight"
MTP_EXPERTS = "mtp.layers.0.mlp.experts.gate_up_proj"
MTP_DOWN = "mtp.layers.0.mlp.experts.down_proj"
MTP_ATTN = "mtp.layers.0.self_attn.q_proj.weight"


def test_vision_always_dropped() -> None:
    assert _new_key(VISION) is None
    assert _new_key(VISION, keep_mtp=True) is None


def test_mtp_dropped_by_default() -> None:
    for k in (MTP_FC, MTP_EXPERTS, MTP_ATTN):
        assert _new_key(k) is None


def test_body_unaffected_by_keep_mtp() -> None:
    for keep in (False, True):
        assert _new_key(BODY, keep_mtp=keep) == "model.layers.0.self_attn.q_proj.weight"
        assert _new_key(BODY_EXPERTS, keep_mtp=keep) == (
            "model.layers.0.mlp.experts.gate_up_proj.weight"
        )


def test_mtp_kept_verbatim_not_reprefixed() -> None:
    # `mtp.` is a sibling of `model.`, so the text-tower rewrite must not touch it.
    assert _new_key(MTP_FC, keep_mtp=True) == "mtp.fc.weight"
    assert _new_key(MTP_ATTN, keep_mtp=True) == "mtp.layers.0.self_attn.q_proj.weight"


def test_mtp_experts_get_weight_suffix() -> None:
    # The suffix is what routes them through the quantizer's unfuse path, yielding the
    # per-expert keys Qwen3_5MoeMTP.load_weights expects after `mtp.` -> `model.`.
    assert _new_key(MTP_EXPERTS, keep_mtp=True) == (
        "mtp.layers.0.mlp.experts.gate_up_proj.weight"
    )
    assert (
        _new_key(MTP_DOWN, keep_mtp=True) == "mtp.layers.0.mlp.experts.down_proj.weight"
    )
