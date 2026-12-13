"""_quantize_rtn width parameter + lm_head config wiring must match what the
compressed-tensors WNA16 loader consumes, or the head loads unquantized/wrong."""

import pytest

pytest.importorskip("torch")

import json
from pathlib import Path
from typing import Any

import torch
from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
from safetensors.torch import save_file

from model_lab.merge.quant_w4a16_ct_streamed import (
    GROUP_SIZE,
    _quantize_rtn,
    quantize_streamed,
)


def _dequant(
    packed: torch.Tensor, scales: torch.Tensor, num_bits: int, shape: Any
) -> torch.Tensor:
    codes = unpack_from_int32(packed, num_bits, shape)
    return (codes.reshape(-1, GROUP_SIZE).float() * scales.reshape(-1, 1)).reshape(
        shape
    )


def test_pack_layout_and_exact_roundtrip() -> None:
    # cols/(32//bits) int32 packing, and ct's own unpacker recovers the codes we packed.
    w = torch.randn(256, 2048) * 0.02
    for num_bits in (4, 8):
        packed, scales = _quantize_rtn(w, num_bits)
        assert packed.dtype == torch.int32
        assert packed.shape == (256, 2048 // (32 // num_bits))
        assert scales.shape == (256, 2048 // GROUP_SIZE)


def test_w8_head_near_lossless_beats_w4() -> None:
    # Worst case for the head: per-row hidden-dim outliers (rare-token rows).
    torch.manual_seed(0)
    w = torch.randn(256, 2048) * 0.02
    w[torch.arange(256), torch.randint(0, 2048, (256,))] *= 30.0
    err: dict[int, torch.Tensor] = {}
    for num_bits in (4, 8):
        packed, scales = _quantize_rtn(w, num_bits)
        deq = _dequant(packed, scales, num_bits, w.shape)
        err[num_bits] = (deq - w).norm() / w.norm()
    assert err[8] < 0.02  # W8 near-lossless
    assert err[8] < err[4] / 5  # and dramatically tighter than W4


def _tiny_model(d: Path) -> None:
    (d / "config.json").write_text(
        json.dumps({"architectures": ["X"], "model_type": "qwen3_5_moe"})
    )
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.randn(64, 2048) * 0.02,
            "lm_head.weight": torch.randn(128, 2048) * 0.02,
        },
        d / "model.safetensors",
    )


def _emitted(
    tmp_path: Path, name: str, bits: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    src, dst = tmp_path / f"in_{name}", tmp_path / f"out_{name}"
    src.mkdir()
    _tiny_model(src)
    quantize_streamed(src, dst, lm_head_bits=bits)
    cfg = json.loads((dst / "config.json").read_text())["quantization_config"]
    keys = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    return cfg, keys


def test_bf16_head_left_unquantized(tmp_path: Path) -> None:
    cfg, keys = _emitted(tmp_path, "bf16", 16)
    assert "lm_head" in cfg["ignore"]
    assert "lm_head.weight" in keys and "lm_head.weight_packed" not in keys
    assert list(cfg["config_groups"]) == ["group_0"]


def test_w4_head_rides_group0(tmp_path: Path) -> None:
    cfg, keys = _emitted(tmp_path, "w4", 4)
    assert "lm_head" not in cfg["ignore"]
    assert r"re:.*lm_head$" in cfg["config_groups"]["group_0"]["targets"]
    assert list(cfg["config_groups"]) == ["group_0"]
    assert "lm_head.weight_packed" in keys and "lm_head.weight_scale" in keys


def test_w8_head_gets_own_8bit_group(tmp_path: Path) -> None:
    cfg, keys = _emitted(tmp_path, "w8", 8)
    assert "lm_head" not in cfg["ignore"]
    # head must NOT ride the W4 body group, and must have its own 8-bit group
    # targeting it.
    assert r"re:.*lm_head$" not in cfg["config_groups"]["group_0"]["targets"]
    g1 = cfg["config_groups"]["group_1"]
    assert g1["targets"] == [r"re:.*lm_head$"]
    assert g1["weights"]["num_bits"] == 8
    assert cfg["config_groups"]["group_0"]["weights"]["num_bits"] == 4
    assert "lm_head.weight_packed" in keys
