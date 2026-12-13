from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gguf")

from gguf import GGUFWriter  # noqa: E402

from model_lab.weights_lab import bytemap  # noqa: E402
from model_lab.weights_lab.bytemap import build_bytemap, render  # noqa: E402
from model_lab.weights_lab.profiles import (  # noqa: E402
    Override,
    Profile,
    parse_override_tensor,
    profile_from_flags,
)

ARCH = "qwen4exp"
N_EMBD = 8
N_VOCAB = 10
N_EXPERT = 4
N_FF = 4
PLE_DIM = 4
PLE_ROWS = 12
ATTN_Q = np.arange(N_EMBD * N_EMBD, dtype=np.float32).reshape(N_EMBD, N_EMBD)


def _write(
    path: Path,
    tensors: dict[str, np.ndarray],
    meta: bool,
    declared: int | None = None,
    arch: str = ARCH,
    split: tuple[int, int] | None = None,
) -> None:
    writer = GGUFWriter(path, arch)
    if split is not None:
        writer.add_uint16("split.no", split[0])
        writer.add_uint16("split.count", split[1])
    if declared is not None:
        writer.add_uint32("split.tensors.count", declared)
    if meta:
        writer.add_uint32(f"{ARCH}.block_count", 3)
        writer.add_uint32(f"{ARCH}.nextn_predict_layers", 1)
        writer.add_uint32(f"{ARCH}.expert_count", N_EXPERT)
        writer.add_uint32(f"{ARCH}.expert_used_count", 2)
        writer.add_uint32(f"{ARCH}.ple.ngram_size", 3)
        writer.add_uint32(f"{ARCH}.ple.heads_per_ngram", 2)
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def model(tmp_path: Path) -> list[Path]:
    f32 = np.float32
    main: dict[str, np.ndarray] = {
        "token_embd.weight": np.zeros((N_VOCAB, N_EMBD), f32),
        "output.weight": np.zeros((N_VOCAB, N_EMBD), np.float16),
        "blk.0.attn_q.weight": ATTN_Q,
        "blk.0.ffn_gate_inp.weight": np.zeros((N_EXPERT, N_EMBD), f32),
        "blk.0.ffn_gate_exps.weight": np.zeros((N_EXPERT, N_FF, N_EMBD), f32),
        "blk.0.ffn_down_exps.weight": np.zeros((N_EXPERT, N_EMBD, N_FF), f32),
        "blk.0.ffn_up_shexp.weight": np.zeros((N_FF, N_EMBD), f32),
        "blk.1.ffn_up_exps.weight": np.zeros((N_EXPERT, N_FF, N_EMBD), f32),
        "blk.2.nextn.eh_proj.weight": np.zeros((N_EMBD, 2 * N_EMBD), f32),
        "blk.2.ffn_up_exps.weight": np.zeros((N_EXPERT, N_FF, N_EMBD), f32),
    }
    engram = {"per_layer_token_embd.weight": np.zeros((PLE_ROWS, PLE_DIM), f32)}
    paths = [tmp_path / "model_lab.rlm.main.gguf", tmp_path / "engram.gguf"]
    _write(paths[0], main, meta=True, declared=len(main) + len(engram))
    _write(paths[1], engram, meta=False)
    return paths


def _profile(*flags: str) -> Profile:
    return profile_from_flags("test", "test", flags)


def test_bytes_per_token_rules(model: list[Path]) -> None:
    bm = build_bytemap(model, _profile("-ngl", "99"))
    rec = {r.name: r for r in bm.tensors}
    exps_bytes = N_EXPERT * N_FF * N_EMBD * 4

    assert bm.shape.ple_rows_per_token == 4
    assert rec["blk.0.ffn_gate_exps.weight"].n_bytes == exps_bytes
    assert (
        rec["blk.0.ffn_gate_exps.weight"].bytes_per_token == exps_bytes * 2 // N_EXPERT
    )
    assert rec["blk.0.ffn_gate_exps.weight"].read_rule == "routed-expert"
    assert rec["blk.0.ffn_up_shexp.weight"].bytes_per_token == N_FF * N_EMBD * 4
    assert rec["blk.0.ffn_gate_inp.weight"].bytes_per_token == N_EXPERT * N_EMBD * 4
    assert rec["output.weight"].bytes_per_token == N_VOCAB * N_EMBD * 2
    assert rec["token_embd.weight"].bytes_per_token == N_EMBD * 4
    assert rec["per_layer_token_embd.weight"].bytes_per_token == 4 * PLE_DIM * 4
    assert rec["per_layer_token_embd.weight"].file == str(model[1])


def test_data_offsets_point_at_tensor_bytes(model: list[Path]) -> None:
    bm = build_bytemap(model, _profile("-ngl", "99"))
    raw = model[0].read_bytes()
    rec = {r.name: r for r in bm.tensors}["blk.0.attn_q.weight"]
    assert rec.data_offset + rec.n_bytes <= len(raw)
    assert raw[rec.data_offset : rec.data_offset + rec.n_bytes] == ATTN_Q.tobytes()


def test_mtp_block_not_loaded_unless_profile_loads_it(model: list[Path]) -> None:
    rec = {r.name: r for r in build_bytemap(model, _profile("-ngl", "99")).tensors}
    for name in ("blk.2.nextn.eh_proj.weight", "blk.2.ffn_up_exps.weight"):
        assert rec[name].placement == "not-loaded"
        assert rec[name].bytes_per_token == 0
        assert rec[name].component == "mtp_block"

    with_mtp = {
        r.name: r
        for r in build_bytemap(
            model, _profile("-ngl", "99", "--spec-type", "draft-mtp")
        ).tensors
    }
    assert with_mtp["blk.2.nextn.eh_proj.weight"].placement == "GPU"
    assert with_mtp["blk.2.nextn.eh_proj.weight"].bytes_per_token > 0


def test_placement_defaults_and_overrides(model: list[Path]) -> None:
    rec = {r.name: r for r in build_bytemap(model, _profile("-ngl", "99")).tensors}
    assert rec["token_embd.weight"].placement == "CPU"
    assert rec["per_layer_token_embd.weight"].placement == "CPU"
    assert rec["blk.0.attn_q.weight"].placement == "GPU"
    assert rec["output.weight"].placement == "GPU"

    served = build_bytemap(
        model,
        _profile(
            "-ngl", "99", "-ot", r"^token_embd\.weight$=CUDA0,per_layer_token_embd=CPU"
        ),
    )
    rec = {r.name: r for r in served.tensors}
    assert rec["token_embd.weight"].placement == "GPU"
    assert rec["per_layer_token_embd.weight"].placement == "CPU"


def test_n_gpu_layers_counts_from_the_top(model: list[Path]) -> None:
    rec = {r.name: r for r in build_bytemap(model, _profile("-ngl", "2")).tensors}
    assert rec["blk.0.attn_q.weight"].placement == "CPU"
    assert rec["blk.1.ffn_up_exps.weight"].placement == "CPU"
    assert rec["output.weight"].placement == "GPU"

    rec = {r.name: r for r in build_bytemap(model, _profile("-ngl", "0")).tensors}
    assert rec["output.weight"].placement == "CPU"


def test_n_cpu_moe_moves_only_early_experts(model: list[Path]) -> None:
    rec = {
        r.name: r
        for r in build_bytemap(model, _profile("-ngl", "99", "-ncmoe", "1")).tensors
    }
    assert rec["blk.0.ffn_gate_exps.weight"].placement == "CPU"
    assert rec["blk.0.ffn_down_exps.weight"].placement == "CPU"
    assert rec["blk.0.ffn_up_shexp.weight"].placement == "GPU"
    assert rec["blk.1.ffn_up_exps.weight"].placement == "GPU"


def test_totals_add_up(model: list[Path]) -> None:
    bm = build_bytemap(model, _profile("-ngl", "99"))
    t = bm.totals()
    assert t["file_bytes"] == sum(p.stat().st_size for p in model)
    assert (
        t["tensor_bytes"]
        == t["gpu_resident_bytes"] + t["cpu_resident_bytes"] + t["not_loaded_bytes"]
    )
    assert t["bytes_per_token"] == t["gpu_bytes_per_token"] + t["cpu_bytes_per_token"]
    assert t["cpu_bytes_per_token"] == N_EMBD * 4 + 4 * PLE_DIM * 4
    by_component = bm.breakdown("component")
    assert sum(g.bytes for g in by_component) == t["tensor_bytes"]
    assert (
        sum(g.gpu_bytes_per_token + g.cpu_bytes_per_token for g in by_component)
        == t["bytes_per_token"]
    )


def test_render_is_deterministic_json(model: list[Path]) -> None:
    profile = _profile("-ngl", "99")
    first = render(build_bytemap(model, profile, "m"))
    assert first == render(build_bytemap(model, profile, "m"))
    data = json.loads(first[0])
    assert data["totals"]["bytes_per_token"] == sum(
        t["bytes_per_token"] for t in data["tensors"]
    )
    assert "## Totals" in first[1]


def test_cli_writes_then_checks(model: list[Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    args = [
        *map(str, model),
        "--profile",
        "serve-262k",
        "--out-dir",
        str(out),
        "--name",
        "m",
    ]
    assert bytemap.main(args) == 0
    assert bytemap.main([*args, "--check"]) == 0
    (out / "m.md").write_text("stale\n")
    assert bytemap.main([*args, "--check"]) == 1


def test_expert_count_mismatch_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.gguf"
    tensors = {
        "output.weight": np.zeros((N_VOCAB, N_EMBD), np.float32),
        "blk.0.ffn_gate_exps.weight": np.zeros((3, N_FF, N_EMBD), np.float32),
    }
    _write(path, tensors, meta=True)
    with pytest.raises(ValueError, match="experts"):
        build_bytemap([path], _profile("-ngl", "99"))


def test_override_parsing() -> None:
    assert parse_override_tensor("a=CUDA0,b=CPU") == [
        Override("a", "GPU"),
        Override("b", "CPU"),
    ]
    with pytest.raises(ValueError):
        parse_override_tensor("a=NPU")
    with pytest.raises(ValueError):
        profile_from_flags("p", "s", ["--ctx-size", "10"])


def test_missing_shard_is_an_error(model: list[Path]) -> None:
    with pytest.raises(ValueError, match="a shard is missing"):
        build_bytemap(model[:1], _profile("-ngl", "99"))


def test_tied_embeddings_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "tied.gguf"
    _write(
        path, {"token_embd.weight": np.zeros((N_VOCAB, N_EMBD), np.float32)}, meta=True
    )
    with pytest.raises(ValueError, match="tied embeddings"):
        build_bytemap([path], _profile("-ngl", "99"))


def test_unsupported_architecture_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "other.gguf"
    _write(
        path,
        {"output.weight": np.zeros((N_VOCAB, N_EMBD), np.float32)},
        meta=False,
        arch="qwen3",
    )
    with pytest.raises(ValueError, match="not modelled"):
        build_bytemap([path], _profile("-ngl", "99"))


def test_spec_type_list_and_host_buffers() -> None:
    assert profile_from_flags(
        "p", "s", ["-ngl", "1", "--spec-type", "draft-dflash2,draft-mtp"]
    ).load_mtp
    assert not profile_from_flags(
        "p", "s", ["-ngl", "1", "--spec-type", "draft-dflash2"]
    ).load_mtp
    assert parse_override_tensor("a=CUDA_Host") == [Override("a", "CPU")]


def test_split_without_tensor_count_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "split.gguf"
    writer = GGUFWriter(path, ARCH)
    writer.add_uint16("split.count", 2)
    writer.add_uint32(f"{ARCH}.block_count", 1)
    writer.add_tensor("output.weight", np.zeros((N_VOCAB, N_EMBD), np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(ValueError, match="no split.tensors.count"):
        build_bytemap([path], _profile("-ngl", "99"))


def test_spec_type_none_wins() -> None:
    assert not profile_from_flags(
        "p", "s", ["-ngl", "1", "--spec-type", "draft-mtp,none"]
    ).load_mtp


def _split_pair(tmp_path: Path, numbers: tuple[int, int]) -> list[Path]:
    first = {
        "output.weight": np.zeros((N_VOCAB, N_EMBD), np.float32),
        "blk.0.attn_q.weight": ATTN_Q,
    }
    second = {"blk.1.attn_q.weight": ATTN_Q}
    paths = [tmp_path / "a.gguf", tmp_path / "b.gguf"]
    _write(paths[0], first, meta=True, declared=3, split=(numbers[0], 2))
    _write(paths[1], second, meta=False, split=(numbers[1], 2))
    return paths


def test_split_numbering_is_checked(tmp_path: Path) -> None:
    build_bytemap(_split_pair(tmp_path, (0, 1)), _profile("-ngl", "99"))
    with pytest.raises(ValueError, match="split.no 1, expected 0"):
        build_bytemap(_split_pair(tmp_path, (1, 0)), _profile("-ngl", "99"))
    with pytest.raises(ValueError, match="split.no 0, expected 1"):
        build_bytemap(_split_pair(tmp_path, (0, 0)), _profile("-ngl", "99"))


def test_external_ple_table_skips_numbering(tmp_path: Path) -> None:
    first = {
        "output.weight": np.zeros((N_VOCAB, N_EMBD), np.float32),
        "blk.0.attn_q.weight": ATTN_Q,
    }
    engram = {"per_layer_token_embd.weight": np.zeros((PLE_ROWS, PLE_DIM), np.float32)}
    paths = [tmp_path / "a.gguf", tmp_path / "engram.gguf"]
    _write(paths[0], first, meta=True, declared=3, split=(0, 2))
    _write(paths[1], engram, meta=False, split=(0, 1))
    build_bytemap(paths, _profile("-ngl", "99"))
