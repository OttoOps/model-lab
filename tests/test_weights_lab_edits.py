from __future__ import annotations

import gc
import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gguf")

from gguf import GGUFWriter  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402

from model_lab.weights_lab import edits, kquant  # noqa: E402
from model_lab.weights_lab.edits import (  # noqa: E402
    BlockChange,
    Editor,
    EditRefused,
    LowRank,
    set_sha256,
)
from model_lab.weights_lab.gguf_io import ProtectedFileError, ShardSet  # noqa: E402
from model_lab.weights_lab.hashing import sha256_file  # noqa: E402

Q = GGMLQuantizationType
ARCH = "qwen4exp"
N_EXPERT = 4
QUANTIZED = {
    "blk.0.ffn_gate_exps.weight": (Q.Q4_K, (N_EXPERT, 8, 512)),
    "blk.0.ffn_down_exps.weight": (Q.Q5_K, (N_EXPERT, 2, 256)),
    "output.weight": (Q.Q6_K, (6, 256)),
    "blk.0.attn_q.weight": (Q.Q8_0, (8, 64)),
}
GATE = "blk.0.ffn_gate_exps.weight"
ROUTER = "blk.0.ffn_gate_inp.weight"


def _raw(qtype: GGMLQuantizationType, shape: tuple[int, ...], seed: int) -> np.ndarray:
    block, size = GGML_QUANT_SIZES[qtype]
    byte_shape = (*shape[:-1], shape[-1] // block * size)
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, byte_shape, dtype=np.uint8)
    blocks = raw.reshape(-1, size)
    d = rng.uniform(1e-3, 1e-2, (blocks.shape[0], 2)).astype(np.float16)
    f16 = d.view(np.uint8).reshape(-1, 4)
    if qtype == Q.Q6_K:
        blocks[:, 208:210] = f16[:, 0:2]
    elif qtype == Q.Q8_0:
        blocks[:, 0:2] = f16[:, 0:2]
    else:
        blocks[:, 0:4] = f16
    return raw


def _write(
    path: Path, tensors: Mapping[str, tuple[np.ndarray, Q | None]], declared: int | None
) -> None:
    writer = GGUFWriter(path, ARCH)
    if declared is not None:
        writer.add_uint32("split.tensors.count", declared)
        writer.add_uint32(f"{ARCH}.block_count", 1)
        writer.add_uint32(f"{ARCH}.expert_count", N_EXPERT)
        writer.add_uint32(f"{ARCH}.expert_used_count", 2)
        writer.add_uint32(f"{ARCH}.ple.ngram_size", 3)
        writer.add_uint32(f"{ARCH}.ple.heads_per_ngram", 2)
    for name, (data, qtype) in tensors.items():
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def model(tmp_path: Path) -> tuple[Path, Path]:
    main: dict[str, tuple[np.ndarray, Q | None]] = {
        name: (_raw(qtype, shape, i), qtype)
        for i, (name, (qtype, shape)) in enumerate(QUANTIZED.items())
    }
    rng = np.random.default_rng(9)
    main[ROUTER] = (rng.normal(size=(N_EXPERT, 32)).astype(np.float32), None)
    main["blk.0.ssm_a"] = (rng.normal(size=(4,)).astype(np.float32), None)
    main["blk.0.ssm_dt.bias"] = (rng.normal(size=(4,)).astype(np.float32), None)
    stock = tmp_path / "stock"
    stock.mkdir()
    shard = stock / "model-00001-of-00002.gguf"
    engram = stock / "engram-Q8_0.gguf_file"
    _write(shard, main, declared=len(main) + 1)
    table = {"per_layer_token_embd.weight": (_raw(Q.Q8_0, (40, 128), 7), Q.Q8_0)}
    _write(engram, table, declared=None)
    return shard, engram


@pytest.fixture
def editor(model: tuple[Path, Path], tmp_path: Path) -> Iterator[Editor]:
    shard, engram = model
    ed = Editor.working_copy(
        [shard], tmp_path / "work", tmp_path / "log", extra=[engram]
    )
    yield ed
    ed.close()


def _blocks(ed: Editor, name: str, start: int, stop: int) -> kquant.Blocks:
    return kquant.unpack(
        ed.shards.read_blocks(name, start, stop), ed.shards.tensor(name).qtype
    )


def _any(value: object) -> Any:
    return value


def _log(log_dir: Path) -> list[str]:
    return sorted(p.name for p in log_dir.iterdir() if p.name != ".lock")


def _check_zero_cost(m: dict[str, Any]) -> None:
    cost = m["cost"]
    assert cost["profile"] == "serve-262k"
    assert cost["delta_bytes_per_token"] == 0
    assert cost["delta_vram_bytes"] == 0
    assert set(cost["delta"].values()) == {0}
    assert cost["after"]["bytes_per_token"] > 0


def test_block_edit_writes_fields_and_reverts_to_parent(
    editor: Editor, model: tuple[Path, Path], tmp_path: Path
) -> None:
    stock_sha = sha256_file(model[0])
    before = editor.shards.read_raw(GATE).copy()
    m = editor.block(
        GATE,
        [
            BlockChange(3, d=0.0125, dmin=0.002, scales={0: 63, 7: 1}, mins={2: 5}),
            BlockChange(1, codes={0: 15, 255: 0}),
        ],
    )
    b3 = _blocks(editor, GATE, 3, 4)
    assert b3.d[0] == np.float16(0.0125) and b3.dmin is not None
    assert b3.dmin[0] == np.float16(0.002)
    assert b3.scales is not None and b3.mins is not None
    assert b3.scales[0, 0] == 63 and b3.scales[0, 7] == 1 and b3.mins[0, 2] == 5
    b1 = _blocks(editor, GATE, 1, 2)
    assert b1.codes[0, 0] == 15 and b1.codes[0, 255] == 0
    after = editor.shards.read_raw(GATE)
    changed = (before != after).reshape(-1, 144).any(axis=1)
    assert set(np.flatnonzero(changed)) <= {1, 3}
    assert m["bytes_changed"] == int((before != after).sum())
    assert m["blocks_changed"] == int(changed.sum())

    assert m["kind"] == "block" and m["id"] == "0001-block"
    assert m["site"]["tensor"] == GATE and m["site"]["type"] == "Q4_K"
    assert m["parent"] is None
    assert m["parent_sha256"] == set_sha256({model[0].name: stock_sha})
    (f,) = m["files"]
    assert f["parent_sha256"] == stock_sha
    assert f["sha256"] == sha256_file(editor.shards.paths[0]) != stock_sha
    assert m["sha256"] == set_sha256({f["name"]: f["sha256"]})
    assert [r["blocks"] for r in m["regions"]] == [[1, 2], [3, 4]]
    _check_zero_cost(m)
    entry = tmp_path / "log" / "0001-block"
    on_disk = json.loads((entry / "manifest.json").read_text())
    assert on_disk == json.loads(json.dumps(m))
    assert not (entry / "new.bin").exists()
    blob = (entry / "original.bin").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == m["artifacts"]["original.bin"]
    assert blob == before.reshape(-1, 144)[[1, 3]].tobytes()

    r = editor.revert()
    assert r["kind"] == "revert" and r["reverts"] == "0001-block"
    assert r["id"] == "0002-revert"
    assert r["sha256"] == m["parent_sha256"]
    assert sha256_file(editor.shards.paths[0]) == stock_sha
    np.testing.assert_array_equal(editor.shards.read_raw(GATE), before)
    _check_zero_cost(r)
    assert editor.applied == []


def test_q6_k_and_q8_0_block_edits(editor: Editor) -> None:
    editor.block(
        "output.weight", [BlockChange(2, d=0.5, scales={15: -7}, codes={9: 63})]
    )
    b = _blocks(editor, "output.weight", 2, 3)
    assert b.d[0] == np.float16(0.5) and b.scales is not None
    assert b.scales[0, 15] == -7 and b.codes[0, 9] == 63
    editor.block("blk.0.attn_q.weight", [BlockChange(0, d=0.25, codes={31: -128})])
    q = _blocks(editor, "blk.0.attn_q.weight", 0, 1)
    assert q.d[0] == np.float16(0.25) and q.codes[0, 31] == -128
    with pytest.raises(EditRefused, match="no dmin"):
        editor.block("output.weight", [BlockChange(0, dmin=0.1)])
    with pytest.raises(EditRefused, match="no sub-block scales"):
        editor.block("blk.0.attn_q.weight", [BlockChange(0, scales={0: 1})])
    editor.revert()
    editor.revert()


@pytest.mark.parametrize(
    "change, match",
    [
        (BlockChange(0, d=-0.01), "negative"),
        (BlockChange(0, dmin=-1.0), "negative"),
        (BlockChange(0, d=1e6), "not finite"),
        (BlockChange(0, d=float("nan")), "not finite"),
        (BlockChange(0, scales={0: 64}), "out of range"),
        (BlockChange(0, codes={0: 16}), "out of range"),
        (BlockChange(0, codes={256: 1}), "outside"),
        (BlockChange(99, d=0.1), "outside"),
    ],
)
def test_guards_refuse_and_leave_the_file_alone(
    editor: Editor, tmp_path: Path, change: BlockChange, match: str
) -> None:
    sha = sha256_file(editor.shards.paths[0])
    with pytest.raises(EditRefused, match=match):
        editor.block(GATE, [change])
    assert sha256_file(editor.shards.paths[0]) == sha
    assert _log(tmp_path / "log") == []


def test_frozen_and_wrong_type_tensors_are_refused(editor: Editor) -> None:
    for name in ("blk.0.ssm_a", "blk.0.ssm_dt.bias"):
        with pytest.raises(EditRefused, match="stay stock"):
            editor.set_f32(name, np.zeros(4, np.float32))
    with pytest.raises(EditRefused, match="this edit takes F32"):
        editor.set_f32(GATE, np.zeros(4, np.float32))
    with pytest.raises(EditRefused, match="this edit takes"):
        editor.block(ROUTER, [BlockChange(0, d=0.1)])


def test_scale_tune_changes_only_super_scales(editor: Editor) -> None:
    t = editor.shards.tensor(GATE)
    old = editor.shards.read_blocks(GATE, 4, 10)
    stock = kquant.unpack(old, t.qtype)
    d = stock.d.astype(np.float64) * 1.5
    dmin = np.asarray(stock.dmin, np.float64) * 0.5
    m = editor.tune_scales(GATE, 4, d=d, dmin=dmin)
    new = editor.shards.read_blocks(GATE, 4, 10)
    np.testing.assert_array_equal(new[:, 4:], old[:, 4:])
    tuned = kquant.unpack(new, t.qtype)
    np.testing.assert_array_equal(tuned.d, d.astype(np.float16))
    np.testing.assert_array_equal(tuned.dmin, dmin.astype(np.float16))
    expected = kquant.dequantize(tuned).reshape(-1)
    np.testing.assert_array_equal(
        editor.shards.read_dequantized_blocks(GATE, 4, 10), expected
    )
    assert m["kind"] == "scale-tune" and m["parameters"]["fields"] == ["d", "dmin"]
    assert m["report"]["relative_value_change"] > 0
    _check_zero_cost(m)
    with pytest.raises(EditRefused, match="negative"):
        editor.tune_scales(GATE, 0, d=-np.ones(2))
    with pytest.raises(EditRefused, match="no dmin"):
        editor.tune_scales("output.weight", 0, dmin=np.ones(2))
    editor.revert(m["id"])


def test_router_edit(editor: Editor) -> None:
    stock = editor.shards.read_dequantized(ROUTER).copy()
    values = stock.reshape(-1)[8:16] + 0.25
    m = editor.set_f32(ROUTER, values, start=8)
    edited = editor.shards.read_dequantized(ROUTER).reshape(-1)
    np.testing.assert_array_equal(edited[8:16], values)
    np.testing.assert_array_equal(edited[:8], stock.reshape(-1)[:8])
    assert m["kind"] == "f32" and m["report"]["elements_changed"] == 8
    assert m["report"]["max_abs_change"] == pytest.approx(0.25, rel=1e-6)
    _check_zero_cost(m)
    with pytest.raises(EditRefused, match="finite"):
        editor.set_f32(ROUTER, np.array([np.inf], np.float32))
    with pytest.raises(EditRefused, match="outside"):
        editor.set_f32(ROUTER, np.zeros(200, np.float32))


def _matrix(ed: Editor, expert: int) -> np.ndarray:
    out: np.ndarray = ed.shards.read_dequantized(GATE)[expert].astype(np.float64)
    return out


def test_fold_reports_surviving_fraction(editor: Editor) -> None:
    t = editor.shards.tensor(GATE)
    stock = editor.shards.read_dequantized(GATE).copy()
    w0 = stock[2].astype(np.float64)
    rng = np.random.default_rng(3)
    a = rng.normal(size=(8, 2))
    b = rng.normal(size=(2, 512))
    delta = LowRank(a, b, alpha=0.01)
    raw = editor.shards.read_blocks(GATE, 2 * 16, 3 * 16)
    oracle = kquant.requantize(raw, t.qtype, (w0 + delta.rows(0, 8)).reshape(-1))

    m = editor.fold(GATE, delta, expert=2)
    np.testing.assert_array_equal(editor.shards.read_blocks(GATE, 32, 48), oracle)
    applied = _matrix(editor, 2) - w0
    intended = delta.rows(0, 8)
    rep = m["report"]
    assert rep["surviving_fraction"] == pytest.approx(
        np.sum(applied * intended) / np.sum(intended**2)
    )
    assert rep["residual_fraction"] == pytest.approx(
        np.linalg.norm(applied - intended) / np.linalg.norm(intended)
    )
    assert 0 < rep["surviving_fraction"] < 1.5
    assert rep["weights"] == 8 * 512
    assert m["site"]["expert"] == 2 and m["site"]["blocks"] == [32, 48]
    assert m["parameters"]["rank"] == 2
    np.testing.assert_array_equal(
        np.delete(editor.shards.read_dequantized(GATE), 2, axis=0),
        np.delete(stock, 2, axis=0),
    )
    _check_zero_cost(m)
    assert m["regions"] and all(r["blocks"][0] >= 32 for r in m["regions"])
    with np.load(editor.log_dir / m["id"] / "params.npz") as saved:
        np.testing.assert_array_equal(saved["a"], a)
        assert float(saved["alpha"]) == 0.01
    editor.revert()


def test_fold_of_whole_grid_steps_survives_and_tiny_delta_rounds_away(
    editor: Editor,
) -> None:
    name = "blk.0.attn_q.weight"
    blocks = _blocks(editor, name, 0, 16)
    step = blocks.d.astype(np.float64).reshape(8, 2, 1)
    codes = blocks.codes.astype(np.int64).reshape(8, 2, 32)
    room = np.where(codes < 127, 1.0, 0.0)
    dense = (step * room).reshape(8, 64)
    u, s, vt = np.linalg.svd(dense, full_matrices=False)
    exact = LowRank(u * s, vt)
    m = editor.fold(name, exact)
    assert m["report"]["surviving_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert m["report"]["residual_fraction"] == pytest.approx(0.0, abs=1e-6)
    editor.revert()

    tiny = LowRank.direction(np.ones(8), np.ones(64), alpha=1e-7)
    sha = sha256_file(editor.shards.paths[0])
    m = editor.fold(name, tiny)
    assert m["report"]["surviving_fraction"] == 0.0
    assert m["bytes_changed"] == 0 and m["regions"] == []
    assert sha256_file(editor.shards.paths[0]) == sha
    editor.revert()


def test_fold_refuses_bad_deltas(editor: Editor) -> None:
    with pytest.raises(EditRefused, match="name one"):
        editor.fold(GATE, LowRank(np.ones((8, 1)), np.ones((1, 512))))
    with pytest.raises(EditRefused, match="the matrix is"):
        editor.fold(GATE, LowRank(np.ones((7, 1)), np.ones((1, 512))), expert=0)
    with pytest.raises(EditRefused, match="zero"):
        editor.fold(GATE, LowRank(np.zeros((8, 1)), np.ones((1, 512))), expert=0)
    with pytest.raises(EditRefused, match="finite"):
        editor.fold(GATE, LowRank(np.full((8, 1), np.nan), np.ones((1, 512))), expert=0)
    assert _log(editor.log_dir) == []


def test_reverts_go_newest_first_and_restore_each_parent(
    editor: Editor, model: tuple[Path, Path]
) -> None:
    stock = sha256_file(model[0])
    e1 = editor.block(GATE, [BlockChange(0, d=0.02)])
    e2 = editor.fold(
        "output.weight", LowRank.direction(np.ones(6), np.ones(256), alpha=0.5)
    )
    assert e2["parent"] == e1["id"] and e2["parent_sha256"] == e1["sha256"]
    with pytest.raises(EditRefused, match="not the latest"):
        editor.revert(e1["id"])
    assert editor.revert()["sha256"] == e1["sha256"]
    assert editor.revert(e1["id"])["sha256"] == e1["parent_sha256"]
    assert sha256_file(editor.shards.paths[0]) == stock
    with pytest.raises(EditRefused, match="no edit"):
        editor.revert()


def test_log_resumes_and_checks_the_working_copy(editor: Editor) -> None:
    e1 = editor.block(GATE, [BlockChange(0, d=0.02)])
    editor.close()
    shards = ShardSet(editor.shards.paths, writable=True)
    again = Editor(shards, editor.log_dir, extra=editor.extra)
    assert [e["id"] for e in again.applied] == [e1["id"]]
    e2 = again.block(GATE, [BlockChange(1, d=0.03)])
    assert e2["id"] == "0002-block" and e2["parent"] == e1["id"]
    shards.write_blocks(GATE, 5, shards.read_blocks(GATE, 6, 7))
    shards.flush()
    again.close()
    with pytest.raises(ValueError, match="do not match"):
        Editor(ShardSet(editor.shards.paths, writable=True), editor.log_dir)


def test_failure_after_writing_blocks_edits_until_recover(
    editor: Editor, model: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    stock = sha256_file(model[0])

    def boom(names: set[str]) -> dict[str, str]:
        raise OSError("disk went away")

    with monkeypatch.context() as m:
        m.setattr(editor, "_rehash", boom)
        with pytest.raises(OSError, match="went away"):
            editor.block(GATE, [BlockChange(2, d=0.02)])
    assert sha256_file(editor.shards.paths[0]) != stock
    assert _log(editor.log_dir) == ["0001-block.pending"]
    with pytest.raises(EditRefused, match="recover"):
        editor.block(GATE, [BlockChange(1, d=0.02)])
    (done,) = editor.recover()
    assert done.name == "0001-block.abandoned"
    assert sha256_file(editor.shards.paths[0]) == stock
    assert editor.block(GATE, [BlockChange(1, d=0.02)])["id"] == "0002-block"


def test_interrupted_revert_is_finished_by_recover(
    editor: Editor, model: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    stock = sha256_file(model[0])
    e = editor.block(GATE, [BlockChange(1, d=0.02), BlockChange(5, d=0.03)])
    assert len(e["regions"]) == 2
    real = editor.shards.write_blocks
    calls = []

    def flaky(name: str, start: int, data: Any) -> None:
        calls.append(start)
        if len(calls) == 2:
            raise OSError("power cut")
        real(name, start, data)

    with monkeypatch.context() as m:
        m.setattr(editor.shards, "write_blocks", flaky)
        with pytest.raises(OSError, match="power cut"):
            editor.revert()
    mixed = sha256_file(editor.shards.paths[0])
    assert mixed not in (stock, e["files"][0]["sha256"])
    with pytest.raises(EditRefused, match="recover"):
        editor.revert()
    (done,) = editor.recover()
    assert done.name == "0002-revert"
    assert sha256_file(editor.shards.paths[0]) == stock
    assert editor.applied == []
    assert json.loads((done / "manifest.json").read_text())["reverts"] == e["id"]


def test_damaged_backup_is_refused_before_any_write(editor: Editor) -> None:
    e = editor.block(GATE, [BlockChange(1, d=0.02)])
    blob = editor.log_dir / e["id"] / "original.bin"
    data = bytearray(blob.read_bytes())
    data[3] ^= 0xFF
    blob.write_bytes(bytes(data))
    with pytest.raises(EditRefused, match="damaged"):
        editor.revert()
    assert sha256_file(editor.shards.paths[0]) == e["files"][0]["sha256"]
    assert _log(editor.log_dir) == [e["id"]]


def test_one_editor_per_log_and_working_copy(
    editor: Editor, model: tuple[Path, Path], tmp_path: Path
) -> None:
    with pytest.raises(ProtectedFileError, match="held by an editor"):
        ShardSet(editor.shards.paths, writable=True)
    other = ShardSet.working_copy([model[0]], tmp_path / "work2")
    with pytest.raises(EditRefused, match="another editor"):
        Editor(other, editor.log_dir)
    other.remove()


def test_log_is_private(editor: Editor, tmp_path: Path) -> None:
    old = os.umask(0o022)
    try:
        e = editor.fold(GATE, LowRank(np.ones((8, 1)), np.ones((1, 512))), expert=0)
    finally:
        os.umask(old)
    entry = editor.log_dir / e["id"]
    for d in (editor.log_dir, entry):
        assert d.stat().st_mode & 0o777 == 0o700
    for f in ("original.bin", "params.npz", "manifest.json"):
        assert (entry / f).stat().st_mode & 0o777 == 0o600
    editor.close()
    open_log = tmp_path / "open-log"
    open_log.mkdir()
    open_log.chmod(0o755)
    shards = ShardSet(editor.shards.paths, writable=True)
    with pytest.raises(PermissionError, match="private"):
        Editor(shards, open_log)
    shards.close()


def test_log_is_bound_to_its_working_copy(
    editor: Editor, model: tuple[Path, Path], tmp_path: Path
) -> None:
    editor.block(GATE, [BlockChange(1, d=0.02)])
    editor.close()
    other = ShardSet.working_copy([model[0]], tmp_path / "work2")
    with pytest.raises(ValueError, match="another working copy"):
        Editor(other, editor.log_dir)
    other.remove()


def test_changes_outside_the_editor_are_refused(editor: Editor) -> None:
    editor.block(GATE, [BlockChange(1, d=0.02)])
    t = editor.shards.tensor(GATE)
    fd = os.open(editor.shards.paths[0], os.O_WRONLY)
    try:
        os.pwrite(fd, b"\x00" * 4, t.raw.data_offset + 7 * t.type_size + 20)
    finally:
        os.close(fd)
    with pytest.raises(EditRefused, match="changed outside"):
        editor.block(GATE, [BlockChange(2, d=0.02)])
    with pytest.raises(EditRefused, match="changed outside"):
        editor.revert()


def test_a_file_swapped_in_under_the_same_name_is_refused(editor: Editor) -> None:
    path = editor.shards.paths[0]
    moved = path.with_name(path.name + ".moved")
    path.rename(moved)
    path.write_bytes(moved.read_bytes())
    with pytest.raises(EditRefused, match="no longer the file"):
        editor.block(GATE, [BlockChange(2, d=0.02)])


def test_numbering_continues_past_9999(editor: Editor) -> None:
    (editor.log_dir / "9999-block.abandoned").mkdir()
    e = editor.block(GATE, [BlockChange(1, d=0.02)])
    assert e["id"] == "10000-block"
    editor.close()
    shards = ShardSet(editor.shards.paths, writable=True)
    again = Editor(shards, editor.log_dir, extra=editor.extra)
    assert [x["id"] for x in again.applied] == ["10000-block"]
    assert again.revert()["id"] == "10001-revert"
    again.close()


def test_a_fold_whose_report_overflows_is_refused(editor: Editor) -> None:
    huge = LowRank.direction(np.ones(8), np.ones(64), alpha=1e160)
    sha = sha256_file(editor.shards.paths[0])
    with pytest.raises(EditRefused, match="overflows"):
        editor.fold("blk.0.attn_q.weight", huge)
    assert sha256_file(editor.shards.paths[0]) == sha
    assert _log(editor.log_dir) == []


@pytest.mark.parametrize(
    "change, match",
    [
        (BlockChange(0, codes={0: _any(15.9)}), "integer"),
        (BlockChange(0, scales={0: _any(63.9)}), "integer"),
        (BlockChange(0, mins={_any(True): 1}), "integer"),
        (BlockChange(0, d=-1e-10), "negative"),
    ],
)
def test_lossy_field_values_are_refused(
    editor: Editor, change: BlockChange, match: str
) -> None:
    with pytest.raises(EditRefused, match=match):
        editor.block(GATE, [change])


def test_numpy_scalars_serialize(editor: Editor) -> None:
    blk = _blocks(editor, GATE, 2, 3)
    assert blk.scales is not None
    change = BlockChange(
        _any(np.int64(2)),
        d=_any(blk.d[0] * np.float16(2)),
        scales={_any(np.int64(1)): _any(blk.scales[0, 0])},
    )
    m = editor.block(GATE, [change])
    saved = json.loads((editor.log_dir / m["id"] / "manifest.json").read_text())
    assert saved["parameters"]["changes"][0]["block"] == 2


def test_engram_table_stays_stock(model: tuple[Path, Path], tmp_path: Path) -> None:
    with (
        Editor.working_copy(list(model), tmp_path / "w", tmp_path / "l") as ed,
        pytest.raises(EditRefused, match="engram"),
    ):
        ed.block("per_layer_token_embd.weight", [BlockChange(0, d=0.1)])


def test_pending_journal_from_another_copy_is_refused_on_open(
    editor: Editor, model: tuple[Path, Path], tmp_path: Path
) -> None:
    pending = editor.log_dir / "0001-block.pending"
    pending.mkdir(mode=0o700)
    (pending / "pending.json").write_text(json.dumps({"working_copy": {"x": [1]}}))
    editor.close()
    other = ShardSet.working_copy([model[0]], tmp_path / "work2")
    with pytest.raises(ValueError, match="another working copy"):
        Editor(other, editor.log_dir)
    other.remove()


def test_tiny_negative_scale_in_a_wide_dtype_is_refused(editor: Editor) -> None:
    with pytest.raises(EditRefused, match="negative"):
        editor.tune_scales(GATE, 0, d=np.array([np.longdouble("-1e-400")]))


def test_a_failed_directory_sync_after_publishing_keeps_the_edit(
    editor: Editor, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = edits._fsync_dir
    calls: list[Path] = []

    def flaky(path: Path) -> None:
        calls.append(path)
        if len(calls) == 4:
            raise OSError("EIO")
        real(path)

    with monkeypatch.context() as m:
        m.setattr(edits, "_fsync_dir", flaky)
        with pytest.raises(OSError, match="EIO"):
            editor.block(GATE, [BlockChange(1, d=0.02)])
    assert [e["id"] for e in editor.applied] == ["0001-block"]
    entry = editor.log_dir / "0001-block"
    assert (entry / "manifest.json").exists() and (entry / "pending.json").exists()
    assert editor.revert()["reverts"] == "0001-block"


def test_reopening_a_log_clears_leftovers_of_a_published_entry(editor: Editor) -> None:
    e = editor.block(GATE, [BlockChange(1, d=0.02)])
    entry = editor.log_dir / e["id"]
    (entry / "new.bin").write_bytes(b"weights")
    (entry / "pending.json").write_text("{}")
    editor.close()
    again = Editor(
        ShardSet(editor.shards.paths, writable=True), editor.log_dir, extra=editor.extra
    )
    assert sorted(p.name for p in entry.iterdir()) == ["manifest.json", "original.bin"]
    assert again.revert()["reverts"] == e["id"]
    again.close()


def test_a_writable_set_opened_before_the_editor_blocks_it(
    model: tuple[Path, Path], tmp_path: Path
) -> None:
    shards = ShardSet.working_copy([model[0]], tmp_path / "work")
    early = ShardSet(shards.paths, writable=True)
    with pytest.raises(EditRefused, match="open for writing elsewhere"):
        Editor(shards, tmp_path / "log", extra=[model[1]])
    early.close()
    with Editor(shards, tmp_path / "log", extra=[model[1]]) as ed:
        assert ed.block(GATE, [BlockChange(1, d=0.02)])["id"] == "0001-block"
    shards.remove()


def test_symlinked_entries_are_ignored(editor: Editor, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for name in ("manifest.json", "new.bin", "pending.json"):
        (elsewhere / name).write_text("{}")
    (editor.log_dir / "0099-block").symlink_to(elsewhere)
    (editor.log_dir / "0100-block.pending").symlink_to(elsewhere)
    editor.close()
    again = Editor(
        ShardSet(editor.shards.paths, writable=True), editor.log_dir, extra=editor.extra
    )
    assert again.entries == [] and again.pending == []
    assert sorted(p.name for p in elsewhere.iterdir()) == [
        "manifest.json",
        "new.bin",
        "pending.json",
    ]
    again.close()


def test_refused_editor_keeps_its_shared_lock(editor: Editor, tmp_path: Path) -> None:
    paths = editor.shards.paths
    editor.close()
    first = ShardSet(paths, writable=True)
    second = ShardSet(paths, writable=True)
    with pytest.raises(EditRefused, match="open for writing elsewhere"):
        Editor(second, tmp_path / "log-2")
    first.close()
    third = ShardSet(paths, writable=True)
    with pytest.raises(EditRefused, match="open for writing elsewhere"):
        Editor(third, tmp_path / "log-3")
    second.close()
    third.close()


def test_one_editor_per_shard_set(editor: Editor, tmp_path: Path) -> None:
    with pytest.raises(EditRefused, match="already has an editor"):
        Editor(editor.shards, tmp_path / "log-2")
    with pytest.raises(ProtectedFileError, match="held by an editor"):
        ShardSet(editor.shards.paths, writable=True)
    editor.close()
    with pytest.raises(EditRefused, match="editor is closed"):
        editor.set_f32(ROUTER, np.zeros(4, dtype=np.float32))


def test_dropped_shard_set_releases_its_lock(editor: Editor, tmp_path: Path) -> None:
    paths = editor.shards.paths
    editor.close()
    ShardSet(paths, writable=True)
    gc.collect()
    Editor(ShardSet(paths, writable=True), tmp_path / "log-2").close()


def test_log_parent_must_be_private(editor: Editor, tmp_path: Path) -> None:
    paths = editor.shards.paths
    editor.close()
    shared = tmp_path / "shared"
    shared.mkdir()
    shared.chmod(0o777)
    shards = ShardSet(paths, writable=True)
    with pytest.raises(PermissionError, match="rename the log"):
        Editor(shards, shared / "log")
    shared.chmod(0o1777)
    Editor(shards, shared / "log").close()


def test_replaced_log_is_refused(editor: Editor, tmp_path: Path) -> None:
    log = editor.log_dir
    log.rename(tmp_path / "moved")
    log.mkdir(mode=0o700)
    with pytest.raises(EditRefused, match="was replaced"):
        editor.set_f32(ROUTER, np.zeros(4, dtype=np.float32))
    with pytest.raises(EditRefused, match="was replaced"):
        editor.recover()
