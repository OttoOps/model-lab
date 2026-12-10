from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import stat
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gguf")

import wl_kquant  # noqa: E402
from gguf import GGUFReader, GGUFWriter  # noqa: E402
from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize as gguf_dequantize  # noqa: E402

from model_lab.weights_lab import gguf_io, kquant  # noqa: E402
from model_lab.weights_lab.gguf_io import ProtectedFileError, ShardSet, file_id  # noqa: E402
from model_lab.weights_lab.hashing import HashCache  # noqa: E402

Q = GGMLQuantizationType
QUANTIZED = {
    "blk.0.ffn_gate_exps.weight": (Q.Q4_K, (4, 3, 512)),
    "blk.0.ffn_down_exps.weight": (Q.Q5_K, (4, 2, 256)),
    "output.weight": (Q.Q6_K, (6, 256)),
    "blk.0.attn_q.weight": (Q.Q8_0, (8, 64)),
}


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


def _write(path: Path, tensors: dict[str, tuple[np.ndarray, Q | None]]) -> None:
    writer = GGUFWriter(path, "qwen4exp")
    for name, (data, qtype) in tensors.items():
        writer.add_tensor(name, data, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


@pytest.fixture
def shard_set(tmp_path: Path) -> list[Path]:
    main: dict[str, tuple[np.ndarray, Q | None]] = {
        name: (_raw(qtype, shape, i), qtype)
        for i, (name, (qtype, shape)) in enumerate(QUANTIZED.items())
    }
    rng = np.random.default_rng(9)
    main["blk.0.ffn_gate_inp.weight"] = (
        rng.normal(size=(4, 32)).astype(np.float32),
        None,
    )
    main["blk.0.hc_attn.weight"] = (rng.integers(0, 2**16, (3, 8), np.uint16), Q.BF16)
    stock = tmp_path / "stock"
    stock.mkdir()
    shard = stock / "model-00001-of-00002.gguf"
    engram = stock / "engram-Q8_0.gguf_file"
    _write(shard, main)
    _write(
        engram,
        {"per_layer_token_embd.weight": (_raw(Q.Q8_0, (40, 128), 7), Q.Q8_0)},
    )
    return [shard, engram]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_shard_set_indexes_every_file(shard_set: list[Path]) -> None:
    with ShardSet(shard_set) as shards:
        assert len(shards.names()) == 7
        t = shards.tensor("per_layer_token_embd.weight")
        assert t.shard == 1 and t.qtype == Q.Q8_0
        assert t.raw.shape == (128, 40)
        assert t.n_blocks == 40 * 128 // 32
        with pytest.raises(KeyError, match="no tensor"):
            shards.tensor("missing.weight")


def test_read_raw_and_dequantized_match_gguf_py(shard_set: list[Path]) -> None:
    with ShardSet(shard_set) as shards:
        for name, (qtype, shape) in QUANTIZED.items():
            raw = shards.read_raw(name)
            assert raw.nbytes == shards.tensor(name).raw.n_bytes
            block, size = GGML_QUANT_SIZES[qtype]
            byte_shape = (*shape[:-1], shape[-1] // block * size)
            expected = gguf_dequantize(raw.reshape(byte_shape), qtype)
            values = shards.read_dequantized(name)
            assert values.shape == shape
            np.testing.assert_array_equal(values, expected)
            ours = kquant.dequantize(kquant.unpack(raw, qtype)).reshape(shape)
            np.testing.assert_array_equal(ours, expected)
        router = shards.read_dequantized("blk.0.ffn_gate_inp.weight")
        assert router.dtype == np.float32 and router.shape == (4, 32)


def test_read_only_set_refuses_writes(shard_set: list[Path]) -> None:
    with ShardSet(shard_set) as shards, pytest.raises(PermissionError):
        shards.write_raw("output.weight", shards.read_raw("output.weight"))


def test_writable_open_refuses_files_that_are_not_working_copies(
    shard_set: list[Path],
) -> None:
    with pytest.raises(ProtectedFileError, match="not a working copy"):
        ShardSet(shard_set, writable=True)


def test_writable_open_refuses_protected_and_hard_linked_copies(
    shard_set: list[Path], tmp_path: Path
) -> None:
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        copy = shards.paths[0]
    with pytest.raises(ProtectedFileError, match="pinned or source"):
        ShardSet([copy], writable=True, protected={file_id(copy)})
    os.link(copy, tmp_path / "alias.gguf")
    with pytest.raises(ProtectedFileError, match="hard links"):
        ShardSet([copy], writable=True)


def test_working_copy_is_a_fresh_owner_only_directory(
    shard_set: list[Path], tmp_path: Path
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "keep.txt").write_text("unrelated")
    stock = [p.read_bytes() for p in shard_set]
    with ShardSet.working_copy(shard_set, work) as a:
        assert a.work_dir is not None
        assert stat.S_IMODE(a.work_dir.stat().st_mode) == 0o700
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in a.paths)
    with ShardSet.working_copy(shard_set, work) as b:
        assert b.work_dir != a.work_dir
    assert [p.read_bytes() for p in shard_set] == stock
    assert (work / "keep.txt").read_text() == "unrelated"


def test_working_copy_rejects_duplicate_names(
    shard_set: list[Path], tmp_path: Path
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    shutil.copy(shard_set[0], other / shard_set[0].name)
    with pytest.raises(ValueError, match="share a file name"):
        ShardSet.working_copy([shard_set[0], other / shard_set[0].name], tmp_path)


def test_working_copy_cleans_up_when_a_shard_will_not_open(
    shard_set: list[Path], tmp_path: Path
) -> None:
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf file")
    work = tmp_path / "work"
    with pytest.raises(ValueError):
        ShardSet.working_copy([shard_set[0], bad], work)
    assert list(work.iterdir()) == []


def test_overlapping_tensor_data_is_rejected(
    shard_set: list[Path], tmp_path: Path
) -> None:
    bad = tmp_path / "overlap.gguf"
    shutil.copy(shard_set[0], bad)
    reader = GGUFReader(bad, "r+")
    first, second = reader.tensors[0], reader.tensors[1]
    offset_part = second.field.parts[second.field.data[-1]]
    offset_part[0] = first.data_offset - reader.data_offset
    reader.data.flush()
    del reader
    with pytest.raises(ValueError, match="overlapping"):
        ShardSet([bad])


def test_read_dequantized_returns_a_detached_array(
    shard_set: list[Path], tmp_path: Path
) -> None:
    name = "blk.0.ffn_gate_inp.weight"
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        before = shards.read_raw(name)
        shards.read_dequantized(name)[0, 0] = 1234.0
        assert np.array_equal(shards.read_raw(name), before)


def test_roundtrip_refuses_a_read_only_set(shard_set: list[Path]) -> None:
    stat_before = shard_set[0].stat().st_mtime_ns
    with ShardSet(shard_set) as shards, pytest.raises(PermissionError):
        gguf_io.roundtrip(shards, jobs=1)
    assert shard_set[0].stat().st_mtime_ns == stat_before


def test_write_raw_edits_one_tensor_in_place(
    shard_set: list[Path], tmp_path: Path
) -> None:
    name = "blk.0.ffn_gate_exps.weight"
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        t = shards.tensor(name)
        blocks = kquant.unpack(shards.read_raw(name), t.qtype)
        codes = blocks.codes.copy()
        codes[0, :] = 15 - codes[0, :]
        edited = kquant.pack(
            kquant.Blocks(
                blocks.qtype, blocks.d, codes, blocks.scales, blocks.dmin, blocks.mins
            )
        )
        shards.write_raw(name, edited)
        copy = shards.paths[0]
        offset, n_bytes = t.raw.data_offset, t.raw.n_bytes
    stock_bytes = shard_set[0].read_bytes()
    copy_bytes = copy.read_bytes()
    assert len(copy_bytes) == len(stock_bytes)
    assert copy_bytes[:offset] == stock_bytes[:offset]
    assert copy_bytes[offset + n_bytes :] == stock_bytes[offset + n_bytes :]
    assert copy_bytes[offset : offset + 144] != stock_bytes[offset : offset + 144]
    assert (
        copy_bytes[offset + 144 : offset + n_bytes]
        == (stock_bytes[offset + 144 : offset + n_bytes])
    )
    with ShardSet([copy]) as reopened:
        assert np.array_equal(reopened.read_raw(name), edited.reshape(-1))


def test_write_raw_refuses_a_size_change(shard_set: list[Path], tmp_path: Path) -> None:
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        raw = shards.read_raw("output.weight")
        with pytest.raises(ValueError, match="bytes"):
            shards.write_raw("output.weight", raw[:-210])
        with pytest.raises(ValueError, match="whole number"):
            shards.write_blocks("output.weight", 0, raw[:100])
        with pytest.raises(IndexError):
            shards.write_blocks("output.weight", 1, raw)


@pytest.mark.parametrize("reencode", [True, False])
def test_roundtrip_reproduces_every_file(
    shard_set: list[Path], tmp_path: Path, reencode: bool
) -> None:
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        report = gguf_io.roundtrip(shards, reencode=reencode, jobs=2)
        copies = shards.paths
    assert report["Q4_K"]["blocks"] == 4 * 3 * 2
    assert all(v["changed"] == 0 for v in report.values())
    for src, dst in zip(shard_set, copies, strict=True):
        assert _sha(src) == _sha(dst)


def test_roundtrip_cli_reports_identical(
    shard_set: list[Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(gguf_io, "HashCache", lambda: HashCache(tmp_path / "c.json"))
    work = tmp_path / "work"
    work.mkdir()
    (work / "keep.txt").write_text("unrelated")
    rc = gguf_io.main(
        ["roundtrip", *map(str, shard_set), "--work-dir", str(work), "--jobs", "2"]
    )
    report = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert report["result"] == "identical"
    assert [f["sha256"] for f in report["files"]] == [_sha(p) for p in shard_set]
    assert [p.name for p in work.iterdir()] == ["keep.txt"]


def test_show_cli_prints_the_tensor(
    shard_set: list[Path], capsys: pytest.CaptureFixture[str]
) -> None:
    rc = gguf_io.main(["show", *map(str, shard_set), "--tensor", "output.weight"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["type"] == "Q6_K" and out["shape"] == [256, 6]


def test_writable_open_refuses_a_swapped_or_linked_copy(
    shard_set: list[Path], tmp_path: Path
) -> None:
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        copy = shards.paths[0]
    stock = shard_set[0].read_bytes()
    copy.unlink()
    copy.symlink_to(shard_set[0])
    with pytest.raises(OSError):
        ShardSet([copy], writable=True)
    copy.unlink()
    shutil.copy(shard_set[0], copy)
    with pytest.raises(ProtectedFileError, match="not a working copy"):
        ShardSet([copy], writable=True)
    assert shard_set[0].read_bytes() == stock


def test_a_reused_inode_number_is_not_the_working_copy(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with ShardSet.working_copy(shard_set, tmp_path / "work") as shards:
        copy = shards.paths[0]
        run, run_id, created = shards.work_dir, shards.work_dir_id, shards.created
    assert run is not None and run_id is not None
    real = gguf_io._generation
    monkeypatch.setattr(gguf_io, "_generation", lambda fd: real(fd) + 1)
    with pytest.raises(ProtectedFileError, match="not a working copy"):
        ShardSet([copy], writable=True)
    assert gguf_io.remove_working_copy(run, run_id, created) == [run]
    monkeypatch.undo()
    assert gguf_io.remove_working_copy(run, run_id, created) == []
    assert not run.exists()


def test_read_dequantized_fills_a_caller_buffer_in_chunks(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gguf_io, "CHUNK_WEIGHTS", 300)
    name = "per_layer_token_embd.weight"
    with ShardSet(shard_set) as shards:
        expected = gguf_dequantize(
            shards.read_raw(name).reshape(40, 128 // 32 * 34),
            Q.Q8_0,
        )
        out = np.lib.format.open_memmap(
            tmp_path / "out.npy", mode="w+", dtype=np.float32, shape=(40, 128)
        )
        got = shards.read_dequantized(name, out=out)
        assert got is out
        np.testing.assert_array_equal(np.asarray(out), expected)
        np.testing.assert_array_equal(
            shards.read_dequantized_blocks(name, 1, 3), expected.reshape(-1)[32:96]
        )


def test_sigterm_removes_the_working_copy(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def killed(*args: object, **kwargs: object) -> None:
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("SIGTERM did not stop the run")

    monkeypatch.setattr(gguf_io, "roundtrip", killed)
    old = signal.getsignal(signal.SIGTERM)
    work = tmp_path / "work"
    try:
        with pytest.raises(SystemExit) as exc:
            gguf_io.main(["roundtrip", *map(str, shard_set), "--work-dir", str(work)])
    finally:
        signal.signal(signal.SIGTERM, old)
    assert exc.value.code == 128 + signal.SIGTERM
    assert list(work.iterdir()) == []


def test_copy_file_with_a_missing_source_creates_and_leaks_nothing(
    tmp_path: Path,
) -> None:
    fds = len(os.listdir("/proc/self/fd"))
    for _ in range(5):
        with pytest.raises(FileNotFoundError):
            gguf_io.copy_file(tmp_path / "missing.gguf", tmp_path / "dest.gguf")
    assert not (tmp_path / "dest.gguf").exists()
    assert len(os.listdir("/proc/self/fd")) == fds


def test_remove_leaves_a_swapped_in_directory_alone(
    shard_set: list[Path], tmp_path: Path
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    assert shards.work_dir is not None
    run = shards.work_dir
    run.rename(tmp_path / "moved")
    run.mkdir()
    (run / shards.paths[0].name).write_text("unrelated")
    assert shards.remove() == [run]
    assert (run / shards.paths[0].name).read_text() == "unrelated"


def test_remove_deletes_only_the_working_copy(
    shard_set: list[Path], tmp_path: Path
) -> None:
    work = tmp_path / "work"
    shards = ShardSet.working_copy(shard_set, work)
    shards.remove()
    assert list(work.iterdir()) == []
    assert all(p.exists() for p in shard_set)


def test_read_dequantized_rejects_a_fortran_ordered_buffer(
    shard_set: list[Path],
) -> None:
    with ShardSet(shard_set) as shards:
        out = np.empty((40, 128), dtype=np.float32, order="F")
        with pytest.raises(ValueError, match="C-ordered"):
            shards.read_dequantized("per_layer_token_embd.weight", out=out)


def test_empty_dequantized_ranges_are_empty(shard_set: list[Path]) -> None:
    with ShardSet(shard_set) as shards:
        for name in ("per_layer_token_embd.weight", "blk.0.ffn_gate_inp.weight"):
            got = shards.read_dequantized_blocks(name, 3, 3)
            assert got.dtype == np.float32 and got.shape == (0,)


def test_working_copy_handles_awkward_file_names(
    shard_set: list[Path], tmp_path: Path
) -> None:
    odd = tmp_path / "odd\tname\n.gguf"
    shutil.copy(shard_set[1], odd)
    with ShardSet.working_copy([shard_set[0], odd], tmp_path / "work") as shards:
        assert shards.paths[1].name == odd.name


def test_sigterm_during_setup_still_removes_the_working_copy(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ShardSet.working_copy.__func__  # type: ignore[attr-defined]

    def then_killed(cls: type[ShardSet], *args: Any) -> ShardSet:
        shards: ShardSet = original(cls, *args)
        os.kill(os.getpid(), signal.SIGTERM)
        return shards

    monkeypatch.setattr(ShardSet, "working_copy", classmethod(then_killed))
    old = signal.getsignal(signal.SIGTERM)
    work = tmp_path / "work"
    try:
        with pytest.raises(SystemExit):
            gguf_io.main(["roundtrip", *map(str, shard_set), "--work-dir", str(work)])
    finally:
        signal.signal(signal.SIGTERM, old)
    assert list(work.iterdir()) == []


def test_remove_keeps_a_file_moved_over_a_copy(
    shard_set: list[Path], tmp_path: Path
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    assert shards.work_dir is not None
    copy = shards.paths[0]
    other = tmp_path / "other"
    other.write_text("unrelated")
    os.replace(other, copy)
    assert shards.remove() == [copy]
    assert copy.read_text() == "unrelated"
    assert not shards.paths[1].exists()
    assert not (shards.work_dir / gguf_io.MARKER).exists()


def test_working_copy_rejects_a_source_named_like_the_marker(
    shard_set: list[Path], tmp_path: Path
) -> None:
    odd = tmp_path / "src" / gguf_io.MARKER
    odd.parent.mkdir()
    shutil.copy(shard_set[1], odd)
    with pytest.raises(ValueError, match="named"):
        ShardSet.working_copy([shard_set[0], odd], tmp_path / "work")
    assert not (tmp_path / "work").exists() or list((tmp_path / "work").iterdir()) == []


def test_marker_is_never_written_through_a_symlink(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stock = shard_set[0].read_bytes()
    real = gguf_io.copy_file

    def plant(src: Path, dest: Path, **kwargs: Any) -> bool:
        cloned = real(src, dest, **kwargs)
        os.symlink(shard_set[0], gguf_io.MARKER, dir_fd=kwargs["dir_fd"])
        return cloned

    monkeypatch.setattr(gguf_io, "copy_file", plant)
    work = tmp_path / "work"
    with pytest.raises(FileExistsError):
        ShardSet.working_copy(shard_set[:1], work)
    assert shard_set[0].read_bytes() == stock


def test_remove_deletes_the_copy_when_flush_fails(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    shards = ShardSet.working_copy(shard_set, work)

    def broken() -> None:
        raise OSError("flush failed")

    monkeypatch.setattr(shards, "flush", broken)
    with pytest.raises(OSError, match="flush failed"):
        shards.remove()
    assert list(work.iterdir()) == []


def test_sigterm_is_deferred_while_the_working_copy_is_set_up() -> None:
    gguf_io._Deferred.active, gguf_io._Deferred.signum = True, 0
    try:
        gguf_io._terminate(signal.SIGTERM, None)
        assert gguf_io._Deferred.signum == signal.SIGTERM
        with pytest.raises(SystemExit) as exc:
            gguf_io._raise_deferred()
        assert exc.value.code == 128 + signal.SIGTERM
    finally:
        gguf_io._Deferred.active, gguf_io._Deferred.signum = False, 0


def test_roundtrip_jobs_default_is_small() -> None:
    assert gguf_io.DEFAULT_JOBS == 4


def test_sigint_during_setup_still_removes_the_working_copy(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ShardSet.working_copy.__func__  # type: ignore[attr-defined]

    def then_interrupted(cls: type[ShardSet], *args: Any) -> ShardSet:
        shards: ShardSet = original(cls, *args)
        os.kill(os.getpid(), signal.SIGINT)
        return shards

    monkeypatch.setattr(ShardSet, "working_copy", classmethod(then_interrupted))
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    work = tmp_path / "work"
    with pytest.raises(SystemExit) as exc:
        gguf_io.main(["roundtrip", *map(str, shard_set), "--work-dir", str(work)])
    assert exc.value.code == 128 + signal.SIGINT
    assert list(work.iterdir()) == []
    assert {s: signal.getsignal(s) for s in old} == old


def test_a_pending_signal_stops_setup_before_the_next_copy(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = gguf_io.copy_file
    copied: list[Path] = []

    def then_signalled(src: Path, dest: Path, **kwargs: Any) -> bool:
        copied.append(dest)
        gguf_io._Deferred.signum = signal.SIGTERM
        return real(src, dest, **kwargs)

    monkeypatch.setattr(gguf_io, "copy_file", then_signalled)
    work = tmp_path / "work"
    try:
        with pytest.raises(SystemExit):
            ShardSet.working_copy(shard_set, work)
    finally:
        gguf_io._Deferred.signum = 0
    assert len(copied) == 1
    assert list(work.iterdir()) == []


def test_remove_reports_entries_it_cannot_unlink(
    shard_set: list[Path], tmp_path: Path
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    assert shards.work_dir is not None
    run = shards.work_dir
    run.chmod(0o500)
    try:
        left = shards.remove()
    finally:
        run.chmod(0o700)
    assert set(left) == {*shards.paths, run / gguf_io.MARKER}
    assert shards.maps == []


def test_a_fifo_marker_does_not_block_a_writable_open(
    shard_set: list[Path], tmp_path: Path
) -> None:
    work = tmp_path / "plain"
    work.mkdir()
    copy = work / shard_set[0].name
    shutil.copy(shard_set[0], copy)
    os.mkfifo(work / gguf_io.MARKER)
    with pytest.raises(ProtectedFileError, match="not a working copy"):
        ShardSet([copy], writable=True)


def test_close_drops_the_mappings_even_when_flush_fails(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")

    def broken() -> None:
        raise OSError("flush failed")

    monkeypatch.setattr(shards, "flush", broken)
    with pytest.raises(OSError):
        shards.remove()
    assert shards.maps == []


def test_sigterm_during_the_rust_roundtrip_removes_the_working_copy(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = wl_kquant.roundtrip_span
    calls: list[int] = []

    def span(*args: Any) -> int:
        calls.append(1)
        if len(calls) == 1:
            os.kill(os.getpid(), signal.SIGTERM)
        return real(*args)

    monkeypatch.setattr(wl_kquant, "roundtrip_span", span)
    old = signal.getsignal(signal.SIGTERM)
    work = tmp_path / "work"
    try:
        with pytest.raises(SystemExit) as exc:
            gguf_io.main(["roundtrip", *map(str, shard_set), "--work-dir", str(work)])
    finally:
        signal.signal(signal.SIGTERM, old)
    assert exc.value.code == 128 + signal.SIGTERM
    assert calls
    assert list(work.iterdir()) == []


def test_roundtrip_refuses_a_path_that_now_names_another_file(
    shard_set: list[Path], tmp_path: Path
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    try:
        before = shards.paths[0].read_bytes()
        shards.ids[0] = (shards.ids[0][0], shards.ids[0][1] + 1, *shards.ids[0][2:])
        with pytest.raises(ProtectedFileError, match="not the file the set opened"):
            gguf_io.roundtrip(shards, jobs=2)
        assert shards.paths[0].read_bytes() == before
    finally:
        shards.remove()


def test_roundtrip_blocks_returns_one_row_per_block() -> None:
    raw = _raw(Q.Q8_0, (2, 32), 3).reshape(-1)
    out = gguf_io.roundtrip_blocks(raw, Q.Q8_0, True)
    assert out.shape == (2, 34)
    assert np.array_equal(out.reshape(-1), raw)


def test_rows_that_are_not_whole_blocks_are_refused(tmp_path: Path) -> None:
    bad = tmp_path / "bad.gguf"
    _write(bad, {"t.weight": (_raw(Q.Q8_0, (2, 64), 1), Q.Q8_0)})
    reader = GGUFReader(bad, "r+")
    dims = reader.tensors[0].field.parts[3]
    dims[0] = 33
    reader.data.flush()
    del reader
    with pytest.raises(ValueError, match="whole Q8_0 blocks"):
        ShardSet([bad])


def test_a_span_past_the_end_of_the_file_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "huge.gguf"
    _write(bad, {"t.weight": (_raw(Q.Q8_0, (2, 64), 1), Q.Q8_0)})
    reader = GGUFReader(bad, "r+")
    dims = reader.tensors[0].field.parts[3]
    dims[1] = 2**62
    reader.data.flush()
    del reader
    with pytest.raises(ValueError, match="past the end"):
        ShardSet([bad])


def test_roundtrip_span_refuses_an_append_mode_descriptor(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(bytes(68))
    fd = os.open(path, os.O_RDWR | os.O_APPEND)
    try:
        with pytest.raises(ValueError, match="append"):
            wl_kquant.roundtrip_span(fd, 0, 68, int(Q.Q8_0), False)
    finally:
        os.close(fd)
    assert path.read_bytes() == bytes(68)


def test_roundtrip_refuses_a_copy_the_manifest_pinned_after_opening(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    try:
        pinned = {file_id(shards.paths[1])}
        monkeypatch.setattr(gguf_io, "protected_ids", lambda: pinned)
        with pytest.raises(ProtectedFileError, match="pinned"):
            gguf_io.roundtrip(shards, jobs=2)
    finally:
        shards.remove()


def test_roundtrip_needs_at_least_one_job(
    shard_set: list[Path], tmp_path: Path
) -> None:
    shards = ShardSet.working_copy(shard_set, tmp_path / "copy")
    try:
        with pytest.raises(ValueError, match="at least 1"):
            gguf_io.roundtrip(shards, jobs=0)
    finally:
        shards.remove()
    work = tmp_path / "work"
    argv = ["roundtrip", *map(str, shard_set), "--work-dir", str(work), "--jobs", "0"]
    with pytest.raises(SystemExit) as exc:
        gguf_io.main(argv)
    assert exc.value.code == 2
    assert not work.exists()


def test_a_failed_close_still_finishes_the_roundtrip(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_close = os.close
    failed: list[int] = []

    def close(fd: int) -> None:
        real_close(fd)
        if not failed:
            failed.append(fd)
            raise OSError(5, "injected EIO")

    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    try:
        monkeypatch.setattr(os, "close", close)
        with pytest.raises(OSError, match="injected EIO"):
            gguf_io.roundtrip(shards, jobs=2)
    finally:
        monkeypatch.undo()
        shards.remove()


def test_an_ignored_sigint_neither_stops_nor_is_held(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = wl_kquant.roundtrip_span

    def span(*args: Any) -> int:
        os.kill(os.getpid(), signal.SIGINT)
        return real(*args)

    monkeypatch.setattr(wl_kquant, "roundtrip_span", span)
    old = signal.signal(signal.SIGINT, signal.SIG_IGN)
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    try:
        report = gguf_io.roundtrip(shards, jobs=2)
    finally:
        signal.signal(signal.SIGINT, old)
        shards.remove()
    assert report["Q4_K"]["blocks"] == 4 * 3 * 512 // 256


def test_a_signal_whose_handler_returns_still_fails_the_roundtrip(
    shard_set: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = wl_kquant.roundtrip_span
    seen: list[int] = []

    def span(*args: Any) -> int:
        os.kill(os.getpid(), signal.SIGTERM)
        return real(*args)

    monkeypatch.setattr(wl_kquant, "roundtrip_span", span)
    old = signal.signal(signal.SIGTERM, lambda signum, frame: seen.append(signum))
    shards = ShardSet.working_copy(shard_set, tmp_path / "work")
    try:
        with pytest.raises(InterruptedError, match="signal"):
            gguf_io.roundtrip(shards, jobs=2)
    finally:
        signal.signal(signal.SIGTERM, old)
        shards.remove()
    assert seen == [signal.SIGTERM]
