import json
import os
from pathlib import Path
from typing import Any

import pytest

from model_lab.studio.editor import restore_backup, splice_write
from model_lab.studio.jsonl_index import LineIndex


def _mk(tmp_path: Path, content: bytes) -> Path:
    f = tmp_path / "t.jsonl"
    f.write_bytes(content)
    return f


def test_replace_middle_line(tmp_path: Path) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}\n{"c": 3}\n')
    splice_write(LineIndex(str(f)), 1, b'{"b": 99}')
    assert f.read_bytes() == b'{"a": 1}\n{"b": 99}\n{"c": 3}\n'
    assert (tmp_path / "t.jsonl.bak").read_bytes() == b'{"a": 1}\n{"b": 2}\n{"c": 3}\n'


def test_delete_line(tmp_path: Path) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}\n{"c": 3}\n')
    splice_write(LineIndex(str(f)), 1, None)
    assert f.read_bytes() == b'{"a": 1}\n{"c": 3}\n'


def test_replace_last_line_preserves_no_trailing_newline(tmp_path: Path) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}')
    splice_write(LineIndex(str(f)), 1, b'{"b": 3}')
    assert f.read_bytes() == b'{"a": 1}\n{"b": 3}'


def test_untouched_bytes_identical_on_multimb_line(tmp_path: Path) -> None:
    big = json.dumps({"blob": "x" * 3_000_000}).encode()
    f = _mk(tmp_path, b'{"a": 1}\n' + big + b'\n{"c": 3}\n')
    splice_write(LineIndex(str(f)), 2, b'{"c": 4}')
    out = f.read_bytes()
    assert out.startswith(b'{"a": 1}\n' + big + b"\n")
    assert out.endswith(b'{"c": 4}\n')


def test_gz_is_readonly(tmp_path: Path) -> None:
    import gzip

    f = tmp_path / "t.jsonl.gz"
    with gzip.open(f, "wb") as fh:
        fh.write(b'{"a": 1}\n')
    with pytest.raises(ValueError):
        splice_write(LineIndex(str(f)), 0, b'{"a": 2}')


def test_restore_backup_swaps(tmp_path: Path) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n')
    splice_write(LineIndex(str(f)), 0, b'{"a": 2}')
    restore_backup(str(f))
    assert f.read_bytes() == b'{"a": 1}\n'
    assert (tmp_path / "t.jsonl.bak").read_bytes() == b'{"a": 2}\n'
    (tmp_path / "t.jsonl.bak").unlink()
    with pytest.raises(FileNotFoundError):
        restore_backup(str(f))


def test_no_stale_tmp_left_behind(tmp_path: Path) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}\n')
    splice_write(LineIndex(str(f)), 0, b'{"a": 9}')
    leftovers = [p.name for p in tmp_path.iterdir()]
    assert sorted(leftovers) == ["t.jsonl", "t.jsonl.bak"]


def test_failed_backup_link_preserves_old_bak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n')
    splice_write(LineIndex(str(f)), 0, b'{"a": 2}')

    def boom(src: str, dst: str, *a: Any, **k: Any) -> None:
        raise OSError("link failed")

    monkeypatch.setattr(os, "link", boom)
    with pytest.raises(OSError):
        splice_write(LineIndex(str(f)), 0, b'{"a": 3}')
    assert f.read_bytes() == b'{"a": 2}\n'
    assert (tmp_path / "t.jsonl.bak").read_bytes() == b'{"a": 1}\n'
    leftovers = sorted(p.name for p in tmp_path.iterdir())
    assert leftovers == ["t.jsonl", "t.jsonl.bak"]


def test_restore_failure_never_strands_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _mk(tmp_path, b'{"a": 1}\n')
    splice_write(LineIndex(str(f)), 0, b'{"a": 2}')
    real_replace = os.replace
    calls = {"n": 0}

    def flaky(src: str, dst: str) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("replace failed")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky)
    with pytest.raises(OSError):
        restore_backup(str(f))
    assert f.read_bytes() == b'{"a": 1}\n'
    tmps = list(tmp_path.glob("t.jsonl.tmp.*"))
    assert len(tmps) == 1
    assert tmps[0].read_bytes() == b'{"a": 2}\n'
