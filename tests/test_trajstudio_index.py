import json
from pathlib import Path

import pytest

from model_lab.studio.jsonl_index import LineIndex, get_index, invalidate

REPO = Path(__file__).resolve().parents[1]
RAW_FILES = (
    sorted((REPO / "trajectories" / "raw").glob("*.jsonl"))
    if (REPO / "trajectories" / "raw").is_dir()
    else []
)


def _write(p: Path, text: bytes) -> Path:
    p.write_bytes(text)
    return p


def test_index_offsets_and_roundtrip(tmp_path: Path) -> None:
    f = _write(
        tmp_path / "t.jsonl",
        b'{"a": 1}\n{"b": "\xc3\xa9"}\n\n{"c": 3}',
    )
    idx = LineIndex(str(f))
    assert len(idx) == 3
    assert idx.spans[0].offset == 0
    assert json.loads(idx.read_line(0)) == {"a": 1}
    assert json.loads(idx.read_line(1)) == {"b": "é"}
    assert json.loads(idx.read_line(2)) == {"c": 3}


def test_blank_lines_skipped_but_offsets_correct(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.jsonl", b'{"a": 1}\n   \n{"b": 2}\n')
    idx = LineIndex(str(f))
    assert len(idx) == 2
    raw = f.read_bytes()
    s = idx.spans[1]
    assert raw[s.offset : s.offset + s.length] == b'{"b": 2}\n'


def test_no_trailing_newline_last_span(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.jsonl", b'{"a": 1}\n{"b": 2}')
    idx = LineIndex(str(f))
    assert idx.spans[-1].length == len(b'{"b": 2}')
    assert idx.read_line(1) == b'{"b": 2}'


def test_cache_invalidates_on_change(tmp_path: Path) -> None:
    f = _write(tmp_path / "t.jsonl", b'{"a": 1}\n')
    i1 = get_index(str(f))
    assert get_index(str(f)) is i1
    import os
    import time

    _write(f, b'{"a": 1}\n{"b": 2}\n')
    os.utime(f, ns=(time.time_ns(), time.time_ns()))
    i2 = get_index(str(f))
    assert i2 is not i1
    assert len(i2) == 2
    invalidate(str(f))
    assert get_index(str(f)) is not i2


@pytest.mark.skipif(not RAW_FILES, reason="no real raw trajectories present")
def test_real_raw_file_roundtrip() -> None:
    idx = LineIndex(str(RAW_FILES[0]))
    assert len(idx) >= 1
    first = json.loads(idx.read_line(0))
    assert first["type"] == "metadata"
    last = json.loads(idx.read_line(len(idx) - 1))
    assert last["type"] in ("metadata", "iteration")


def test_gz_index_and_read(tmp_path: Path) -> None:
    import gzip as _gz

    data = b'{"a": 1}\n{"b": 2}\n{"c": "x"}\n'
    f = tmp_path / "t.jsonl.gz"
    with _gz.open(f, "wb") as fh:
        fh.write(data)
    idx = LineIndex(str(f))
    assert idx.is_gz
    assert len(idx) == 3
    assert json.loads(idx.read_line(2)) == {"c": "x"}
