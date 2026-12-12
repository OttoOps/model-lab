# Trajectory Studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A localhost SPA that browses, visualizes, and edits multi-GB trajectory/training JSONL files under `trajectories/` by streaming from and to disk, never loading whole files.

**Architecture:** Stdlib-only Python backend (`ThreadingHTTPServer`) exposing a JSON API over byte-offset line indexes and atomic splice-writes, serving a single self-contained vanilla-JS SPA. Spec: `docs/design/specs/2026-07-03-trajectory-studio-design.md`.

**Tech Stack:** Python 3.12 stdlib only (http.server, gzip, json, os), pytest 9.1.1 (already in venv), vanilla HTML/CSS/JS single file. NO new dependencies.

## Global Constraints

- NO new packages in the training venv. Backend is Python stdlib only.
- Python: PEP 8, type hints, ruff line length 88, few or no comments.
- Never load a whole JSONL file into memory; reads are seek+read per line, writes are chunked splice-copies.
- All API paths must resolve inside the configured root; traversal rejected with 400.
- Writes only to plain `.jsonl` (never `.gz`), always via temp file + `os.link` backup + `os.replace`.
- Run tests with `.venv/bin/python -m pytest` from the repo root (`pythonpath=["."]` is set in pyproject.toml, so `tools.*` imports work).
- Real-data read-only tests use `trajectories/raw/*.jsonl`; skip if absent. Write tests use `tmp_path` copies only. NEVER write to `trajectories/` in tests.
- Commit style: Conventional Commits, subject <= 50 chars, imperative, no body.

---

### Task 1: Package scaffold + LineIndex for plain JSONL

**Files:**
- Create: `src/model_lab/studio/__init__.py` (empty)
- Create: `src/model_lab/studio/jsonl_index.py`
- Test: `tests/test_trajstudio_index.py`

**Interfaces:**
- Produces: `LineSpan(offset: int, length: int)` frozen dataclass; `FileStat(mtime_ns: int, size: int)`; `LineIndex(path: str)` with `.path`, `.is_gz`, `.stat`, `.spans: list[LineSpan]`, `__len__`, `.read_line(i: int) -> bytes` (stripped of trailing newline); module funcs `get_index(path) -> LineIndex` (stat-validated cache) and `invalidate(path)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trajstudio_index.py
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


def test_index_offsets_and_roundtrip(tmp_path):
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


def test_blank_lines_skipped_but_offsets_correct(tmp_path):
    f = _write(tmp_path / "t.jsonl", b'{"a": 1}\n   \n{"b": 2}\n')
    idx = LineIndex(str(f))
    assert len(idx) == 2
    raw = f.read_bytes()
    s = idx.spans[1]
    assert raw[s.offset : s.offset + s.length] == b'{"b": 2}\n'


def test_no_trailing_newline_last_span(tmp_path):
    f = _write(tmp_path / "t.jsonl", b'{"a": 1}\n{"b": 2}')
    idx = LineIndex(str(f))
    assert idx.spans[-1].length == len(b'{"b": 2}')
    assert idx.read_line(1) == b'{"b": 2}'


def test_cache_invalidates_on_change(tmp_path):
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
def test_real_raw_file_roundtrip():
    idx = LineIndex(str(RAW_FILES[0]))
    assert len(idx) >= 1
    first = json.loads(idx.read_line(0))
    assert first["type"] == "metadata"
    last = json.loads(idx.read_line(len(idx) - 1))
    assert last["type"] in ("metadata", "iteration")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_index.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'tools'`

- [ ] **Step 3: Write the implementation**

Create empty `src/model_lab/studio/__init__.py`, then:

```python
# src/model_lab/studio/jsonl_index.py
from __future__ import annotations

import gzip
import os
import threading
from dataclasses import dataclass
from typing import BinaryIO


@dataclass(frozen=True)
class LineSpan:
    offset: int
    length: int


@dataclass(frozen=True)
class FileStat:
    mtime_ns: int
    size: int


def _stat(path: str) -> FileStat:
    st = os.stat(path)
    return FileStat(st.st_mtime_ns, st.st_size)


class LineIndex:
    """Byte offsets of non-blank lines; offsets are in decompressed space for .gz."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.is_gz = path.endswith(".gz")
        self.stat = _stat(path)
        self.spans: list[LineSpan] = []
        self._scan()

    def _open(self) -> BinaryIO:
        if self.is_gz:
            return gzip.open(self.path, "rb")  # type: ignore[return-value]
        return open(self.path, "rb")

    def _scan(self) -> None:
        offset = 0
        with self._open() as f:
            for line in f:
                if line.strip():
                    self.spans.append(LineSpan(offset, len(line)))
                offset += len(line)

    def __len__(self) -> int:
        return len(self.spans)

    def read_line(self, i: int) -> bytes:
        span = self.spans[i]
        with self._open() as f:
            f.seek(span.offset)
            return f.read(span.length).rstrip(b"\r\n")


_cache: dict[str, LineIndex] = {}
_lock = threading.Lock()


def get_index(path: str) -> LineIndex:
    real = os.path.realpath(path)
    with _lock:
        idx = _cache.get(real)
        if idx is not None and idx.stat == _stat(real):
            return idx
        idx = LineIndex(real)
        _cache[real] = idx
        return idx


def invalidate(path: str) -> None:
    with _lock:
        _cache.pop(os.path.realpath(path), None)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_index.py -v`
Expected: all PASS (real-file test may SKIP on machines without data)

- [ ] **Step 5: Commit**

```bash
git add tools/ tests/test_trajstudio_index.py
git commit -m "feat(studio): line-offset index for jsonl"
```

---

### Task 2: gzip support in LineIndex

**Files:**
- Modify: `src/model_lab/studio/jsonl_index.py` (no changes expected; this task VERIFIES gz behavior with tests and fixes if needed)
- Test: `tests/test_trajstudio_index.py` (append)

**Interfaces:**
- Consumes: `LineIndex` from Task 1.
- Produces: guarantee that `LineIndex` works identically for `.jsonl.gz` (offsets in decompressed space, `read_line` correct via `gzip` seek).

- [ ] **Step 1: Write the failing/verifying test**

Append to `tests/test_trajstudio_index.py`:

```python
def test_gz_index_and_read(tmp_path):
    import gzip as _gz

    data = b'{"a": 1}\n{"b": 2}\n{"c": "x"}\n'
    f = tmp_path / "t.jsonl.gz"
    with _gz.open(f, "wb") as fh:
        fh.write(data)
    idx = LineIndex(str(f))
    assert idx.is_gz
    assert len(idx) == 3
    assert json.loads(idx.read_line(2)) == {"c": "x"}
```

- [ ] **Step 2: Run test**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_index.py::test_gz_index_and_read -v`
Expected: PASS (gzip.open supports `.seek()` by re-decompressing). If it fails, fix `read_line` to skip forward by reading instead of seeking for gz.

- [ ] **Step 3: Commit**

```bash
git add tests/test_trajstudio_index.py
git commit -m "test(studio): cover gz line index"
```

---

### Task 3: Record dialects, summaries, field capping, JSON pointers

**Files:**
- Create: `src/model_lab/studio/records.py`
- Test: `tests/test_trajstudio_records.py`

**Interfaces:**
- Consumes: nothing (pure functions over bytes/objects).
- Produces:
  - `parse_line(raw: bytes) -> dict | None`
  - `detect_dialect(first: dict | None) -> str` returning one of `"raw_trajectory" | "kto" | "sft_messages" | "generic"`
  - `summarize(index: int, raw: bytes, dialect: str) -> dict` with keys `index`, `bytes`, `summary`, plus dialect extras (`iteration`, `iteration_time`, `prompt_len`, `final` for raw; `label` for kto; `parse_error` on bad JSON)
  - `cap_fields(obj, cap=FIELD_CAP, pointer="") -> Any` replacing long strings with `{"__truncated__": True, "pointer", "total", "preview"}`
  - `resolve_pointer(obj, pointer: str) -> Any` (RFC-6901 style, `~0`/`~1` unescaping)
  - `FIELD_CAP = 65536`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trajstudio_records.py
import json
from pathlib import Path

import pytest

from model_lab.studio.records import (
    FIELD_CAP,
    cap_fields,
    detect_dialect,
    parse_line,
    resolve_pointer,
    summarize,
)

REPO = Path(__file__).resolve().parents[1]


def test_parse_line_bad_json_returns_none():
    assert parse_line(b"{broken") is None
    assert parse_line(b'"just a string"') is None
    assert parse_line(b'{"ok": 1}') == {"ok": 1}


def test_detect_dialects():
    assert detect_dialect({"type": "metadata", "root_model": "m"}) == "raw_trajectory"
    assert detect_dialect({"type": "iteration", "iteration": 1}) == "raw_trajectory"
    assert detect_dialect({"prompt": [], "completion": [], "label": True}) == "kto"
    assert detect_dialect({"messages": []}) == "sft_messages"
    assert detect_dialect({"anything": 1}) == "generic"
    assert detect_dialect(None) == "generic"


def test_summarize_iteration():
    rec = {
        "type": "iteration",
        "iteration": 2,
        "prompt": [{"role": "system", "content": "s"}] * 5,
        "response": "hello world",
        "final_answer": None,
        "iteration_time": 1.5,
    }
    raw = json.dumps(rec).encode()
    s = summarize(3, raw, "raw_trajectory")
    assert s["index"] == 3
    assert s["bytes"] == len(raw)
    assert s["iteration"] == 2
    assert s["iteration_time"] == 1.5
    assert s["prompt_len"] == 5
    assert s["final"] is False
    assert "hello world" in s["summary"]


def test_summarize_kto_and_parse_error():
    rec = {
        "prompt": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "the question"},
        ],
        "completion": [{"role": "assistant", "content": "a"}],
        "label": False,
    }
    s = summarize(0, json.dumps(rec).encode(), "kto")
    assert s["label"] is False
    assert s["summary"].startswith("the question")
    bad = summarize(1, b"{broken", "kto")
    assert bad["parse_error"] is True


def test_cap_fields_truncates_and_pointers():
    obj = {"a": "x" * (FIELD_CAP + 10), "b": [{"c/d": "y" * (FIELD_CAP + 1)}], "n": 5}
    capped = cap_fields(obj)
    assert capped["a"]["__truncated__"] is True
    assert capped["a"]["pointer"] == "/a"
    assert capped["a"]["total"] == FIELD_CAP + 10
    assert len(capped["a"]["preview"]) == FIELD_CAP
    assert capped["b"][0]["c/d"]["pointer"] == "/b/0/c~1d"
    assert capped["n"] == 5


def test_resolve_pointer():
    obj = {"a": [{"b": "v"}], "c/d": "w"}
    assert resolve_pointer(obj, "") is obj
    assert resolve_pointer(obj, "/a/0/b") == "v"
    assert resolve_pointer(obj, "/c~1d") == "w"
    with pytest.raises((KeyError, IndexError, ValueError, TypeError)):
        resolve_pointer(obj, "/a/9/b")


RAW_FILES = (
    sorted((REPO / "trajectories" / "raw").glob("*.jsonl"))
    if (REPO / "trajectories" / "raw").is_dir()
    else []
)
KTO = REPO / "trajectories" / "sft" / "kto_data_v05.jsonl"


@pytest.mark.skipif(not RAW_FILES, reason="no real raw trajectories present")
def test_real_raw_dialect_and_summaries():
    from model_lab.studio.jsonl_index import LineIndex

    idx = LineIndex(str(RAW_FILES[0]))
    first = parse_line(idx.read_line(0))
    assert detect_dialect(first) == "raw_trajectory"
    s = summarize(1, idx.read_line(1), "raw_trajectory")
    assert s["iteration"] == 1
    assert s["prompt_len"] >= 1


@pytest.mark.skipif(not KTO.is_file(), reason="no real KTO file present")
def test_real_kto_dialect():
    from model_lab.studio.jsonl_index import LineIndex

    idx = LineIndex(str(KTO))
    first = parse_line(idx.read_line(0))
    assert detect_dialect(first) == "kto"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_records.py -v`
Expected: FAIL with `ModuleNotFoundError` on `records`

- [ ] **Step 3: Write the implementation**

```python
# src/model_lab/studio/records.py
from __future__ import annotations

import json
from typing import Any

FIELD_CAP = 65536


def parse_line(raw: bytes) -> dict[str, Any] | None:
    try:
        rec = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return rec if isinstance(rec, dict) else None


def detect_dialect(first: dict[str, Any] | None) -> str:
    if first is None:
        return "generic"
    if first.get("type") in ("metadata", "iteration"):
        return "raw_trajectory"
    if {"prompt", "completion", "label"} <= first.keys():
        return "kto"
    if "messages" in first:
        return "sft_messages"
    return "generic"


def _first_content(msgs: Any) -> str:
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") != "system":
                return str(m.get("content", ""))[:160]
    return ""


def summarize(index: int, raw: bytes, dialect: str) -> dict[str, Any]:
    out: dict[str, Any] = {"index": index, "bytes": len(raw)}
    rec = parse_line(raw)
    if rec is None:
        out["parse_error"] = True
        out["summary"] = raw[:160].decode("utf-8", "replace")
        return out
    if dialect == "raw_trajectory":
        if rec.get("type") == "metadata":
            out["summary"] = f"metadata: {rec.get('root_model', '?')}"
        else:
            out["iteration"] = rec.get("iteration")
            out["iteration_time"] = rec.get("iteration_time")
            prompt = rec.get("prompt")
            out["prompt_len"] = len(prompt) if isinstance(prompt, list) else None
            out["final"] = rec.get("final_answer") is not None
            out["summary"] = (
                f"iter {rec.get('iteration')}: {str(rec.get('response', ''))[:120]}"
            )
    elif dialect == "kto":
        out["label"] = bool(rec.get("label"))
        out["summary"] = _first_content(rec.get("prompt"))
    elif dialect == "sft_messages":
        out["summary"] = _first_content(rec.get("messages"))
    else:
        out["summary"] = raw[:160].decode("utf-8", "replace")
    return out


def _esc(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def cap_fields(obj: Any, cap: int = FIELD_CAP, pointer: str = "") -> Any:
    if isinstance(obj, str) and len(obj) > cap:
        return {
            "__truncated__": True,
            "pointer": pointer,
            "total": len(obj),
            "preview": obj[:cap],
        }
    if isinstance(obj, dict):
        return {k: cap_fields(v, cap, f"{pointer}/{_esc(k)}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [cap_fields(v, cap, f"{pointer}/{i}") for i, v in enumerate(obj)]
    return obj


def resolve_pointer(obj: Any, pointer: str) -> Any:
    if pointer in ("", "/"):
        return obj
    for part in pointer.lstrip("/").split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        obj = obj[int(key)] if isinstance(obj, list) else obj[key]
    return obj
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_records.py -v`
Expected: all PASS (real-data tests may SKIP)

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/studio/records.py tests/test_trajstudio_records.py
git commit -m "feat(studio): dialects, summaries, field caps"
```

---

### Task 4: Splice editor (replace/delete/restore, atomic, .bak)

**Files:**
- Create: `src/model_lab/studio/editor.py`
- Test: `tests/test_trajstudio_editor.py`

**Interfaces:**
- Consumes: `LineIndex`, `invalidate` from `jsonl_index`.
- Produces:
  - `splice_write(index: LineIndex, line_no: int, new_line: bytes | None) -> None` - `new_line=None` deletes the line; raises `ValueError` on gz.
  - `restore_backup(path: str) -> None` - swaps `path` and `path + ".bak"`; raises `FileNotFoundError` if no `.bak`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trajstudio_editor.py
import json

import pytest

from model_lab.studio.editor import restore_backup, splice_write
from model_lab.studio.jsonl_index import LineIndex


def _mk(tmp_path, content: bytes):
    f = tmp_path / "t.jsonl"
    f.write_bytes(content)
    return f


def test_replace_middle_line(tmp_path):
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}\n{"c": 3}\n')
    splice_write(LineIndex(str(f)), 1, b'{"b": 99}')
    assert f.read_bytes() == b'{"a": 1}\n{"b": 99}\n{"c": 3}\n'
    assert (tmp_path / "t.jsonl.bak").read_bytes() == b'{"a": 1}\n{"b": 2}\n{"c": 3}\n'


def test_delete_line(tmp_path):
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}\n{"c": 3}\n')
    splice_write(LineIndex(str(f)), 1, None)
    assert f.read_bytes() == b'{"a": 1}\n{"c": 3}\n'


def test_replace_last_line_preserves_no_trailing_newline(tmp_path):
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}')
    splice_write(LineIndex(str(f)), 1, b'{"b": 3}')
    assert f.read_bytes() == b'{"a": 1}\n{"b": 3}'


def test_untouched_bytes_identical_on_multimb_line(tmp_path):
    big = json.dumps({"blob": "x" * 3_000_000}).encode()
    f = _mk(tmp_path, b'{"a": 1}\n' + big + b'\n{"c": 3}\n')
    splice_write(LineIndex(str(f)), 2, b'{"c": 4}')
    out = f.read_bytes()
    assert out.startswith(b'{"a": 1}\n' + big + b"\n")
    assert out.endswith(b'{"c": 4}\n')


def test_gz_is_readonly(tmp_path):
    import gzip

    f = tmp_path / "t.jsonl.gz"
    with gzip.open(f, "wb") as fh:
        fh.write(b'{"a": 1}\n')
    with pytest.raises(ValueError):
        splice_write(LineIndex(str(f)), 0, b'{"a": 2}')


def test_restore_backup_swaps(tmp_path):
    f = _mk(tmp_path, b'{"a": 1}\n')
    splice_write(LineIndex(str(f)), 0, b'{"a": 2}')
    restore_backup(str(f))
    assert f.read_bytes() == b'{"a": 1}\n'
    assert (tmp_path / "t.jsonl.bak").read_bytes() == b'{"a": 2}\n'
    (tmp_path / "t.jsonl.bak").unlink()
    with pytest.raises(FileNotFoundError):
        restore_backup(str(f))


def test_no_stale_tmp_left_behind(tmp_path):
    f = _mk(tmp_path, b'{"a": 1}\n{"b": 2}\n')
    splice_write(LineIndex(str(f)), 0, b'{"a": 9}')
    leftovers = [p.name for p in tmp_path.iterdir()]
    assert sorted(leftovers) == ["t.jsonl", "t.jsonl.bak"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_editor.py -v`
Expected: FAIL with `ModuleNotFoundError` on `editor`

- [ ] **Step 3: Write the implementation**

```python
# src/model_lab/studio/editor.py
from __future__ import annotations

import os
from typing import BinaryIO

from .jsonl_index import LineIndex, invalidate

_COPY_CHUNK = 1 << 20


def _copy_range(src: BinaryIO, dst: BinaryIO, start: int, end: int | None) -> None:
    src.seek(start)
    remaining = None if end is None else end - start
    while remaining is None or remaining > 0:
        n = _COPY_CHUNK if remaining is None else min(_COPY_CHUNK, remaining)
        buf = src.read(n)
        if not buf:
            break
        dst.write(buf)
        if remaining is not None:
            remaining -= len(buf)


def splice_write(index: LineIndex, line_no: int, new_line: bytes | None) -> None:
    if index.is_gz:
        raise ValueError("gz files are read-only")
    path = index.path
    span = index.spans[line_no]
    tmp = f"{path}.tmp.{os.getpid()}"
    try:
        with open(path, "rb") as src, open(tmp, "wb") as dst:
            src.seek(span.offset + span.length - 1)
            had_newline = src.read(1) == b"\n"
            _copy_range(src, dst, 0, span.offset)
            if new_line is not None:
                dst.write(new_line + (b"\n" if had_newline else b""))
            _copy_range(src, dst, span.offset + span.length, None)
            dst.flush()
            os.fsync(dst.fileno())
        bak = path + ".bak"
        if os.path.exists(bak):
            os.remove(bak)
        os.link(path, bak)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    invalidate(path)


def restore_backup(path: str) -> None:
    bak = path + ".bak"
    if not os.path.exists(bak):
        raise FileNotFoundError(bak)
    tmp = f"{path}.tmp.{os.getpid()}"
    os.replace(path, tmp)
    os.replace(bak, path)
    os.replace(tmp, bak)
    invalidate(path)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_editor.py -v`
Expected: all PASS

- [ ] **Step 5: Run the full studio suite to catch regressions**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_index.py tests/test_trajstudio_records.py tests/test_trajstudio_editor.py -q`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add src/model_lab/studio/editor.py tests/test_trajstudio_editor.py
git commit -m "feat(studio): atomic splice writes with .bak"
```

---

### Task 5: HTTP server - read endpoints + path safety

**Files:**
- Create: `src/model_lab/studio/server.py`
- Test: `tests/test_trajstudio_api.py`

**Interfaces:**
- Consumes: `get_index`, `records.*` from earlier tasks.
- Produces:
  - `make_server(root: Path, port: int = 0) -> ThreadingHTTPServer` (binds 127.0.0.1; port 0 = ephemeral; cleans stale `*.jsonl.tmp.*` under root at startup)
  - `ApiError(status: int, message: str)`
  - GET `/api/tree` -> `{"root": str, "files": [{"path", "size", "mtime_ns", "readonly"}]}` (`.jsonl` + `.jsonl.gz`, sorted, `.bak`/`.tmp` excluded)
  - GET `/api/file?path=REL&start=N&count=M` -> `{"path", "dialect", "total", "mtime_ns", "size", "records": [summaries]}` (count capped at 1000)
  - GET `/api/record?path=REL&i=N[&full=1]` -> `{"index", "record", "bytes"}` capped unless `full=1`; parse errors -> `{"index", "parse_error": true, "raw"}`
  - GET `/api/field?path=REL&i=N&pointer=P&offset=O&length=L` -> `{"total", "offset", "chunk"}` (length capped at 1MB; non-string values JSON-encoded)
  - GET `/` -> serves `static/index.html`
  - Any path escaping root -> 400; missing file -> 404

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_trajstudio_api.py
import gzip
import json
import threading
import urllib.request
from pathlib import Path
from urllib.error import HTTPError

import pytest

from model_lab.studio.server import make_server

BIG = "z" * 200_000


@pytest.fixture()
def tree(tmp_path):
    (tmp_path / "raw").mkdir()
    traj = [
        {"type": "metadata", "root_model": "m", "max_depth": 3},
        {
            "type": "iteration",
            "iteration": 1,
            "prompt": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": BIG},
            ],
            "response": "resp",
            "code_blocks": ["print(1)"],
            "final_answer": None,
            "iteration_time": 2.5,
        },
    ]
    (tmp_path / "raw" / "run.jsonl").write_text(
        "\n".join(json.dumps(r) for r in traj) + "\n"
    )
    kto = [
        {
            "prompt": [{"role": "user", "content": "q"}],
            "completion": [{"role": "assistant", "content": "a"}],
            "label": True,
        },
        {
            "prompt": [{"role": "user", "content": "q2"}],
            "completion": [{"role": "assistant", "content": "a2"}],
            "label": False,
        },
    ]
    (tmp_path / "kto.jsonl").write_text("\n".join(json.dumps(r) for r in kto) + "\n")
    with gzip.open(tmp_path / "old.jsonl.gz", "wb") as fh:
        fh.write(b'{"messages": [{"role": "user", "content": "hi"}]}\n')
    (tmp_path / "kto.jsonl.tmp.999").write_text("stale")
    return tmp_path


@pytest.fixture()
def base(tree):
    server = make_server(tree, 0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _get(url):
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


def test_stale_tmp_cleaned(base, tree):
    assert not list(tree.glob("*.tmp.*"))


def test_tree(base):
    t = _get(f"{base}/api/tree")
    paths = {f["path"]: f for f in t["files"]}
    assert set(paths) == {"raw/run.jsonl", "kto.jsonl", "old.jsonl.gz"}
    assert paths["old.jsonl.gz"]["readonly"] is True
    assert paths["kto.jsonl"]["readonly"] is False


def test_file_summaries(base):
    r = _get(f"{base}/api/file?path=raw/run.jsonl&start=0&count=10")
    assert r["dialect"] == "raw_trajectory"
    assert r["total"] == 2
    assert r["records"][1]["iteration"] == 1
    assert r["records"][1]["prompt_len"] == 2
    k = _get(f"{base}/api/file?path=kto.jsonl")
    assert k["dialect"] == "kto"
    assert [x["label"] for x in k["records"]] == [True, False]


def test_record_capped_and_full(base):
    r = _get(f"{base}/api/record?path=raw/run.jsonl&i=1")
    cap = r["record"]["prompt"][1]["content"]
    assert cap["__truncated__"] is True
    assert cap["total"] == len(BIG)
    assert cap["pointer"] == "/prompt/1/content"
    full = _get(f"{base}/api/record?path=raw/run.jsonl&i=1&full=1")
    assert full["record"]["prompt"][1]["content"] == BIG


def test_field_chunks(base):
    r = _get(
        f"{base}/api/field?path=raw/run.jsonl&i=1"
        "&pointer=/prompt/1/content&offset=100000&length=1000"
    )
    assert r["total"] == len(BIG)
    assert r["chunk"] == BIG[100000:101000]


def test_traversal_rejected(base):
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/file?path=../../etc/passwd")
    assert e.value.code == 400


def test_missing_file_404(base):
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/file?path=nope.jsonl")
    assert e.value.code == 404


def test_bad_index_404(base):
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/record?path=kto.jsonl&i=99")
    assert e.value.code == 404
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_api.py -v`
Expected: FAIL with `ModuleNotFoundError` on `server`

- [ ] **Step 3: Write the implementation**

```python
# src/model_lab/studio/server.py
from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import records
from .jsonl_index import LineIndex, get_index

STATIC_DIR = Path(__file__).parent / "static"


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class StudioHandler(BaseHTTPRequestHandler):
    root: Path
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _send_json(self, obj: object, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, name: str) -> None:
        body = (STATIC_DIR / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _query(self) -> tuple[str, dict[str, str]]:
        u = urlparse(self.path)
        return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

    def _safe_path(self, rel: str, for_write: bool = False) -> Path:
        if not rel:
            raise ApiError(400, "missing path")
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise ApiError(400, "path escapes root")
        if for_write and p.suffix != ".jsonl":
            raise ApiError(400, "only .jsonl files are editable")
        if not p.is_file():
            raise ApiError(404, f"not found: {rel}")
        return p

    def _line_no(self, q: dict[str, str], idx: LineIndex) -> int:
        try:
            i = int(q.get("i", ""))
        except ValueError:
            raise ApiError(400, "bad record index") from None
        if not 0 <= i < len(idx):
            raise ApiError(404, "record index out of range")
        return i

    def do_GET(self) -> None:
        try:
            path, q = self._query()
            if path in ("/", "/index.html"):
                self._send_static("index.html")
            elif path == "/api/tree":
                self._send_json(self._tree())
            elif path == "/api/file":
                self._api_file(q)
            elif path == "/api/record":
                self._api_record(q)
            elif path == "/api/field":
                self._api_field(q)
            else:
                raise ApiError(404, "not found")
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)

    def _tree(self) -> dict[str, object]:
        files = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames.sort()
            for name in sorted(filenames):
                if not (name.endswith(".jsonl") or name.endswith(".jsonl.gz")):
                    continue
                p = Path(dirpath) / name
                st = p.stat()
                files.append(
                    {
                        "path": str(p.relative_to(self.root)),
                        "size": st.st_size,
                        "mtime_ns": st.st_mtime_ns,
                        "readonly": name.endswith(".gz"),
                    }
                )
        return {"root": str(self.root), "files": files}

    def _dialect(self, idx: LineIndex) -> str:
        first = records.parse_line(idx.read_line(0)) if len(idx) else None
        return records.detect_dialect(first)

    def _api_file(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""))
        idx = get_index(str(p))
        start = max(0, int(q.get("start", 0)))
        count = min(int(q.get("count", 200)), 1000)
        dialect = self._dialect(idx)
        items = [
            records.summarize(i, idx.read_line(i), dialect)
            for i in range(start, min(start + count, len(idx)))
        ]
        self._send_json(
            {
                "path": q["path"],
                "dialect": dialect,
                "total": len(idx),
                "mtime_ns": idx.stat.mtime_ns,
                "size": idx.stat.size,
                "records": items,
            }
        )

    def _api_record(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""))
        idx = get_index(str(p))
        i = self._line_no(q, idx)
        raw = idx.read_line(i)
        rec = records.parse_line(raw)
        if rec is None:
            self._send_json(
                {"index": i, "parse_error": True, "raw": raw.decode("utf-8", "replace")}
            )
            return
        body = rec if q.get("full") == "1" else records.cap_fields(rec)
        self._send_json({"index": i, "record": body, "bytes": len(raw)})

    def _api_field(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""))
        idx = get_index(str(p))
        i = self._line_no(q, idx)
        rec = records.parse_line(idx.read_line(i))
        if rec is None:
            raise ApiError(400, "record is not valid JSON")
        try:
            value = records.resolve_pointer(rec, q.get("pointer", ""))
        except (KeyError, IndexError, ValueError, TypeError):
            raise ApiError(400, "bad pointer") from None
        if not isinstance(value, str):
            value = json.dumps(value)
        offset = max(0, int(q.get("offset", 0)))
        length = min(int(q.get("length", 262144)), 1 << 20)
        self._send_json(
            {
                "total": len(value),
                "offset": offset,
                "chunk": value[offset : offset + length],
            }
        )


def _clean_stale_tmp(root: Path) -> None:
    for p in root.rglob("*.jsonl.tmp.*"):
        p.unlink(missing_ok=True)


def make_server(root: Path, port: int = 0) -> ThreadingHTTPServer:
    resolved = root.resolve()
    _clean_stale_tmp(resolved)

    class Handler(StudioHandler):
        pass

    Handler.root = resolved
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_api.py -v`
Expected: all PASS. NOTE: `test_stale_tmp_cleaned` also exercises startup cleanup; `GET /` will 500 until Task 7 adds `static/index.html` - no test covers it yet, that is expected.

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/studio/server.py tests/test_trajstudio_api.py
git commit -m "feat(studio): read API with path safety"
```

---

### Task 6: HTTP server - mutation endpoints (PUT/DELETE/label/restore)

**Files:**
- Modify: `src/model_lab/studio/server.py`
- Test: `tests/test_trajstudio_api.py` (append)

**Interfaces:**
- Consumes: `editor.splice_write`, `editor.restore_backup`.
- Produces:
  - PUT `/api/record?path=REL&i=N&mtime_ns=M&size=S` body=new record JSON -> `{"ok": true, "total", "mtime_ns", "size"}` (fresh stats for the client's next stale check)
  - DELETE `/api/record?path=REL&i=N&mtime_ns=M&size=S` -> same shape
  - POST `/api/kto_label?path=REL&i=N&label=true|false&mtime_ns=M&size=S` -> same shape (server-side flip; avoids clients writing back truncated content)
  - POST `/api/restore?path=REL` -> same shape
  - Stale `mtime_ns`/`size` mismatch -> 409; gz or non-.jsonl target -> 400; invalid body JSON -> 400

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_trajstudio_api.py`:

```python
def _stats(base, path):
    r = _get(f"{base}/api/file?path={path}&count=1")
    return r["mtime_ns"], r["size"]


def _mutate(base, method, url, body=None):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(f"{base}{url}", data=data, method=method)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_put_replaces_record(base):
    m, s = _stats(base, "kto.jsonl")
    new = {
        "prompt": [{"role": "user", "content": "q"}],
        "completion": [{"role": "assistant", "content": "EDITED"}],
        "label": True,
    }
    r = _mutate(
        base, "PUT", f"/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}", new
    )
    assert r["ok"] is True
    got = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")
    assert got["record"]["completion"][0]["content"] == "EDITED"


def test_stale_write_409(base):
    with pytest.raises(HTTPError) as e:
        _mutate(
            base,
            "PUT",
            "/api/record?path=kto.jsonl&i=0&mtime_ns=1&size=1",
            {"prompt": [], "completion": [], "label": False},
        )
    assert e.value.code == 409


def test_put_invalid_json_400(base):
    m, s = _stats(base, "kto.jsonl")
    req = urllib.request.Request(
        f"{base}/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}",
        data=b"{broken",
        method="PUT",
    )
    with pytest.raises(HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_delete_record(base):
    m, s = _stats(base, "kto.jsonl")
    r = _mutate(base, "DELETE", f"/api/record?path=kto.jsonl&i=1&mtime_ns={m}&size={s}")
    assert r["total"] == 1


def test_kto_label_flip(base):
    m, s = _stats(base, "kto.jsonl")
    _mutate(
        base,
        "POST",
        f"/api/kto_label?path=kto.jsonl&i=0&label=false&mtime_ns={m}&size={s}",
    )
    got = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")
    assert got["record"]["label"] is False


def test_restore(base):
    m, s = _stats(base, "kto.jsonl")
    orig = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")["record"]
    flipped = dict(orig, label=not orig["label"])
    _mutate(
        base, "PUT", f"/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}", flipped
    )
    _mutate(base, "POST", "/api/restore?path=kto.jsonl")
    got = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")
    assert got["record"]["label"] == orig["label"]


def test_gz_write_rejected(base):
    with pytest.raises(HTTPError) as e:
        _mutate(base, "DELETE", "/api/record?path=old.jsonl.gz&i=0&mtime_ns=1&size=1")
    assert e.value.code == 400
```

NOTE: these tests mutate the `tree` fixture's temp files; fixtures are function-scoped so each test gets a fresh tree.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_api.py -v -k "put or stale or delete_record or label or restore or gz_write"`
Expected: FAIL with HTTP 501 ("Unsupported method") wrapped as HTTPError

- [ ] **Step 3: Write the implementation**

Add to `StudioHandler` in `src/model_lab/studio/server.py` (and add `from . import editor` plus `from .jsonl_index import invalidate` imports; `records` already imported):

<!-- fmt: off -->
```python
    def _check_stale(self, q: dict[str, str], idx: LineIndex) -> None:
        m, s = q.get("mtime_ns"), q.get("size")
        if m is None or s is None:
            raise ApiError(400, "missing mtime_ns/size params")
        if int(m) != idx.stat.mtime_ns or int(s) != idx.stat.size:
            raise ApiError(409, "file changed on disk; reload")

    def _fresh_stats(self, p: Path) -> dict[str, object]:
        idx = get_index(str(p))
        return {
            "ok": True,
            "total": len(idx),
            "mtime_ns": idx.stat.mtime_ns,
            "size": idx.stat.size,
        }

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(n)

    def do_PUT(self) -> None:
        try:
            path, q = self._query()
            if path != "/api/record":
                raise ApiError(404, "not found")
            p = self._safe_path(q.get("path", ""), for_write=True)
            idx = get_index(str(p))
            i = self._line_no(q, idx)
            self._check_stale(q, idx)
            try:
                rec = json.loads(self._read_body())
            except json.JSONDecodeError as e:
                raise ApiError(400, f"invalid JSON: {e}") from None
            editor.splice_write(idx, i, json.dumps(rec, ensure_ascii=False).encode())
            self._send_json(self._fresh_stats(p))
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)

    def do_DELETE(self) -> None:
        try:
            path, q = self._query()
            if path != "/api/record":
                raise ApiError(404, "not found")
            p = self._safe_path(q.get("path", ""), for_write=True)
            idx = get_index(str(p))
            i = self._line_no(q, idx)
            self._check_stale(q, idx)
            editor.splice_write(idx, i, None)
            self._send_json(self._fresh_stats(p))
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)

    def do_POST(self) -> None:
        try:
            path, q = self._query()
            if path == "/api/kto_label":
                self._api_kto_label(q)
            elif path == "/api/restore":
                p = self._safe_path(q.get("path", ""), for_write=True)
                editor.restore_backup(str(p))
                self._send_json(self._fresh_stats(p))
            else:
                raise ApiError(404, "not found")
        except FileNotFoundError:
            self._send_json({"error": "no .bak to restore"}, 404)
        except ApiError as e:
            self._send_json({"error": e.message}, e.status)

    def _api_kto_label(self, q: dict[str, str]) -> None:
        p = self._safe_path(q.get("path", ""), for_write=True)
        idx = get_index(str(p))
        i = self._line_no(q, idx)
        self._check_stale(q, idx)
        rec = records.parse_line(idx.read_line(i))
        if rec is None or "label" not in rec:
            raise ApiError(400, "not a KTO record")
        rec["label"] = q.get("label") == "true"
        editor.splice_write(idx, i, json.dumps(rec, ensure_ascii=False).encode())
        self._send_json(self._fresh_stats(p))
```
<!-- fmt: on -->

- [ ] **Step 4: Run the full API suite**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_api.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/studio/server.py tests/test_trajstudio_api.py
git commit -m "feat(studio): mutation API with stale guard"
```

---

### Task 7: CLI entry point + SPA shell (tree, record list, JSON tab)

**Files:**
- Create: `src/model_lab/studio/__main__.py`
- Create: `src/model_lab/studio/static/index.html`
- Test: `tests/test_trajstudio_api.py` (append static-serving test)

**Interfaces:**
- Consumes: `make_server`.
- Produces: `python -m model_lab.studio [--root trajectories] [--port 8765]`; `GET /` returns HTML containing `<title>Trajectory Studio</title>`. Frontend globals used by Task 8: `state` object, `api(path)` fetch helper, `el(tag, cls, text)` DOM helper, `renderDetail()` dispatcher with per-dialect hooks.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_trajstudio_api.py`:

```python
def test_index_html_served(base):
    with urllib.request.urlopen(f"{base}/") as r:
        html = r.read().decode()
    assert "<title>Trajectory Studio</title>" in html
```

Run: `.venv/bin/python -m pytest tests/test_trajstudio_api.py::test_index_html_served -v`
Expected: FAIL (500/FileNotFoundError - static dir missing)

- [ ] **Step 2: Write `__main__.py`**

```python
# src/model_lab/studio/__main__.py
from __future__ import annotations

import argparse
from pathlib import Path

from .server import make_server


def main() -> None:
    ap = argparse.ArgumentParser(description="Trajectory Studio")
    ap.add_argument("--root", type=Path, default=Path("trajectories"))
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not args.root.is_dir():
        raise SystemExit(f"root is not a directory: {args.root}")
    server = make_server(args.root, args.port)
    print(
        f"Trajectory Studio: http://127.0.0.1:{server.server_address[1]}/"
        f"  root={args.root.resolve()}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Write the SPA shell**

`src/model_lab/studio/static/index.html` - complete file (Task 8 extends the `VIEWS` object and edit handlers in place; write it exactly as below now):

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Trajectory Studio</title>
<style>
:root { --bg:#111418; --panel:#1a1f26; --line:#2a3038; --fg:#d7dde4; --dim:#8a94a0;
        --acc:#4da3ff; --good:#37b26c; --bad:#e05555; --warn:#e0a03f; }
* { box-sizing:border-box; }
body { margin:0; font:13px/1.45 system-ui,sans-serif; background:var(--bg);
       color:var(--fg); height:100vh; display:flex; flex-direction:column; }
header { padding:6px 12px; border-bottom:1px solid var(--line);
         display:flex; gap:12px; align-items:center; }
header h1 { font-size:14px; margin:0; color:var(--acc); }
#stats { color:var(--dim); }
main { flex:1; display:grid; grid-template-columns:280px 380px 1fr; min-height:0; }
main>section { border-right:1px solid var(--line); overflow:auto; min-width:0; }
#tree .dir { padding:6px 10px 2px; color:var(--dim); font-weight:600; }
#tree .file { padding:3px 10px 3px 18px; cursor:pointer; white-space:nowrap;
              overflow:hidden; text-overflow:ellipsis; }
#tree .file:hover { background:var(--panel); }
#tree .file.sel { background:var(--panel); color:var(--acc); }
#tree .sz { color:var(--dim); font-size:11px; margin-left:6px; }
#list { position:relative; }
#listInner { position:relative; }
.row { position:absolute; left:0; right:0; height:44px; padding:4px 10px;
       border-bottom:1px solid var(--line); cursor:pointer; overflow:hidden; }
.row:hover { background:var(--panel); }
.row.sel { background:var(--panel); box-shadow:inset 2px 0 var(--acc); }
.row .meta { color:var(--dim); font-size:11px; display:flex; gap:8px; }
.row .sum { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.badge { padding:0 6px; border-radius:8px; font-size:11px; }
.badge.true { background:var(--good); color:#fff; } .badge.false { background:var(--bad); color:#fff; }
.badge.err { background:var(--warn); color:#000; }
#detail { padding:10px; }
#tabs { display:flex; gap:4px; margin-bottom:8px; }
#tabs button { background:var(--panel); color:var(--fg); border:1px solid var(--line);
               padding:4px 12px; cursor:pointer; border-radius:4px 4px 0 0; }
#tabs button.sel { border-bottom-color:var(--acc); color:var(--acc); }
.msg { border:1px solid var(--line); border-radius:6px; margin:8px 0; }
.msg .role { padding:2px 8px; font-size:11px; font-weight:600; color:var(--dim);
             border-bottom:1px solid var(--line); }
.msg.user .role { color:var(--acc); } .msg.assistant .role { color:var(--good); }
.msg .body { padding:6px 8px; white-space:pre-wrap; word-break:break-word; }
pre.code { background:#0b0e12; border:1px solid var(--line); padding:8px; margin:6px 0;
           overflow-x:auto; border-radius:4px; color:#9ecbff; }
button.act { background:var(--panel); color:var(--fg); border:1px solid var(--line);
             padding:3px 10px; cursor:pointer; border-radius:4px; margin-right:6px; }
button.act:disabled { opacity:.4; cursor:default; }
button.danger { border-color:var(--bad); color:var(--bad); }
textarea { width:100%; height:60vh; background:#0b0e12; color:var(--fg);
           border:1px solid var(--line); font:12px/1.4 monospace; padding:8px; }
details { margin-left:14px; } details>summary { cursor:pointer; color:var(--dim); }
.kv { color:var(--dim); } .kv b { color:var(--fg); font-weight:500; }
#toast { position:fixed; bottom:14px; right:14px; background:var(--panel);
         border:1px solid var(--warn); padding:8px 14px; border-radius:6px; display:none; }
.timeline { display:flex; gap:2px; align-items:flex-end; height:36px; margin:4px 0; }
.timeline .bar { background:var(--acc); min-width:8px; cursor:pointer; opacity:.7; }
.timeline .bar.sel { opacity:1; outline:1px solid #fff; }
.trunc { color:var(--warn); font-size:11px; }
</style>
</head>
<body>
<header><h1>Trajectory Studio</h1><span id="fileLabel"></span><span id="stats"></span></header>
<main>
  <section id="tree"></section>
  <section id="list"><div id="listInner"></div></section>
  <section id="detail"><div id="tabs"></div><div id="pane">Select a file.</div></section>
</main>
<div id="toast"></div>
<script>
"use strict";
const ROW_H = 44, PAGE = 200;
const state = { file: null, dialect: null, total: 0, mtimeNs: null, size: null,
                sums: new Map(), pagesLoading: new Set(), sel: null, rec: null,
                tab: "view", readonly: false };
const $ = (id) => document.getElementById(id);
function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function toast(msg) {
  const t = $("toast"); t.textContent = msg; t.style.display = "block";
  clearTimeout(t._h); t._h = setTimeout(() => t.style.display = "none", 4000);
}
async function api(path, opts) {
  const r = await fetch(path, opts);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.status);
  return j;
}
function fmtBytes(n) {
  if (n > 1048576) return (n / 1048576).toFixed(1) + "MB";
  if (n > 1024) return (n / 1024).toFixed(1) + "KB";
  return n + "B";
}
function staleQS() { return `&mtime_ns=${state.mtimeNs}&size=${state.size}`; }

async function loadTree() {
  const t = await api("/api/tree");
  const box = $("tree"); box.textContent = "";
  let lastDir = null;
  for (const f of t.files) {
    const dir = f.path.includes("/") ? f.path.slice(0, f.path.lastIndexOf("/")) : ".";
    if (dir !== lastDir) { box.appendChild(el("div", "dir", dir)); lastDir = dir; }
    const row = el("div", "file", f.path.split("/").pop() + (f.readonly ? " 🔒" : ""));
    row.appendChild(el("span", "sz", fmtBytes(f.size)));
    row.dataset.path = f.path; row.dataset.readonly = f.readonly;
    row.onclick = () => openFile(f.path, f.readonly, row);
    box.appendChild(row);
  }
}

async function openFile(path, readonly, rowEl) {
  document.querySelectorAll("#tree .file.sel").forEach(e => e.classList.remove("sel"));
  if (rowEl) rowEl.classList.add("sel");
  state.file = path; state.readonly = readonly; state.sums.clear();
  state.pagesLoading.clear(); state.sel = null; state.rec = null;
  const r = await fetchPage(0);
  state.dialect = r.dialect; state.total = r.total;
  state.mtimeNs = r.mtime_ns; state.size = r.size;
  $("fileLabel").textContent = path + (readonly ? " (read-only)" : "");
  $("stats").textContent = `${r.total} records · ${r.dialect} · ${fmtBytes(r.size)}`;
  $("listInner").style.height = (state.total * ROW_H) + "px";
  $("pane").textContent = "Select a record."; $("tabs").textContent = "";
  renderList();
}

async function fetchPage(page) {
  if (state.pagesLoading.has(page)) return null;
  state.pagesLoading.add(page);
  const r = await api(`/api/file?path=${encodeURIComponent(state.file)}&start=${page * PAGE}&count=${PAGE}`);
  for (const s of r.records) state.sums.set(s.index, s);
  state.pagesLoading.delete(page);
  return r;
}

function renderList() {
  const list = $("list"), inner = $("listInner");
  inner.textContent = "";
  const first = Math.floor(list.scrollTop / ROW_H);
  const visible = Math.ceil(list.clientHeight / ROW_H) + 4;
  const missing = new Set();
  for (let i = Math.max(0, first - 2); i < Math.min(state.total, first + visible); i++) {
    const s = state.sums.get(i);
    if (!s) { missing.add(Math.floor(i / PAGE)); continue; }
    const row = el("div", "row" + (i === state.sel ? " sel" : ""));
    row.style.top = (i * ROW_H) + "px";
    const meta = el("div", "meta");
    meta.appendChild(el("span", "", "#" + i));
    meta.appendChild(el("span", "", fmtBytes(s.bytes)));
    if (s.parse_error) meta.appendChild(el("span", "badge err", "parse-error"));
    if ("label" in s) meta.appendChild(el("span", "badge " + s.label, String(s.label)));
    if (s.iteration != null) meta.appendChild(el("span", "", "iter " + s.iteration));
    if (s.iteration_time != null) meta.appendChild(el("span", "", s.iteration_time.toFixed(1) + "s"));
    row.appendChild(meta);
    row.appendChild(el("div", "sum", s.summary || ""));
    row.onclick = () => selectRecord(i);
    inner.appendChild(row);
  }
  for (const p of missing) fetchPage(p).then(r => { if (r) renderList(); });
}
$("list").addEventListener("scroll", renderList);

async function selectRecord(i) {
  state.sel = i; state.tab = "view";
  state.rec = await api(`/api/record?path=${encodeURIComponent(state.file)}&i=${i}`);
  renderList(); renderTabs(); renderDetail();
}

function renderTabs() {
  const tabs = $("tabs"); tabs.textContent = "";
  for (const t of ["view", "json", "edit"]) {
    const b = el("button", t === state.tab ? "sel" : "", t.toUpperCase());
    b.onclick = () => { state.tab = t; renderTabs(); renderDetail(); };
    tabs.appendChild(b);
  }
}

function jsonTree(obj, key) {
  if (obj !== null && typeof obj === "object") {
    if (obj.__truncated__ === true) {
      const d = el("div", "kv");
      d.appendChild(el("b", "", key + ": "));
      d.appendChild(el("span", "trunc",
        `[truncated string, ${fmtBytes(obj.total)}] `));
      d.appendChild(loadFullButton(obj, d));
      const pv = el("div", "msg"); pv.appendChild(el("div", "body", obj.preview));
      d.appendChild(pv);
      return d;
    }
    const d = document.createElement("details");
    const isArr = Array.isArray(obj);
    d.appendChild(el("summary", "", `${key}: ${isArr ? "[" + obj.length + "]" : "{…}"}`));
    const entries = isArr ? obj.map((v, i) => [i, v]) : Object.entries(obj);
    for (const [k, v] of entries) d.appendChild(jsonTree(v, String(k)));
    return d;
  }
  const leaf = el("div", "kv");
  leaf.appendChild(el("b", "", key + ": "));
  leaf.appendChild(el("span", "", JSON.stringify(obj)));
  return leaf;
}

function loadFullButton(marker, container) {
  const b = el("button", "act", "load full");
  b.onclick = async () => {
    b.disabled = true;
    let text = "", offset = 0;
    while (offset < marker.total) {
      const c = await api(`/api/field?path=${encodeURIComponent(state.file)}&i=${state.sel}` +
        `&pointer=${encodeURIComponent(marker.pointer)}&offset=${offset}&length=262144`);
      text += c.chunk; offset += c.chunk.length;
      if (!c.chunk.length) break;
    }
    const pre = el("div", "msg");
    pre.appendChild(el("div", "body", text));
    container.appendChild(pre); b.remove();
  };
  return b;
}

function contentBody(content) {
  const box = el("div");
  if (content !== null && typeof content === "object" && content.__truncated__) {
    box.appendChild(el("span", "trunc", `[truncated, ${fmtBytes(content.total)} total] `));
    box.appendChild(loadFullButton(content, box));
    box.appendChild(renderFenced(content.preview));
    return box;
  }
  box.appendChild(renderFenced(String(content)));
  return box;
}

function renderFenced(text) {
  const box = el("div");
  const parts = String(text).split(/```(?:\w+)?\n?/);
  parts.forEach((part, idx) => {
    if (!part) return;
    if (idx % 2 === 1) box.appendChild(el("pre", "code", part));
    else box.appendChild(el("div", "body", part));
  });
  return box;
}

function msgBubble(m) {
  const role = (m && m.role) || "?";
  const box = el("div", "msg " + role);
  box.appendChild(el("div", "role", role));
  const body = el("div", "body");
  body.appendChild(contentBody(m && m.content));
  box.appendChild(body);
  return box;
}

function renderMessages(pane, msgs, fromIdx) {
  (msgs || []).forEach((m, i) => { if (i >= (fromIdx || 0)) pane.appendChild(msgBubble(m)); });
}

const VIEWS = {};  // dialect -> function(pane, record); Task 8 fills this in.

function renderDetail() {
  const pane = $("pane"); pane.textContent = "";
  if (state.sel == null) { pane.textContent = "Select a record."; return; }
  if (state.tab === "json") {
    if (state.rec.parse_error) pane.appendChild(el("pre", "code", state.rec.raw));
    else pane.appendChild(jsonTree(state.rec.record, "record"));
    return;
  }
  if (state.tab === "edit") { renderEdit(pane); return; }
  if (state.rec.parse_error) {
    pane.appendChild(el("span", "badge err", "parse-error"));
    pane.appendChild(el("pre", "code", state.rec.raw));
    return;
  }
  const fn = VIEWS[state.dialect] || VIEWS.generic;
  fn(pane, state.rec.record);
}

function renderEdit(pane) { pane.textContent = "Edit UI arrives in the next task."; }

loadTree();
</script>
</body>
</html>
```

- [ ] **Step 4: Run the test + manual smoke**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_api.py -v`
Expected: all PASS including `test_index_html_served`

Manual: `cd /srv/src/model-lab && .venv/bin/python -m model_lab.studio --port 8799 &` then `curl -s http://127.0.0.1:8799/api/tree | head -c 300` shows real files; `kill %1` after.

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/studio/__main__.py src/model_lab/studio/static/index.html tests/test_trajstudio_api.py
git commit -m "feat(studio): CLI entry and SPA shell"
```

---

### Task 8: SPA dialect views + edit tab (flip label, edit JSON, delete, restore)

**Files:**
- Modify: `src/model_lab/studio/static/index.html` (fill `VIEWS`, replace `renderEdit` stub)

**Interfaces:**
- Consumes: `state`, `api`, `el`, `msgBubble`, `renderMessages`, `jsonTree`, `staleQS`, `fetchPage`, `openFile`, `selectRecord`, `renderList` from Task 7.
- Produces: complete UI. No new backend surface.

- [ ] **Step 1: Fill in VIEWS**

Replace `const VIEWS = {};  // dialect -> function(pane, record); Task 8 fills this in.` with:

```javascript
const VIEWS = {
  raw_trajectory(pane, rec) {
    if (rec.type === "metadata") {
      for (const [k, v] of Object.entries(rec)) {
        const d = el("div", "kv"); d.appendChild(el("b", "", k + ": "));
        d.appendChild(el("span", "", JSON.stringify(v))); pane.appendChild(d);
      }
      return;
    }
    const head = el("div", "meta kv");
    head.textContent = `iteration ${rec.iteration} · ` +
      `${(rec.iteration_time || 0).toFixed(1)}s · prompt ${(rec.prompt || []).length} msgs` +
      (rec.final_answer != null ? " · FINAL" : "");
    pane.appendChild(head);
    pane.appendChild(iterationTimeline());
    const prevLen = promptLenOf(state.sel - 1);
    if (prevLen != null && prevLen < (rec.prompt || []).length) {
      const toggle = el("button", "act", "showing new messages only - show all");
      let newOnly = true;
      const msgBox = el("div");
      const draw = () => {
        msgBox.textContent = "";
        renderMessages(msgBox, rec.prompt, newOnly ? prevLen : 0);
        toggle.textContent = newOnly ? "showing new messages only - show all"
                                     : "showing all - show new only";
      };
      toggle.onclick = () => { newOnly = !newOnly; draw(); };
      pane.appendChild(toggle); pane.appendChild(msgBox); draw();
    } else {
      renderMessages(pane, rec.prompt, 0);
    }
    pane.appendChild(el("div", "role", "response"));
    pane.appendChild(contentBody(rec.response));
    for (const cb of rec.code_blocks || []) pane.appendChild(el("pre", "code",
      typeof cb === "string" ? cb : JSON.stringify(cb)));
    if (rec.final_answer != null) {
      pane.appendChild(el("div", "role", "final_answer"));
      pane.appendChild(contentBody(rec.final_answer));
    }
  },
  kto(pane, rec) {
    const bar = el("div");
    bar.appendChild(el("span", "badge " + rec.label, "label: " + rec.label));
    if (!state.readonly) {
      const flip = el("button", "act", "flip label");
      flip.onclick = async () => {
        try {
          const r = await api(`/api/kto_label?path=${encodeURIComponent(state.file)}` +
            `&i=${state.sel}&label=${!rec.label}${staleQS()}`, { method: "POST" });
          afterMutation(r, state.sel);
        } catch (e) { toast(e.message); }
      };
      bar.appendChild(flip);
    }
    pane.appendChild(bar);
    pane.appendChild(el("div", "role", "prompt"));
    renderMessages(pane, rec.prompt, 0);
    pane.appendChild(el("div", "role", "completion"));
    renderMessages(pane, rec.completion, 0);
  },
  sft_messages(pane, rec) { renderMessages(pane, rec.messages, 0); },
  generic(pane, rec) { pane.appendChild(jsonTree(rec, "record")); },
};

function promptLenOf(i) {
  const s = state.sums.get(i);
  return s && s.prompt_len != null ? s.prompt_len : null;
}

function iterationTimeline() {
  const box = el("div", "timeline");
  const times = [];
  for (let i = 0; i < state.total; i++) {
    const s = state.sums.get(i);
    if (s && s.iteration != null) times.push([i, s.iteration_time || 0]);
  }
  const max = Math.max(1, ...times.map(t => t[1]));
  for (const [i, t] of times) {
    const bar = el("div", "bar" + (i === state.sel ? " sel" : ""));
    bar.style.height = Math.max(3, (t / max) * 36) + "px";
    bar.title = `#${i} · ${t.toFixed(1)}s`;
    bar.onclick = () => selectRecord(i);
    box.appendChild(bar);
  }
  return box;
}

async function afterMutation(r, keepSel) {
  state.total = r.total; state.mtimeNs = r.mtime_ns; state.size = r.size;
  state.sums.clear(); state.pagesLoading.clear();
  $("listInner").style.height = (state.total * ROW_H) + "px";
  $("stats").textContent = `${state.total} records · ${state.dialect} · ${fmtBytes(state.size)}`;
  await fetchPage(Math.floor(Math.max(0, keepSel ?? 0) / PAGE));
  if (keepSel != null && keepSel < state.total) await selectRecord(keepSel);
  else { state.sel = null; state.rec = null; $("pane").textContent = "Select a record."; $("tabs").textContent = ""; }
  renderList();
}
```

- [ ] **Step 2: Replace the renderEdit stub**

Replace `function renderEdit(pane) { pane.textContent = "Edit UI arrives in the next task."; }` with:

```javascript
function renderEdit(pane) {
  if (state.readonly) { pane.textContent = "This file is read-only (gzip)."; return; }
  const bar = el("div");
  const ta = el("textarea");
  const save = el("button", "act", "save");
  const del = el("button", "act danger", "delete record");
  const restore = el("button", "act", "restore .bak");
  const status = el("span", "kv", "");
  save.disabled = true;
  const sizeB = state.rec.bytes || 0;
  const loadFull = async () => {
    const full = await api(`/api/record?path=${encodeURIComponent(state.file)}&i=${state.sel}&full=1`);
    ta.value = full.parse_error ? full.raw : JSON.stringify(full.record, null, 2);
    save.disabled = true;
  };
  ta.oninput = () => {
    try { JSON.parse(ta.value); save.disabled = false; status.textContent = ""; }
    catch (e) { save.disabled = true; status.textContent = "invalid JSON"; }
  };
  save.onclick = async () => {
    try {
      const r = await api(`/api/record?path=${encodeURIComponent(state.file)}&i=${state.sel}${staleQS()}`,
        { method: "PUT", body: JSON.stringify(JSON.parse(ta.value)) });
      toast("saved"); afterMutation(r, state.sel);
    } catch (e) { toast(e.message); }
  };
  del.onclick = async () => {
    if (!confirm(`Delete record #${state.sel}?`)) return;
    try {
      const r = await api(`/api/record?path=${encodeURIComponent(state.file)}&i=${state.sel}${staleQS()}`,
        { method: "DELETE" });
      toast("deleted"); afterMutation(r, null);
    } catch (e) { toast(e.message); }
  };
  restore.onclick = async () => {
    if (!confirm("Swap file with its .bak?")) return;
    try {
      const r = await api(`/api/restore?path=${encodeURIComponent(state.file)}`, { method: "POST" });
      toast("restored"); afterMutation(r, state.sel);
    } catch (e) { toast(e.message); }
  };
  bar.appendChild(save); bar.appendChild(del); bar.appendChild(restore); bar.appendChild(status);
  pane.appendChild(bar); pane.appendChild(ta);
  if (sizeB > 2 * 1048576) {
    const warn = el("div", "trunc", `record is ${fmtBytes(sizeB)}; loading may be slow`);
    const btn = el("button", "act", "load record into editor");
    btn.onclick = () => { btn.remove(); loadFull(); };
    pane.insertBefore(warn, ta); pane.insertBefore(btn, ta);
  } else {
    loadFull();
  }
}
```

- [ ] **Step 3: Backend regression check**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_index.py tests/test_trajstudio_records.py tests/test_trajstudio_editor.py tests/test_trajstudio_api.py -q`
Expected: all PASS (frontend changes must not break anything)

- [ ] **Step 4: Manual smoke against real data**

```bash
cd /srv/src/model-lab && .venv/bin/python -m model_lab.studio --port 8799 &
```

In a browser (or Playwright MCP): open `http://127.0.0.1:8799/`, then verify:
1. Tree shows `raw/`, `sft/`, `leaves/` files with sizes; gz files show a lock.
2. Open `raw/niah_017_2026-06-07_23-31-51_dea8e936.jsonl`: 5 records, iteration rows show timings; record #2 renders with "new messages only" toggle and timeline bars.
3. Open `sft/kto_data_v05.jsonl`: label badges; scroll through 1953 rows smoothly; flipping a label on a COPY only - do NOT mutate real data during smoke; use scratch copy:
   `cp trajectories/sft/kto_data_v05.jsonl trajectories/scratch/kto_smoke.jsonl` and flip there, verify `.bak` appears, restore, then `rm trajectories/scratch/kto_smoke.jsonl*`.
4. `kill %1`.

- [ ] **Step 5: Commit**

```bash
git add src/model_lab/studio/static/index.html
git commit -m "feat(studio): dialect views and edit tab"
```

---

### Task 9: Docs + final verification

**Files:**
- Create: `docs/guides/trajectory-studio.md`
- Modify: `docs/design/specs/2026-07-03-trajectory-studio-design.md` (note query-param API deviation)

**Interfaces:** none (docs).

- [ ] **Step 1: Write usage doc**

```markdown
# Trajectory Studio

Localhost SPA for browsing, visualizing, and editing the JSONL files under
`trajectories/` (raw RLM trajectories, KTO/SFT training data) without loading
whole files into memory.

## Run

    .venv/bin/python -m model_lab.studio            # root=trajectories, port 8765
    .venv/bin/python -m model_lab.studio --root trajectories --port 8765

Open the printed URL. No dependencies beyond the stdlib; safe to run while
training jobs are active (touches only files you edit).

## Capabilities

- Streams records via a byte-offset line index; 17MB single-line records and
  gzipped archives are fine. String fields over 64KB arrive truncated and
  lazy-load in 256KB chunks.
- Dialect-aware views: raw trajectory iterations (timeline, per-iteration
  timing, "new messages only" prompt delta), KTO pairs (label badge + one-click
  server-side flip), SFT messages, generic JSON tree.
- Editing (plain .jsonl only, never .gz): whole-record JSON edit, delete,
  restore. Every write is a chunked splice to a temp file followed by an atomic
  rename; the prior version is kept as `<file>.bak` (restore swaps them). A
  stale check (mtime+size) returns 409 instead of clobbering files modified
  behind the UI.

## Tests

    .venv/bin/python -m pytest tests/test_trajstudio_*.py -q

Read-only tests exercise real files under `trajectories/`; write tests only
touch pytest temp dirs.
```

- [ ] **Step 2: Append deviation note to the spec**

Add at the bottom of `docs/design/specs/2026-07-03-trajectory-studio-design.md`:

```markdown
## Implementation deviations

- API uses query parameters (`/api/record?path=...&i=N`) instead of path
  templates - avoids escaping issues with nested file paths.
- KTO label flip is a dedicated server-side endpoint (`POST /api/kto_label`)
  so clients never round-trip truncated field content.
```

- [ ] **Step 3: Full suite + ruff**

Run: `.venv/bin/python -m pytest tests/test_trajstudio_index.py tests/test_trajstudio_records.py tests/test_trajstudio_editor.py tests/test_trajstudio_api.py -q`
Expected: all PASS

Run: `ruff check tools/ tests/test_trajstudio_*.py && ruff format --check tools/` (if ruff is installed; skip if not present)
Expected: clean (fix any findings)

- [ ] **Step 4: Commit**

```bash
git add docs/guides/trajectory-studio.md docs/design/specs/2026-07-03-trajectory-studio-design.md
git commit -m "docs: trajectory studio usage and deviations"
```
