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


def test_parse_line_bad_json_returns_none() -> None:
    assert parse_line(b"{broken") is None
    assert parse_line(b'"just a string"') is None
    assert parse_line(b'{"ok": 1}') == {"ok": 1}


def test_detect_dialects() -> None:
    assert detect_dialect({"type": "metadata", "root_model": "m"}) == "raw_trajectory"
    assert detect_dialect({"type": "iteration", "iteration": 1}) == "raw_trajectory"
    assert detect_dialect({"prompt": [], "completion": [], "label": True}) == "kto"
    assert detect_dialect({"messages": []}) == "sft_messages"
    assert detect_dialect({"anything": 1}) == "generic"
    assert detect_dialect(None) == "generic"


def test_summarize_iteration() -> None:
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


def test_summarize_kto_and_parse_error() -> None:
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


def test_cap_fields_truncates_and_pointers() -> None:
    obj = {"a": "x" * (FIELD_CAP + 10), "b": [{"c/d": "y" * (FIELD_CAP + 1)}], "n": 5}
    capped = cap_fields(obj)
    assert capped["a"]["__truncated__"] is True
    assert capped["a"]["pointer"] == "/a"
    assert capped["a"]["total"] == FIELD_CAP + 10
    assert len(capped["a"]["preview"]) == FIELD_CAP
    assert capped["b"][0]["c/d"]["pointer"] == "/b/0/c~1d"
    assert capped["n"] == 5


def test_resolve_pointer() -> None:
    obj = {"a": [{"b": "v"}], "c/d": "w"}
    assert resolve_pointer(obj, "") is obj
    assert resolve_pointer(obj, "/a/0/b") == "v"
    assert resolve_pointer(obj, "/c~1d") == "w"
    with pytest.raises((KeyError, IndexError, ValueError, TypeError)):
        resolve_pointer(obj, "/a/9/b")
    assert resolve_pointer({"": "root-empty"}, "/") == "root-empty"
    with pytest.raises((KeyError, IndexError, ValueError, TypeError)):
        resolve_pointer({"a": 1}, "/")


RAW_FILES = (
    sorted((REPO / "trajectories" / "raw").glob("*.jsonl"))
    if (REPO / "trajectories" / "raw").is_dir()
    else []
)
KTO = REPO / "trajectories" / "sft" / "kto_data_v05.jsonl"


@pytest.mark.skipif(not RAW_FILES, reason="no real raw trajectories present")
def test_real_raw_dialect_and_summaries() -> None:
    from model_lab.studio.jsonl_index import LineIndex

    idx = LineIndex(str(RAW_FILES[0]))
    first = parse_line(idx.read_line(0))
    assert detect_dialect(first) == "raw_trajectory"
    s = summarize(1, idx.read_line(1), "raw_trajectory")
    assert s["iteration"] == 1
    assert s["prompt_len"] >= 1


@pytest.mark.skipif(not KTO.is_file(), reason="no real KTO file present")
def test_real_kto_dialect() -> None:
    from model_lab.studio.jsonl_index import LineIndex

    idx = LineIndex(str(KTO))
    first = parse_line(idx.read_line(0))
    assert detect_dialect(first) == "kto"
