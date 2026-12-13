import gzip
import json
import threading
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

import pytest

from model_lab.studio.server import make_server

BIG = "z" * 200_000


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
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
def base(tree: Path) -> Iterator[str]:
    server = make_server(tree, 0)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _get(url: str) -> Any:
    with urllib.request.urlopen(url) as r:
        return json.loads(r.read())


def test_stale_tmp_cleaned(base: str, tree: Path) -> None:
    assert not list(tree.glob("*.tmp.*"))


def test_tree(base: str) -> None:
    t = _get(f"{base}/api/tree")
    paths = {f["path"]: f for f in t["files"]}
    assert set(paths) == {"raw/run.jsonl", "kto.jsonl", "old.jsonl.gz"}
    assert paths["old.jsonl.gz"]["readonly"] is True
    assert paths["kto.jsonl"]["readonly"] is False


def test_file_summaries(base: str) -> None:
    r = _get(f"{base}/api/file?path=raw/run.jsonl&start=0&count=10")
    assert r["dialect"] == "raw_trajectory"
    assert r["total"] == 2
    assert r["records"][1]["iteration"] == 1
    assert r["records"][1]["prompt_len"] == 2
    k = _get(f"{base}/api/file?path=kto.jsonl")
    assert k["dialect"] == "kto"
    assert [x["label"] for x in k["records"]] == [True, False]


def test_record_capped_and_full(base: str) -> None:
    r = _get(f"{base}/api/record?path=raw/run.jsonl&i=1")
    cap = r["record"]["prompt"][1]["content"]
    assert cap["__truncated__"] is True
    assert cap["total"] == len(BIG)
    assert cap["pointer"] == "/prompt/1/content"
    full = _get(f"{base}/api/record?path=raw/run.jsonl&i=1&full=1")
    assert full["record"]["prompt"][1]["content"] == BIG


def test_field_chunks(base: str) -> None:
    r = _get(
        f"{base}/api/field?path=raw/run.jsonl&i=1"
        "&pointer=/prompt/1/content&offset=100000&length=1000"
    )
    assert r["total"] == len(BIG)
    assert r["chunk"] == BIG[100000:101000]


def test_traversal_rejected(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/file?path=../../etc/passwd")
    assert e.value.code == 400


def test_missing_file_404(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/file?path=nope.jsonl")
    assert e.value.code == 404


def test_bad_index_404(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/record?path=kto.jsonl&i=99")
    assert e.value.code == 404


def test_bad_numeric_param_400(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/file?path=kto.jsonl&start=abc")
    assert e.value.code == 400
    with pytest.raises(HTTPError) as e:
        _get(f"{base}/api/field?path=kto.jsonl&i=0&pointer=/label&offset=x")
    assert e.value.code == 400


def test_tree_sorted_globally(base: str, tree: Path) -> None:
    (tree / "zz.jsonl").write_text('{"messages": []}\n')
    t = _get(f"{base}/api/tree")
    paths = [f["path"] for f in t["files"]]
    assert paths == sorted(paths)


def _stats(base: str, path: str) -> tuple[Any, Any]:
    r = _get(f"{base}/api/file?path={path}&count=1")
    return r["mtime_ns"], r["size"]


def _mutate(base: str, method: str, url: str, body: Any = None) -> Any:
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(f"{base}{url}", data=data, method=method)
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def test_put_replaces_record(base: str) -> None:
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


def test_stale_write_409(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _mutate(
            base,
            "PUT",
            "/api/record?path=kto.jsonl&i=0&mtime_ns=1&size=1",
            {"prompt": [], "completion": [], "label": False},
        )
    assert e.value.code == 409


def test_put_invalid_json_400(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    req = urllib.request.Request(
        f"{base}/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}",
        data=b"{broken",
        method="PUT",
    )
    with pytest.raises(HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_delete_record(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    r = _mutate(base, "DELETE", f"/api/record?path=kto.jsonl&i=1&mtime_ns={m}&size={s}")
    assert r["total"] == 1


def test_kto_label_flip(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    _mutate(
        base,
        "POST",
        f"/api/kto_label?path=kto.jsonl&i=0&label=false&mtime_ns={m}&size={s}",
    )
    got = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")
    assert got["record"]["label"] is False


def test_restore(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    orig = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")["record"]
    flipped = dict(orig, label=not orig["label"])
    _mutate(
        base, "PUT", f"/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}", flipped
    )
    _mutate(base, "POST", "/api/restore?path=kto.jsonl")
    got = _get(f"{base}/api/record?path=kto.jsonl&i=0&full=1")
    assert got["record"]["label"] == orig["label"]


def test_gz_write_rejected(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _mutate(base, "DELETE", "/api/record?path=old.jsonl.gz&i=0&mtime_ns=1&size=1")
    assert e.value.code == 400


def test_concurrent_puts_single_winner(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    results = []

    def put(i: int) -> None:
        new = {
            "prompt": [{"role": "user", "content": f"c{i}"}],
            "completion": [{"role": "assistant", "content": "a"}],
            "label": True,
        }
        try:
            _mutate(
                base,
                "PUT",
                f"/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}",
                new,
            )
            results.append(200)
        except HTTPError as e:
            results.append(e.code)

    threads = [threading.Thread(target=put, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(200) == 1
    assert results.count(409) == 7
    r = _get(f"{base}/api/file?path=kto.jsonl")
    assert not any(rec.get("parse_error") for rec in r["records"])


def test_put_non_object_400(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    req = urllib.request.Request(
        f"{base}/api/record?path=kto.jsonl&i=0&mtime_ns={m}&size={s}",
        data=b"[1, 2]",
        method="PUT",
    )
    with pytest.raises(HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 400


def test_malformed_stale_params_400(base: str) -> None:
    with pytest.raises(HTTPError) as e:
        _mutate(base, "DELETE", "/api/record?path=kto.jsonl&i=0&mtime_ns=abc&size=xyz")
    assert e.value.code == 400


def test_kto_label_param_validation(base: str) -> None:
    m, s = _stats(base, "kto.jsonl")
    for bad in ("TRUE", "1", ""):
        with pytest.raises(HTTPError) as e:
            _mutate(
                base,
                "POST",
                f"/api/kto_label?path=kto.jsonl&i=0&label={bad}&mtime_ns={m}&size={s}",
            )
        assert e.value.code == 400
    with pytest.raises(HTTPError) as e:
        _mutate(
            base, "POST", f"/api/kto_label?path=kto.jsonl&i=0&mtime_ns={m}&size={s}"
        )
    assert e.value.code == 400


def test_index_html_served(base: str) -> None:
    with urllib.request.urlopen(f"{base}/") as r:
        html = r.read().decode()
    assert "<title>Trajectory Studio</title>" in html


def test_mtime_ns_serialized_as_string(base: str) -> None:
    r = _get(f"{base}/api/file?path=kto.jsonl&count=1")
    assert isinstance(r["mtime_ns"], str)
    t = _get(f"{base}/api/tree")
    assert all(isinstance(f["mtime_ns"], str) for f in t["files"])
    m, s = _stats(base, "kto.jsonl")
    out = _mutate(
        base, "DELETE", f"/api/record?path=kto.jsonl&i=1&mtime_ns={m}&size={s}"
    )
    assert isinstance(out["mtime_ns"], str)
