import builtins
import errno
import importlib.util
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, TracebackType
from typing import IO, Any

import pytest

from model_lab.data import (
    build_citation_pairs,
    build_confab_negatives,
    build_confab_span_dpo_pairs,
    build_corpus_dpo_pairs,
    build_corrected_dpo,
    build_corrected_kto,
    build_engagement_dpo_pairs,
    build_kto_data,
    build_slicing_pairs,
    build_v05_dataset,
    mine_stutter_pairs,
)
from model_lab.opsd import gen_traj, killtest
from model_lab.tasks import augment_tasks

_real_open = builtins.open


class _CloseFails:
    def __init__(self, f: IO[Any]) -> None:
        self._f = f

    def __getattr__(self, name: str) -> Any:
        return getattr(self._f, name)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._f)

    def __enter__(self) -> "_CloseFails":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._f.close()
        raise OSError(errno.EIO, "injected close error")


def _fail_close_on(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, target: Path, mode: str
) -> None:
    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        f = _real_open(file, *args, **kwargs)
        opened_mode = args[0] if args else kwargs.get("mode", "r")
        if Path(file) == target and opened_mode == mode:
            return _CloseFails(f)
        return f

    monkeypatch.setattr(module, "open", fake_open, raising=False)


class _FakeTensor:
    def numel(self) -> int:
        return 8

    def element_size(self) -> int:
        return 4


class _FakeShard:
    def __init__(self, path: str) -> None:
        self._keys: list[str] = json.loads(Path(path).read_text())

    def keys(self) -> list[str]:
        return self._keys

    def get_tensor(self, key: str) -> _FakeTensor:
        return _FakeTensor()


@contextmanager
def _safe_open(path: str, framework: str) -> Iterator[_FakeShard]:
    yield _FakeShard(path)


def _save_file(
    tensors: dict[str, Any], path: str, metadata: dict[str, str] | None = None
) -> None:
    Path(path).write_text(json.dumps(sorted(tensors)))


@pytest.fixture
def extract_text_tower(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    safetensors = ModuleType("safetensors")
    safetensors_torch = ModuleType("safetensors.torch")
    monkeypatch.setattr(safetensors, "safe_open", _safe_open, raising=False)
    monkeypatch.setattr(safetensors_torch, "save_file", _save_file, raising=False)
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)
    monkeypatch.setitem(sys.modules, "safetensors.torch", safetensors_torch)
    spec = importlib.util.find_spec("model_lab.merge.extract_text_tower")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def gemma_src(tmp_path: Path) -> Path:
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.json").write_text(
        json.dumps({"text_config": {"hidden_size": 4}, "dtype": "float32"})
    )
    shard = "model-00001-of-00001.safetensors"
    keys = ["model.language_model.embed_tokens.weight", "model.vision_tower.proj"]
    (src / shard).write_text(json.dumps(keys))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(keys, shard)})
    )
    return src


def test_extract_text_tower_writes_text_checkpoint(
    extract_text_tower: ModuleType, gemma_src: Path, tmp_path: Path
) -> None:
    dst = tmp_path / "dst"
    extract_text_tower.extract(gemma_src, dst)
    cfg = json.loads((dst / "config.json").read_text())
    assert cfg["architectures"] == ["Gemma4ForCausalLM"]
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert index["weight_map"] == {
        "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
    }


@pytest.mark.parametrize(
    ("side", "name", "mode"),
    [
        ("dst", "config.json", "w"),
        ("dst", "model.safetensors.index.json", "w"),
        ("src", "config.json", "r"),
        ("src", "model.safetensors.index.json", "r"),
    ],
)
def test_extract_text_tower_raises_close_error(
    monkeypatch: pytest.MonkeyPatch,
    extract_text_tower: ModuleType,
    gemma_src: Path,
    tmp_path: Path,
    side: str,
    name: str,
    mode: str,
) -> None:
    dst = tmp_path / "dst"
    target = (dst if side == "dst" else gemma_src) / name
    _fail_close_on(monkeypatch, extract_text_tower, target, mode)
    with pytest.raises(OSError, match="injected close error"):
        extract_text_tower.extract(gemma_src, dst)


def test_extract_text_tower_stops_after_config_write_fails(
    monkeypatch: pytest.MonkeyPatch,
    extract_text_tower: ModuleType,
    gemma_src: Path,
    tmp_path: Path,
) -> None:
    dst = tmp_path / "dst"
    _fail_close_on(monkeypatch, extract_text_tower, dst / "config.json", "w")
    with pytest.raises(OSError):
        extract_text_tower.extract(gemma_src, dst)
    assert not (dst / "model.safetensors.index.json").exists()


def _run_augment(
    monkeypatch: pytest.MonkeyPatch, tasks_dir: Path, existing: list[Any] | None
) -> Path:
    path = tasks_dir / "policy.json"
    if existing is not None:
        path.write_text(json.dumps(existing))

    def gen(count: int) -> list[dict[str, Any]]:
        return [{"q": i} for i in range(count)]

    monkeypatch.setattr(augment_tasks, "TASKS_DIR", tasks_dir)
    monkeypatch.setattr(augment_tasks, "TYPES", {"policy": (gen, "policy")})
    monkeypatch.setattr(sys, "argv", ["augment_tasks", "--goal", "2"])
    return path


def test_augment_tasks_raises_close_error_on_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _run_augment(monkeypatch, tmp_path, None)
    _fail_close_on(monkeypatch, augment_tasks, path, "w")
    with pytest.raises(OSError, match="injected close error"):
        augment_tasks.main()


def test_augment_tasks_raises_close_error_on_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _run_augment(monkeypatch, tmp_path, [{"id": "policy_000"}])
    _fail_close_on(monkeypatch, augment_tasks, path, "r")
    with pytest.raises(OSError, match="injected close error"):
        augment_tasks.main()


def test_augment_tasks_appends_after_existing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = _run_augment(monkeypatch, tmp_path, [{"id": "policy_000"}])
    augment_tasks.main()
    assert [t["id"] for t in json.loads(path.read_text())] == [
        "policy_000",
        "policy_001",
    ]


def test_killtest_final_iteration_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({"type": "iteration", "n": 1}) + "\n")
    _fail_close_on(monkeypatch, killtest, trace, "r")
    with pytest.raises(OSError, match="injected close error"):
        killtest.final_iteration(str(trace))


def test_gen_traj_raises_close_error_on_index_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "traj"
    out.mkdir()
    index = out / "index.jsonl"
    index.write_text(json.dumps({"ask_idx": 0}) + "\n")
    asks = tmp_path / "asks.json"
    asks.write_text("[]")
    monkeypatch.setattr(
        sys, "argv", ["gen_traj", "--asks", str(asks), "--out", str(out)]
    )
    _fail_close_on(monkeypatch, gen_traj, index, "r")
    with pytest.raises(OSError, match="injected close error"):
        gen_traj.main()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


_CITED = {"prompt": "p", "completion": 'answer["ready"] = True [123]'}
_SLICED = {"prompt": "p", "completion": "llm_query_batched(docs[i][:20000])"}


@pytest.mark.parametrize(
    ("module", "row", "name", "mode"),
    [
        (build_citation_pairs, _CITED, "pairs.json", "w"),
        (build_citation_pairs, _CITED, "src.jsonl", "r"),
        (build_slicing_pairs, _SLICED, "pairs.json", "w"),
        (build_slicing_pairs, _SLICED, "src.jsonl", "r"),
    ],
)
def test_pair_builders_raise_close_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    module: ModuleType,
    row: dict[str, str],
    name: str,
    mode: str,
) -> None:
    src = _write_jsonl(tmp_path / "src.jsonl", [row])
    out = tmp_path / "pairs.json"
    monkeypatch.setattr(sys, "argv", ["x", "--src", str(src), "--out", str(out)])
    _fail_close_on(monkeypatch, module, tmp_path / name, mode)
    with pytest.raises(OSError, match="injected close error"):
        module.main()


def test_mine_stutter_pairs_raises_close_error_on_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    traj = _write_jsonl(
        tmp_path / "traj.jsonl",
        [
            {
                "type": "iteration",
                "response": "s.lower()()",
                "prompt": [{"role": "user", "content": "q"}],
            }
        ],
    )
    out = tmp_path / "orpo" / "pairs.json"
    monkeypatch.setattr(sys, "argv", ["x", "--globs", str(traj), "--out", str(out)])
    _fail_close_on(monkeypatch, mine_stutter_pairs, out, "w")
    with pytest.raises(OSError, match="injected close error"):
        mine_stutter_pairs.main()


_KTO_ROW = {
    "prompt": [
        {"role": "system", "content": "old"},
        {"role": "user", "content": "u"},
    ],
    "completion": [{"role": "assistant", "content": "a"}],
    "label": True,
}


@pytest.fixture
def confab_negatives(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    sft = tmp_path / "trajectories" / "sft"
    _write_jsonl(sft / "kto_data_corpus.jsonl", [_KTO_ROW])
    _write_jsonl(tmp_path / "eval" / "t.jsonl", [{"type": "summary"}])
    m = build_confab_negatives
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "ORIG", sft / "kto_data_corpus.jsonl")
    monkeypatch.setattr(m, "BURNED", sft / "burned.json")
    monkeypatch.setattr(m, "SAMPLE", sft / "sample.jsonl")
    monkeypatch.setattr(m, "EVAL_GLOBS", ["eval/*.jsonl"])
    monkeypatch.setattr(m, "assert_heldout", dict)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--out",
            str(sft / "b2.jsonl"),
            "--log",
            str(tmp_path / "run.log"),
        ],
    )
    return tmp_path


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("trajectories/sft/burned.json", "w"),
        ("run.log", "a"),
        ("trajectories/sft/kto_data_corpus.jsonl", "r"),
        ("eval/t.jsonl", "r"),
    ],
)
def test_build_confab_negatives_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, confab_negatives: Path, name: str, mode: str
) -> None:
    _fail_close_on(monkeypatch, build_confab_negatives, confab_negatives / name, mode)
    with pytest.raises(OSError, match="injected close error"):
        build_confab_negatives.main()


def test_build_confab_negatives_logs_the_run(confab_negatives: Path) -> None:
    build_confab_negatives.main()
    log = (confab_negatives / "run.log").read_text()
    assert log.startswith("================ B2 MINING ================\n")
    assert "wrote " in log.splitlines()[-1]


@pytest.fixture
def corrected_kto(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    sft = tmp_path / "trajectories" / "sft"
    _write_jsonl(sft / "orig.jsonl", [_KTO_ROW])
    _write_jsonl(sft / "b2.jsonl", [_KTO_ROW, _KTO_ROW])
    _write_jsonl(
        tmp_path / "eval" / "t.jsonl",
        [
            {
                "type": "iteration",
                "prompt": [{"role": "system", "content": "find( docs"}],
            }
        ],
    )
    m = build_corrected_kto
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "ORIG", sft / "orig.jsonl")
    monkeypatch.setattr(m, "B2", sft / "b2.jsonl")
    monkeypatch.setattr(m, "OUT_218", sft / "fixed.jsonl")
    monkeypatch.setattr(m, "OUT_293", sft / "b2_fixed.jsonl")
    monkeypatch.setattr(m, "EVAL_GLOB", "eval/*.jsonl")
    monkeypatch.setattr(m, "assert_heldout", dict)
    monkeypatch.setattr(sys, "argv", ["x", "--log", str(tmp_path / "run.log")])
    return tmp_path


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("run.log", "a"),
        ("trajectories/sft/orig.jsonl", "r"),
        ("trajectories/sft/b2.jsonl", "r"),
        ("trajectories/sft/fixed.jsonl", "r"),
        ("eval/t.jsonl", "r"),
    ],
)
def test_build_corrected_kto_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, corrected_kto: Path, name: str, mode: str
) -> None:
    _fail_close_on(monkeypatch, build_corrected_kto, corrected_kto / name, mode)
    with pytest.raises(OSError, match="injected close error"):
        build_corrected_kto.main()


def test_build_corrected_kto_logs_the_run(corrected_kto: Path) -> None:
    build_corrected_kto.main()
    log = (corrected_kto / "run.log").read_text()
    assert log.startswith("================ CORRECTED KTO ================\n")
    assert "sample corrected system prompt" in log


def _results(tmp_path: Path) -> Path:
    path = tmp_path / "results.json"
    path.write_text("[]")
    (tmp_path / "raw").mkdir()
    return path


@pytest.mark.parametrize(
    "build",
    [
        lambda r, raw: build_corpus_dpo_pairs.build(r, raw),
        lambda r, raw: build_kto_data.build(r, raw, 1000, None, 0),
        lambda r, raw: build_engagement_dpo_pairs.build(r, raw, (), canon="c"),
        lambda r, raw: build_confab_span_dpo_pairs.build(r, raw, ()),
    ],
    ids=["corpus_dpo", "kto_data", "engagement", "confab_span"],
)
def test_results_readers_raise_close_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, build: Any
) -> None:
    results = _results(tmp_path)
    monkeypatch.setattr(build_confab_span_dpo_pairs, "canonical_system", str)
    for module in (
        build_corpus_dpo_pairs,
        build_kto_data,
        build_engagement_dpo_pairs,
        build_confab_span_dpo_pairs,
    ):
        _fail_close_on(monkeypatch, module, results, "r")
    with pytest.raises(OSError, match="injected close error"):
        build(results, tmp_path / "raw")


def test_build_corrected_dpo_raises_close_error_on_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    orig = tmp_path / "orig.json"
    orig.write_text("[]")
    monkeypatch.setattr(build_corrected_dpo, "canonical_system", str)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--orig", str(orig), "--out", str(tmp_path / "out.json")],
    )
    _fail_close_on(monkeypatch, build_corrected_dpo, orig, "r")
    with pytest.raises(OSError, match="injected close error"):
        build_corrected_dpo.main()


@pytest.mark.parametrize("name", ["swap.json", "eng.json"])
def test_build_v05_dataset_raises_close_error_on_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    for f in ("swap.json", "eng.json"):
        (tmp_path / f).write_text("[]")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--swap",
            str(tmp_path / "swap.json"),
            "--engagement",
            str(tmp_path / "eng.json"),
            "--out",
            str(tmp_path / "out.json"),
        ],
    )
    _fail_close_on(monkeypatch, build_v05_dataset, tmp_path / name, "r")
    with pytest.raises(OSError, match="injected close error"):
        build_v05_dataset.main()
