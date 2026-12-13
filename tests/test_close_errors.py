import builtins
import errno
import importlib.util
import json
import runpy
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace, TracebackType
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
from model_lab.eval import (
    detect_drift,
    eval_degradation,
    eval_full_logit_bias,
    eval_logit_bias_smoke,
    mcnemar_models,
    paired_bootstrap,
    score_gold_accuracy,
    score_results,
    v05_gate_verdict,
)
from model_lab.experiments import probe_output_conditioning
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


def _close_failing_open(target: Path, mode: str) -> Callable[..., Any]:
    def fake_open(file: Any, *args: Any, **kwargs: Any) -> Any:
        f = _real_open(file, *args, **kwargs)
        opened_mode = args[0] if args else kwargs.get("mode", "r")
        if Path(file) == target and opened_mode == mode:
            return _CloseFails(f)
        return f

    return fake_open


def _fail_close_on(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, target: Path, mode: str
) -> None:
    fake_open = _close_failing_open(target, mode)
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


_RESULT_ROWS = [
    {"task_id": "policy_002", "expected_answer": "no", "rlm_response": "yes"},
    {"task_id": "policy_001", "expected_answer": "yes", "rlm_response": "stale"},
    {"task_id": "policy_001", "expected_answer": "yes", "rlm_response": "yes"},
]


@pytest.fixture
def run_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "run_results.json"
    path.write_text(json.dumps(_RESULT_ROWS))
    monkeypatch.setattr(score_results, "RESULTS_PATH", path)
    monkeypatch.setattr(sys, "argv", ["score_results", "--no-judge"])
    return path


@pytest.mark.parametrize("mode", ["r", "w"])
def test_score_results_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, run_results: Path, mode: str
) -> None:
    _fail_close_on(monkeypatch, score_results, run_results, mode)
    with pytest.raises(OSError, match="injected close error"):
        score_results.main()


def test_score_results_rewrites_results_in_place(run_results: Path) -> None:
    score_results.main()
    graded = [
        {**_RESULT_ROWS[2], "correct": True},
        {**_RESULT_ROWS[0], "correct": False},
    ]
    assert run_results.read_bytes() == json.dumps(graded, indent=2).encode()


@pytest.fixture
def drift_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    _write_jsonl(raw / "policy_001.jsonl", [{"type": "iteration"}])
    results = tmp_path / "run_results.json"
    results.write_text(json.dumps(_RESULT_ROWS))
    monkeypatch.setattr(detect_drift, "RAW_DIR", raw)
    monkeypatch.setattr(detect_drift, "RESULTS_PATH", results)
    monkeypatch.setattr(
        sys, "argv", ["detect_drift", "--json", str(tmp_path / "drift.json")]
    )
    return tmp_path


@pytest.mark.parametrize(
    ("name", "mode"), [("drift.json", "w"), ("run_results.json", "r")]
)
def test_detect_drift_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, drift_inputs: Path, name: str, mode: str
) -> None:
    _fail_close_on(monkeypatch, detect_drift, drift_inputs / name, mode)
    with pytest.raises(OSError, match="injected close error"):
        detect_drift.main()


def test_eval_degradation_raises_close_error_on_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    out = tmp_path / "card.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--raw", str(tmp_path), "--json", str(out), "--quiet"],
    )
    _fail_close_on(monkeypatch, eval_degradation, out, "w")
    with pytest.raises(OSError, match="injected close error"):
        eval_degradation.main()


@pytest.fixture
def gate_inputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    pct = {
        "ground_cite_pct": 70.0,
        "refusal_correct_pct": 80.0,
        "fabrication_pct": 0.0,
        "degenerate_pct": 0.0,
    }
    (tmp_path / "eval.json").write_text(json.dumps({**pct, "rows": []}))
    (tmp_path / "base.json").write_text(json.dumps(pct))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--eval",
            str(tmp_path / "eval.json"),
            "--baseline",
            str(tmp_path / "base.json"),
        ],
    )
    return tmp_path


@pytest.mark.parametrize("name", ["eval.json", "base.json"])
def test_v05_gate_verdict_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, gate_inputs: Path, name: str
) -> None:
    _fail_close_on(monkeypatch, v05_gate_verdict, gate_inputs / name, "r")
    with pytest.raises(OSError, match="injected close error"):
        v05_gate_verdict.main()


def test_v05_strategy_mix_skips_trace_whose_close_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.txt"
    good.write_text("llm_query(x) context[0]")
    bad.write_text("llm_query(y) llm_query(z)")
    rows = [{"raw": {"trace_file": str(p)}} for p in (good, bad)]
    _fail_close_on(monkeypatch, v05_gate_verdict, bad, "r")
    assert v05_gate_verdict.strategy_mix(rows) == {
        "direct_ops": 1,
        "llm_query_calls": 1,
    }


@pytest.mark.parametrize("name", ["asks.json", "artifact.json"])
def test_score_gold_accuracy_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    for f in ("asks.json", "artifact.json"):
        (tmp_path / f).write_text("[]")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--asks",
            str(tmp_path / "asks.json"),
            "--artifact",
            str(tmp_path / "artifact.json"),
        ],
    )
    _fail_close_on(monkeypatch, score_gold_accuracy, tmp_path / name, "r")
    with pytest.raises(OSError, match="injected close error"):
        score_gold_accuracy.main()


@pytest.mark.parametrize("name", ["asks.json", "a.json", "b.json"])
def test_paired_bootstrap_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    for f in ("asks.json", "a.json", "b.json"):
        (tmp_path / f).write_text("[]")
    monkeypatch.setattr(paired_bootstrap, "per_ask_rates", lambda a, asks: {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--asks",
            str(tmp_path / "asks.json"),
            "--a",
            str(tmp_path / "a.json"),
            "--b",
            str(tmp_path / "b.json"),
        ],
    )
    _fail_close_on(monkeypatch, paired_bootstrap, tmp_path / name, "r")
    with pytest.raises(OSError, match="injected close error"):
        paired_bootstrap.main()


def test_mcnemar_gc_map_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps([{"task_id": "t", "outcome": "grounded_correct"}]))
    _fail_close_on(monkeypatch, mcnemar_models, path, "r")
    with pytest.raises(OSError, match="injected close error"):
        mcnemar_models.gc_map(path)


@pytest.fixture
def logit_bias_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    slug = f"{eval_full_logit_bias.MODEL}-logit-bias-full"
    (tmp_path / f"{slug}.json").write_text("[]")
    _write_jsonl(tmp_path / slug / "raw" / "t.jsonl", [{"type": "iteration"}])
    monkeypatch.setattr(eval_full_logit_bias, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(eval_full_logit_bias, "run_benchmark", lambda **kw: None)
    monkeypatch.setattr(sys, "argv", ["x"])
    return tmp_path / slug


@pytest.mark.parametrize("name", ["results", "raw"])
def test_eval_full_logit_bias_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, logit_bias_results: Path, name: str
) -> None:
    target = (
        logit_bias_results.with_suffix(".json")
        if name == "results"
        else logit_bias_results / "raw" / "t.jsonl"
    )
    _fail_close_on(monkeypatch, eval_full_logit_bias, target, "r")
    with pytest.raises(OSError, match="injected close error"):
        eval_full_logit_bias.main()


def test_eval_full_logit_bias_leaves_no_resume_copy_after_close_error(
    monkeypatch: pytest.MonkeyPatch, logit_bias_results: Path
) -> None:
    results = logit_bias_results.with_suffix(".json")
    _fail_close_on(monkeypatch, eval_full_logit_bias, results, "r")
    with pytest.raises(OSError):
        eval_full_logit_bias.main()
    model = eval_full_logit_bias.MODEL
    assert not (results.parent / f"{model}.json").exists()


def test_eval_logit_bias_smoke_raises_close_error_on_raw_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    m = eval_logit_bias_smoke
    raw = tmp_path / f"{m.MODEL}-logit-bias-smoke" / "raw" / "t.jsonl"
    _write_jsonl(raw, [{"type": "iteration"}])
    smoke_dir = tmp_path / "smoke"

    def redirect(p: str) -> Path:
        return smoke_dir if p == "/tmp/eval_smoke_tasks" else Path(p)

    monkeypatch.setattr(m, "Path", redirect)
    monkeypatch.setattr(m, "EVAL_DIR", tmp_path / "tasks")
    monkeypatch.setattr(m, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(m, "run_benchmark", lambda **kw: None)
    monkeypatch.setattr(sys, "argv", ["x"])
    _fail_close_on(monkeypatch, m, raw, "r")
    with pytest.raises(OSError, match="injected close error"):
        m.main()
    assert (smoke_dir / "smoke.json").read_text() == "[]"


_TRANSCRIPT = "corpus_niah_eval_001"


@pytest.fixture
def output_conditioning(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    m = probe_output_conditioning
    _write_jsonl(
        tmp_path / "kto.jsonl",
        [{"prompt": [{"role": "user", "content": "code 111111111"}]}],
    )
    (tmp_path / "eval.json").write_text(
        json.dumps(
            [
                {
                    "needle": {"code": "222222222", "part_id": "1.1"},
                    "expected_answer": "a",
                }
            ]
        )
    )
    (tmp_path / "summary.json").write_text(
        json.dumps([{"task_id": _TRANSCRIPT, "outcome": "grounded_correct"}])
    )
    _write_jsonl(tmp_path / "raw" / f"{_TRANSCRIPT}.jsonl", [{"type": "summary"}])
    torch = ModuleType("torch")
    monkeypatch.setattr(torch, "device", str, raising=False)
    train_dpo = ModuleType("model_lab.gemma4_unified.train_dpo")
    model = SimpleNamespace(
        eval=lambda: None,
        get_output_embeddings=lambda: SimpleNamespace(weight=None),
    )

    def build_model(args: Any) -> tuple[SimpleNamespace, None]:
        log = (tmp_path / "run.log").read_text()
        (tmp_path / "log_at_model_load").write_text(log)
        return model, None

    for name, value in (
        ("SOFTCAP", 30.0),
        ("build_model", build_model),
        ("_load_adapter_into", lambda model, adapter: None),
    ):
        monkeypatch.setattr(train_dpo, name, value, raising=False)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules, "model_lab.gemma4_unified", ModuleType("model_lab.gemma4_unified")
    )
    monkeypatch.setitem(sys.modules, "model_lab.gemma4_unified.train_dpo", train_dpo)
    monkeypatch.setattr(m, "KTO_DATA", tmp_path / "kto.jsonl")
    monkeypatch.setattr(m, "EVAL_TASKS", tmp_path / "eval.json")
    monkeypatch.setattr(m, "build_scorer", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "x",
            "--adapter",
            "none",
            "--transcripts",
            str(tmp_path / "raw" / "*.jsonl"),
            "--summary",
            str(tmp_path / "summary.json"),
            "--out",
            str(tmp_path / "out.json"),
            "--log",
            str(tmp_path / "run.log"),
        ],
    )
    return tmp_path


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("out.json", "w"),
        ("run.log", "a"),
        ("kto.jsonl", "r"),
        ("eval.json", "r"),
        ("summary.json", "r"),
        (f"raw/{_TRANSCRIPT}.jsonl", "r"),
    ],
)
def test_probe_output_conditioning_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, output_conditioning: Path, name: str, mode: str
) -> None:
    m = probe_output_conditioning
    _fail_close_on(monkeypatch, m, output_conditioning / name, mode)
    with pytest.raises(OSError, match="injected close error"):
        m.main()


def test_probe_output_conditioning_logs_the_run(output_conditioning: Path) -> None:
    probe_output_conditioning.main()
    log_at_model_load = (output_conditioning / "log_at_model_load").read_text()
    assert log_at_model_load == "[probe] adapter=none GC tasks=1\n"
    log = (output_conditioning / "run.log").read_text().splitlines()
    assert log[0] == "[probe] adapter=none GC tasks=1"
    assert log[-1] == f"[probe] wrote {output_conditioning / 'out.json'}"
    out = json.loads((output_conditioning / "out.json").read_text())
    assert out["verdict"].startswith("NO_DATA")


def test_probe_output_conditioning_keeps_log_when_out_close_fails(
    monkeypatch: pytest.MonkeyPatch, output_conditioning: Path
) -> None:
    m = probe_output_conditioning
    _fail_close_on(monkeypatch, m, output_conditioning / "out.json", "w")
    with pytest.raises(OSError):
        m.main()
    log = (output_conditioning / "run.log").read_text().splitlines()
    assert log[0] == "[probe] adapter=none GC tasks=1"
    assert not any(line.startswith("[probe] wrote") for line in log)


def _load_isolated(name: str) -> ModuleType:
    spec = importlib.util.find_spec(name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _stub_module(
    monkeypatch: pytest.MonkeyPatch, name: str, **attrs: Any
) -> ModuleType:
    module = ModuleType(name)
    for attr, value in attrs.items():
        monkeypatch.setattr(module, attr, value, raising=False)
    monkeypatch.setitem(sys.modules, name, module)
    return module


class _FakePeft:
    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> "_FakePeft":
        return cls()

    def load_adapter(self, *args: Any, **kwargs: Any) -> None:
        pass

    def set_adapter(self, name: str) -> None:
        pass

    def eval(self) -> None:
        pass

    def delete_adapter(self, name: str) -> None:
        pass


_DEGRADATION = {
    "syntax_valid_pct": 100.0,
    "stutter_pct": 0.0,
    "repetition_pct": 0.0,
    "no_code_pct": 0.0,
}


@pytest.fixture
def snapshot_degradation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[ModuleType, Path]:
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")

    def from_pretrained(*args: Any, **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(config=SimpleNamespace(), eval=lambda: None)

    loader = SimpleNamespace(from_pretrained=from_pretrained)
    _stub_module(
        monkeypatch,
        "torch",
        device=str,
        bfloat16="bfloat16",
        no_grad=lambda: lambda fn: fn,
    )
    _stub_module(
        monkeypatch,
        "transformers",
        AutoModelForCausalLM=loader,
        AutoTokenizer=loader,
        BitsAndBytesConfig=dict,
    )
    _stub_module(monkeypatch, "peft", PeftModel=_FakePeft)
    m = _load_isolated("model_lab.experiments.probe_snapshot_degradation")
    monkeypatch.setattr(m, "load_prompts", lambda d, n: [{"file": "p", "messages": []}])
    monkeypatch.setattr(m, "generate", lambda *args: "x")
    monkeypatch.setattr(m, "score_generations", lambda resps: _DEGRADATION)
    monkeypatch.setattr(m, "snapshot_dirs", lambda d: [(10, "s10"), (10**9, "final")])
    out = tmp_path / "curve.json"
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(out)])
    return m, out


def test_probe_snapshot_degradation_raises_close_error(
    monkeypatch: pytest.MonkeyPatch, snapshot_degradation: tuple[ModuleType, Path]
) -> None:
    m, out = snapshot_degradation
    _fail_close_on(monkeypatch, m, out, "w")
    with pytest.raises(OSError, match="injected close error"):
        m.main()
    assert [r["step"] for r in json.loads(out.read_text())["curve"]] == [0, 10]


def test_probe_snapshot_degradation_writes_the_curve(
    snapshot_degradation: tuple[ModuleType, Path],
) -> None:
    m, out = snapshot_degradation
    m.main()
    curve = json.loads(out.read_text())["curve"]
    assert curve == [
        {"step": 0, **_DEGRADATION},
        {"step": 10, "label": "10", **_DEGRADATION},
        {"step": 41, "label": "final", **_DEGRADATION},
    ]


class _FakeSampler:
    started: list["_FakeSampler"] = []

    def __init__(self, hz: float) -> None:
        self.stop = threading.Event()
        self.rows: list[tuple[float, float, float]] = []

    def start(self) -> None:
        _FakeSampler.started.append(self)


class _FakePopen:
    spawned: list["_FakePopen"] = []

    def __init__(self, cmd: list[str], stdout: IO[str], stderr: int) -> None:
        self.stdout = stdout
        self.open_at_spawn = not stdout.closed
        self.terminated = False
        _FakePopen.spawned.append(self)

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float) -> int:
        return 0


class _FakeTrainer:
    rows_during_run: list[str] = []

    def __init__(self, **kwargs: Any) -> None:
        self.callbacks = kwargs["callbacks"]

    def train(self) -> None:
        state = SimpleNamespace(global_step=1)
        for cb in self.callbacks:
            cb.on_step_begin(None, state, None)
            cb.on_step_end(None, state, None)
            rows = Path(cb._fh.name).read_text().splitlines()
            _FakeTrainer.rows_during_run.extend(rows)
        raise RuntimeError("CUDA out of memory")


class _FakeDataset(list[dict[str, str]]):
    column_names = ["conversations"]

    def map(self, fn: Any, remove_columns: list[str]) -> "_FakeDataset":
        return self


@pytest.fixture
def spill_experiment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[ModuleType, Path]:
    cuda = SimpleNamespace(
        reset_peak_memory_stats=lambda: None,
        memory_stats=dict,
        synchronize=lambda: None,
        max_memory_allocated=lambda: 0,
        memory_reserved=lambda: 0,
        empty_cache=lambda: None,
        get_device_properties=lambda i: SimpleNamespace(total_memory=32 * 1024**3),
    )
    _stub_module(monkeypatch, "torch", cuda=cuda)
    example = {"prompt": "p", "completion": "c"}
    _stub_module(
        monkeypatch,
        "datasets",
        Dataset=SimpleNamespace(from_list=list),
        load_dataset=lambda *a, **k: _FakeDataset([example]),
    )
    _stub_module(
        monkeypatch,
        "transformers",
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a: None),
        TrainerCallback=object,
    )
    _stub_module(monkeypatch, "trl", SFTTrainer=_FakeTrainer)
    _stub_module(monkeypatch, "model_lab.gemma4_moe_fused")
    _stub_module(
        monkeypatch,
        "model_lab.gemma4_moe_fused.train_sft",
        _to_prompt_completion=None,
        build_model=lambda args: (None, None),
        build_sft_config=lambda args: SimpleNamespace(),
        tokenized_length=lambda tok, ex: 10,
    )
    pyplot = SimpleNamespace(
        subplots=lambda **k: (_ for _ in ()).throw(RuntimeError("no plot"))
    )
    _stub_module(monkeypatch, "matplotlib", use=lambda backend: None, pyplot=pyplot)
    _stub_module(monkeypatch, "matplotlib.pyplot", subplots=pyplot.subplots)
    m = _load_isolated("model_lab.experiments.spill_experiment")
    monkeypatch.setattr(m, "MemSampler", _FakeSampler)
    monkeypatch.setattr(m.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(_FakePopen, "spawned", [])
    monkeypatch.setattr(_FakeSampler, "started", [])
    monkeypatch.setattr(_FakeTrainer, "rows_during_run", [])
    prefix = tmp_path / "trace"
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--out-prefix", str(prefix), "--n-short", "1", "--n-long", "1"],
    )
    return m, tmp_path


@pytest.mark.parametrize("name", ["trace_steps.csv", "trace_smi.csv"])
def test_spill_experiment_raises_close_error(
    monkeypatch: pytest.MonkeyPatch,
    spill_experiment: tuple[ModuleType, Path],
    name: str,
) -> None:
    m, tmp_path = spill_experiment
    _fail_close_on(monkeypatch, m, tmp_path / name, "w")
    with pytest.raises(OSError, match="injected close error"):
        m.main()


def test_spill_experiment_stops_samplers_when_smi_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    spill_experiment: tuple[ModuleType, Path],
) -> None:
    m, tmp_path = spill_experiment
    _fail_close_on(monkeypatch, m, tmp_path / "trace_smi.csv", "w")
    with pytest.raises(OSError):
        m.main()
    (proc,) = _FakePopen.spawned
    assert proc.terminated
    (sampler,) = _FakeSampler.started
    assert sampler.stop.is_set()


def test_spill_experiment_keeps_rows_after_training_crash(
    spill_experiment: tuple[ModuleType, Path],
) -> None:
    m, tmp_path = spill_experiment
    assert m.main() == 0
    assert _FakeTrainer.rows_during_run[1].startswith("1,10,")
    rows = (tmp_path / "trace_steps.csv").read_text().splitlines()
    assert rows[0].startswith("step,phase_len,time_s,")
    assert rows[1].startswith("1,10,")
    assert len(rows) == 2
    (proc,) = _FakePopen.spawned
    assert proc.open_at_spawn
    assert proc.stdout.closed


def test_spill_experiment_skips_chart_when_smi_close_fails(
    monkeypatch: pytest.MonkeyPatch,
    spill_experiment: tuple[ModuleType, Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    m, tmp_path = spill_experiment
    _fail_close_on(monkeypatch, m, tmp_path / "trace_smi.csv", "r")
    assert m.main() == 0
    assert "(chart skipped: [Errno 5] injected close error)" in capsys.readouterr().out


_BAND_TREND = Path(__file__).parents[1] / "experiments/voxcpm-pacelab/band_trend.py"


@pytest.fixture
def band_trend_cwd(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    _stub_module(monkeypatch, "soundfile")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(_BAND_TREND)])
    return tmp_path


def test_band_trend_raises_close_error(band_trend_cwd: Path) -> None:
    fake_open = _close_failing_open(Path("band_trend_last.json"), "w")
    with pytest.raises(OSError, match="injected close error"):
        runpy.run_path(str(_BAND_TREND), init_globals={"open": fake_open})


def test_band_trend_writes_rows(band_trend_cwd: Path) -> None:
    runpy.run_path(str(_BAND_TREND))
    assert (band_trend_cwd / "band_trend_last.json").read_text() == "[]"


class _FakeOptimizer:
    def __init__(self, params: list[Any], **kwargs: Any) -> None:
        pass

    def zero_grad(self) -> None:
        pass


class _FakeVRAMWatchdog:
    def __init__(self, **kwargs: Any) -> None:
        if "log_fn" in kwargs:
            kwargs["log_fn"]("ready")

    def as_trainer_callback(self) -> object:
        return object()


def _stub_gemma4_unified_imports(monkeypatch: pytest.MonkeyPatch) -> None:
    functional = _stub_module(monkeypatch, "torch.nn.functional")
    nn = _stub_module(monkeypatch, "torch.nn", functional=functional)
    _stub_module(
        monkeypatch,
        "torch",
        nn=nn,
        cuda=SimpleNamespace(is_available=lambda: True),
        device=str,
        no_grad=nullcontext,
    )
    optim = SimpleNamespace(AdamW8bit=_FakeOptimizer, PagedAdamW8bit=_FakeOptimizer)
    _stub_module(monkeypatch, "bitsandbytes", optim=optim)
    _stub_module(monkeypatch, "datasets", load_dataset=None)
    _stub_module(monkeypatch, "liger_kernel")
    _stub_module(
        monkeypatch,
        "liger_kernel.transformers",
        LigerFusedLinearCrossEntropyLoss=None,
    )
    _stub_module(
        monkeypatch,
        "peft",
        LoraConfig=None,
        get_peft_model=None,
        prepare_model_for_kbit_training=None,
    )
    _stub_module(monkeypatch, "peft.utils", set_peft_model_state_dict=None)
    _stub_module(monkeypatch, "safetensors")
    _stub_module(monkeypatch, "safetensors.torch", load_file=None)
    _stub_module(
        monkeypatch,
        "transformers",
        AutoModelForCausalLM=None,
        AutoTokenizer=None,
        BitsAndBytesConfig=None,
        TrainerCallback=object,
        get_linear_schedule_with_warmup=None,
    )
    _stub_module(monkeypatch, "trl", SFTConfig=None, SFTTrainer=None)
    _stub_module(monkeypatch, "model_lab.gemma4_moe_fused")
    _stub_module(
        monkeypatch,
        "model_lab.gemma4_moe_fused.vram_watchdog",
        VRAMWatchdog=_FakeVRAMWatchdog,
    )
    _stub_module(
        monkeypatch,
        "model_lab.gemma4_unified.confab_dpo_loss",
        diff_span=None,
        dpop_coeffs=None,
        pair_spans=None,
    )
    _stub_module(
        monkeypatch,
        "model_lab.gemma4_unified.orpo_loss",
        orpo_coeffs=None,
        orpo_loss=None,
    )


def _load_gemma4_unified_trainer(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> ModuleType:
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    _stub_gemma4_unified_imports(monkeypatch)
    train_dpo = _load_isolated("model_lab.gemma4_unified.train_dpo")
    monkeypatch.setitem(sys.modules, "model_lab.gemma4_unified.train_dpo", train_dpo)
    if name == "train_dpo":
        return train_dpo
    return _load_isolated(f"model_lab.gemma4_unified.{name}")


_MODEL_LAB = Path(__file__).parents[1] / "src/model_lab"


def _load_moe_fused_trainer(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    _stub_gemma4_unified_imports(monkeypatch)
    _stub_module(
        monkeypatch,
        "model_lab.gemma4_moe_fused",
        __path__=[str(_MODEL_LAB / "gemma4_moe_fused")],
        patch_gemma4_fused_moe=lambda: None,
    )
    _stub_module(
        monkeypatch,
        "model_lab.qwen35_moe_fused",
        __path__=[str(_MODEL_LAB / "qwen35_moe_fused")],
        patch_qwen35_fused_moe=lambda: None,
    )
    _stub_module(monkeypatch, "qwen3_moe_fused")
    _stub_module(monkeypatch, "qwen3_moe_fused.lora", patch_lora_config=lambda: None)
    train_sft = _load_isolated("model_lab.gemma4_moe_fused.train_sft")
    monkeypatch.setitem(sys.modules, "model_lab.gemma4_moe_fused.train_sft", train_sft)
    if name == "gemma4_moe_fused.train_sft":
        return train_sft
    return _load_isolated(f"model_lab.{name}")


def _load_trainer(monkeypatch: pytest.MonkeyPatch, name: str) -> ModuleType:
    if "." in name:
        return _load_moe_fused_trainer(monkeypatch, name)
    return _load_gemma4_unified_trainer(monkeypatch, name)


def _record_opens(
    monkeypatch: pytest.MonkeyPatch, *modules: ModuleType
) -> list[IO[Any]]:
    opened: list[IO[Any]] = []

    def fake_open(*args: Any, **kwargs: Any) -> IO[Any]:
        f: IO[Any] = _real_open(*args, **kwargs)
        opened.append(f)
        return f

    for module in modules:
        monkeypatch.setattr(module, "open", fake_open, raising=False)
    return opened


def _fake_moe_fused_model(
    monkeypatch: pytest.MonkeyPatch, m: ModuleType, model: Any, tokenizer: Any
) -> None:
    monkeypatch.setattr(m.torch, "bfloat16", None, raising=False)
    monkeypatch.setattr(
        m, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer)
    )
    monkeypatch.setattr(
        m,
        "AutoModelForCausalLM",
        SimpleNamespace(from_pretrained=lambda *a, **k: model),
    )
    monkeypatch.setattr(m, "BitsAndBytesConfig", lambda **kw: None)
    monkeypatch.setattr(m, "prepare_model_for_kbit_training", lambda model, **kw: model)
    monkeypatch.setattr(m, "LoraConfig", lambda **kw: None)
    monkeypatch.setattr(m, "get_peft_model", lambda model, config: model)


def _loop_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, empty_data: str
) -> SimpleNamespace:
    m = _load_trainer(monkeypatch, name)
    log = tmp_path / "training.log"
    log.write_text("earlier run\n")
    data = tmp_path / "data"
    data.write_text(empty_data)
    run = SimpleNamespace(
        m=m,
        log=log,
        data=data,
        crash=False,
        opened=_record_opens(monkeypatch, m),
        after_ready=[],
        at_save=[],
    )

    class _Watchdog(_FakeVRAMWatchdog):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            run.after_ready.append(log.read_text().splitlines())

    def save_pretrained(output: str) -> None:
        closed = [f.closed for f in run.opened if f.name == str(log)]
        run.at_save.append((closed, log.read_text().splitlines()))
        if run.crash:
            raise RuntimeError("CUDA out of memory")

    model = SimpleNamespace(
        config=SimpleNamespace(),
        gradient_checkpointing_enable=lambda **kw: None,
        print_trainable_parameters=lambda: None,
        get_output_embeddings=lambda: SimpleNamespace(weight=None),
        eval=lambda: None,
        train=lambda: None,
        parameters=lambda: [],
        save_pretrained=save_pretrained,
    )
    tokenizer = SimpleNamespace(save_pretrained=lambda output: None)
    argv = ["x", "--data", str(data), "--output", str(tmp_path / "out")]
    if "." in name:
        _fake_moe_fused_model(monkeypatch, m, model, tokenizer)
        argv += ["--mem-fraction", "0"]
    else:
        monkeypatch.setattr(m, "build_model", lambda args: (model, tokenizer))
    monkeypatch.setattr(m, "VRAMWatchdog", _Watchdog)
    monkeypatch.setattr(m, "TRAINING_LOG", str(log))
    monkeypatch.setattr(m, "LigerFusedLinearCrossEntropyLoss", lambda **kw: None)
    monkeypatch.setattr(m, "_selfcheck_flce", lambda *args: None)
    monkeypatch.setattr(m, "get_linear_schedule_with_warmup", lambda *args: None)
    monkeypatch.setattr(sys, "argv", argv)
    return run


@pytest.fixture(
    params=[
        ("train_dpo", "[]"),
        ("train_kto", ""),
        ("train_orpo", "[]"),
        ("gemma4_moe_fused.train_dpo", "[]"),
    ],
    ids=lambda p: p[0],
)
def loop_trainer(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> SimpleNamespace:
    name, empty_data = request.param
    return _loop_run(monkeypatch, tmp_path, name, empty_data)


_LOOP_LINES = ["earlier run", "[watchdog] ready"]


@pytest.mark.parametrize("crash", [False, True])
def test_loop_trainers_close_training_log_when_run_ends(
    loop_trainer: SimpleNamespace, crash: bool
) -> None:
    run = loop_trainer
    run.crash = crash
    if crash:
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            run.m.main()
    else:
        run.m.main()
    assert run.after_ready == [_LOOP_LINES]
    assert run.at_save == [([False], _LOOP_LINES)]
    assert run.log.read_text().splitlines() == _LOOP_LINES
    (fh,) = [f for f in run.opened if f.name == str(run.log)]
    assert fh.closed


def test_loop_trainers_raise_training_log_close_error(
    monkeypatch: pytest.MonkeyPatch, loop_trainer: SimpleNamespace
) -> None:
    run = loop_trainer
    _fail_close_on(monkeypatch, run.m, run.log, "a")
    with pytest.raises(OSError, match="injected close error"):
        run.m.main()
    assert run.at_save == [([], _LOOP_LINES)]
    assert run.log.read_text().splitlines() == _LOOP_LINES


def test_moe_fused_dpo_raises_data_close_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    run = _loop_run(monkeypatch, tmp_path, "gemma4_moe_fused.train_dpo", "[]")
    _fail_close_on(monkeypatch, run.m, run.data, "r")
    with pytest.raises(OSError, match="injected close error"):
        run.m.main()
    assert run.at_save == []
    assert run.log.read_text().splitlines() == _LOOP_LINES


class _StopAfterRead(Exception):
    pass


@pytest.fixture(params=["train_dpo", "train_orpo"])
def pair_trainer(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> SimpleNamespace:
    m = _load_gemma4_unified_trainer(monkeypatch, request.param)
    data = tmp_path / "pairs.json"
    data.write_text(json.dumps([{"prompt": "p", "chosen": "c", "rejected": "r"}]))
    run = SimpleNamespace(m=m, data=data, encoded=[])

    def encode(tokenizer: Any, prompt: Any, completion: Any, max_length: int) -> None:
        run.encoded.append((prompt, completion))
        raise _StopAfterRead

    model = SimpleNamespace(get_output_embeddings=lambda: SimpleNamespace(weight=None))
    monkeypatch.setattr(m, "TRAINING_LOG", str(tmp_path / "training.log"))
    monkeypatch.setattr(m, "build_model", lambda args: (model, None))
    monkeypatch.setattr(m, "LigerFusedLinearCrossEntropyLoss", lambda **kw: None)
    monkeypatch.setattr(m, "_selfcheck_flce", lambda *args: None)
    monkeypatch.setattr(m, "_encode_pair", encode)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--data", str(data), "--output", str(tmp_path / "out")],
    )
    return run


def test_pair_trainers_raise_data_close_error(
    monkeypatch: pytest.MonkeyPatch, pair_trainer: SimpleNamespace
) -> None:
    run = pair_trainer
    _fail_close_on(monkeypatch, run.m, run.data, "r")
    with pytest.raises(OSError, match="injected close error"):
        run.m.main()
    assert run.encoded == []


def test_pair_trainers_read_the_pairs(pair_trainer: SimpleNamespace) -> None:
    run = pair_trainer
    with pytest.raises(_StopAfterRead):
        run.m.main()
    assert run.encoded == [("p", "c")]


class _FakeSFTTrainer:
    crash = False
    made: list["_FakeSFTTrainer"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.callbacks = kwargs["callbacks"]
        self.saved: list[str] = []
        self.during_run: list[tuple[bool, list[str]]] = []
        self.after_metrics: list[list[str]] = []
        _FakeSFTTrainer.made.append(self)

    def train(self, resume_from_checkpoint: Any) -> None:
        state = SimpleNamespace(global_step=1, max_steps=1)
        fh = self.callbacks[1]._f
        self.callbacks[1].on_log(None, state, None, logs={"loss": 1.0})
        self.after_metrics.append(Path(fh.name).read_text().splitlines())
        for cb in self.callbacks:
            if hasattr(cb, "log_fn"):
                cb.log_fn("loss watchdog line")
        self.during_run.append((fh.closed, Path(fh.name).read_text().splitlines()))
        if self.crash:
            raise RuntimeError("CUDA out of memory")

    def save_model(self, output: str) -> None:
        self.saved.append(output)


_CallbackRun = tuple[ModuleType, Path, str, list[str], list[ModuleType]]
_SFT_STEP = "sft step 1/1 loss 1.0000 "


@pytest.fixture(
    params=[
        ("train_sft", "build_sft_config", _SFT_STEP, []),
        (
            "train_cpt",
            "build_cpt_config",
            "cpt step 1/1 loss 1.0000 ",
            ["loss watchdog line"],
        ),
        ("gemma4_moe_fused.train_sft", "build_sft_config", _SFT_STEP, []),
        ("qwen35_moe_fused.train_sft", "build_sft_config", _SFT_STEP, []),
    ],
    ids=lambda p: p[0],
)
def callback_trainer(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> _CallbackRun:
    name, config_builder, prefix, tail = request.param
    m = _load_trainer(monkeypatch, name)
    openers = [m]
    if name == "qwen35_moe_fused.train_sft":
        openers.append(sys.modules["model_lab.gemma4_moe_fused.train_sft"])
    log = tmp_path / "training.log"
    log.write_text("earlier run\n")
    monkeypatch.setattr(m, "TRAINING_LOG", str(log))
    monkeypatch.setattr(m, "build_model", lambda args: (None, None))
    monkeypatch.setattr(m, "build_dataset", lambda *args, **kw: [])
    monkeypatch.setattr(m, config_builder, lambda args: SimpleNamespace())
    monkeypatch.setattr(m, "SFTTrainer", _FakeSFTTrainer)
    monkeypatch.setattr(_FakeSFTTrainer, "made", [])
    if name == "train_cpt":
        monkeypatch.setattr(m, "_build_optimizer", lambda model, args: None)
        monkeypatch.setattr(m, "_log_run_summary", lambda *args: None)
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--data", "d.jsonl", "--output", str(tmp_path / "out")],
    )
    return m, log, prefix, tail, openers


@pytest.mark.parametrize("crash", [False, True])
def test_callback_trainers_close_training_log_when_run_ends(
    monkeypatch: pytest.MonkeyPatch,
    callback_trainer: _CallbackRun,
    crash: bool,
) -> None:
    m, log, prefix, tail, openers = callback_trainer
    opened = _record_opens(monkeypatch, *openers)
    monkeypatch.setattr(_FakeSFTTrainer, "crash", crash)
    if crash:
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            m.main()
    else:
        m.main()
    (trainer,) = _FakeSFTTrainer.made
    ((closed, lines),) = trainer.during_run
    assert not closed
    assert trainer.after_metrics == [lines[:2]]
    assert lines[0] == "earlier run"
    assert lines[1].startswith(prefix)
    assert lines[2:] == tail
    assert log.read_text().splitlines() == lines
    assert trainer.saved == ([] if crash else [str(log.parent / "out")])
    (fh,) = opened
    assert fh.closed


def test_callback_trainers_raise_training_log_close_error(
    monkeypatch: pytest.MonkeyPatch,
    callback_trainer: _CallbackRun,
) -> None:
    m, log, prefix, tail, openers = callback_trainer
    for module in openers:
        _fail_close_on(monkeypatch, module, log, "a")
    with pytest.raises(OSError, match="injected close error"):
        m.main()
    (trainer,) = _FakeSFTTrainer.made
    assert trainer.saved == [str(log.parent / "out")]
    lines = log.read_text().splitlines()
    assert lines[1].startswith(prefix)
    assert lines[2:] == tail
