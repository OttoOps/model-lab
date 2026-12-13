"""Tests for the memory cold/warm eval driver (src/model_lab/eval/memory_cold_warm.py).

The driver is the memory eval, so it opts the run into pushing metrics by
default - any invocation (not just the launch scripts that export it) populates
the prehend dashboard. benchmark.py itself stays opt-in for other callers.
"""

import pytest

pytest.importorskip("prehend")

import importlib.util
import os
import pathlib
from importlib.abc import Loader
from importlib.machinery import ModuleSpec
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

# Load src/model_lab/eval/memory_cold_warm.py by path (it's a script, not an importable
# package); its module-level `import benchmark` resolves via the repo root.
_PATH = (
    pathlib.Path(__file__).resolve().parent.parent
    / "src"
    / "model_lab"
    / "eval"
    / "memory_cold_warm.py"
)
_spec = cast(
    ModuleSpec,
    importlib.util.spec_from_file_location("memory_cold_warm", _PATH),
)
mcw = importlib.util.module_from_spec(_spec)
cast(Loader, _spec.loader).exec_module(mcw)


def _args(**kw: Any) -> SimpleNamespace:
    base = dict(
        model="m",
        url="http://localhost:8080/v1",
        tasks="multihop",
        tasks_dir=".",
        timeout=1,
        concurrency=1,
        max_iterations=1,
        max_depth=1,
        max_tasks=1,
        subcall_context_limit=0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_run_defaults_pushgateway_when_unset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.delenv("PREHEND_PUSHGATEWAY", raising=False)
    with patch.object(mcw.benchmark, "run_benchmark"):
        mcw._run("off", tmp_path, _args())
    assert os.environ.get("PREHEND_PUSHGATEWAY") == "127.0.0.1:9091"


def test_run_respects_explicit_pushgateway(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # An operator override (e.g. a remote gateway) must win over the default.
    monkeypatch.setenv("PREHEND_PUSHGATEWAY", "10.0.0.5:9091")
    with patch.object(mcw.benchmark, "run_benchmark"):
        mcw._run("off", tmp_path, _args())
    assert os.environ.get("PREHEND_PUSHGATEWAY") == "10.0.0.5:9091"


def test_run_empty_pushgateway_opts_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    # PREHEND_PUSHGATEWAY="" is a deliberate opt-out; setdefault must not clobber it.
    monkeypatch.setenv("PREHEND_PUSHGATEWAY", "")
    with patch.object(mcw.benchmark, "run_benchmark"):
        mcw._run("off", tmp_path, _args())
    assert os.environ.get("PREHEND_PUSHGATEWAY") == ""


def test_run_sets_phase_label(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.delenv("PREHEND_EVAL_PHASE", raising=False)
    with patch.object(mcw.benchmark, "run_benchmark"):
        mcw._run("off", tmp_path, _args())
    assert os.environ.get("PREHEND_EVAL_PHASE") == "off"


def _mem_args(**kw: Any) -> SimpleNamespace:
    """Args carrying the memory-phase attributes the cold/warm path reads."""
    return _args(
        embed_model="bge-m3",
        embed_url="http://localhost:8084/v1",
        reflect_model="m",
        reflect_url=None,
        k_max=0,
        min_cosine=0.0,
        learn_from_failure=False,
        **kw,
    )


def _seed_bank(path: pathlib.Path) -> Any:
    from prehend.memory.bank import Bank

    bank = Bank(path)
    bank.append(
        {
            "id": "seed",
            "polarity": "positive",
            "key_insight": "k",
            "embedding": [0.1, 0.2],
            "stats": {"use_count": 0, "hit_count": 0},
        }
    )
    return bank


def test_cold_phase_freezes_retrieval(tmp_path: pathlib.Path) -> None:
    # The cold baseline must write-without-retrieving: a later cold task can't
    # read memories distilled by earlier cold tasks in the same run.
    with patch.object(mcw.benchmark, "run_benchmark") as rb:
        mcw._run("cold", tmp_path, _mem_args(bank_dir=str(tmp_path / "bank")))
    assert rb.call_args.kwargs.get("freeze_retrieval") is True


def test_warm_phase_does_not_freeze_retrieval(tmp_path: pathlib.Path) -> None:
    # Warm retrieves normally against the bank cold populated.
    _seed_bank(tmp_path / "bank")
    with patch.object(mcw.benchmark, "run_benchmark") as rb:
        mcw._run("warm", tmp_path, _mem_args(bank_dir=str(tmp_path / "bank")))
    assert rb.call_args.kwargs.get("freeze_retrieval") is False


# --- reusable / versioned bank location ---


def test_resolve_bank_dir_defaults_persistent() -> None:
    # No --bank-dir -> the stable persistent location reused across runs, NOT a
    # per-run dir under --out.
    assert mcw._resolve_bank_dir(_args()) == mcw.DEFAULT_BANK_DIR


def test_resolve_bank_dir_override(tmp_path: pathlib.Path) -> None:
    # A distinct --bank-dir per memory-system config keeps "bank versions" apart.
    args = _args(bank_dir=str(tmp_path / "banks" / "v2"))
    assert mcw._resolve_bank_dir(args) == (tmp_path / "banks" / "v2")


def test_cold_appends_to_populated_bank(tmp_path: pathlib.Path) -> None:
    # Reuse: cold no longer requires an empty bank (freeze_retrieval makes it an
    # honest baseline regardless of contents), so it runs instead of exiting.
    _seed_bank(tmp_path / "bank")
    with patch.object(mcw.benchmark, "run_benchmark") as rb:
        mcw._run("cold", tmp_path, _mem_args(bank_dir=str(tmp_path / "bank")))
    assert rb.called  # did not sys.exit on the populated bank


def test_run_uses_resolved_bank_dir_for_memory_bank(tmp_path: pathlib.Path) -> None:
    # The bank location threaded to benchmark is the resolved (override) path,
    # decoupled from --out.
    _seed_bank(tmp_path / "bank")
    with patch.object(mcw.benchmark, "run_benchmark") as rb:
        mcw._run("warm", tmp_path, _mem_args(bank_dir=str(tmp_path / "bank")))
    assert rb.call_args.kwargs.get("memory_bank") == str(tmp_path / "bank")


@pytest.mark.parametrize("phase", ["off", "cold", "warm"])
def test_run_phases_require_tasks_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, phase: str
) -> None:
    monkeypatch.setattr("sys.argv", ["mcw", phase, "--out", str(tmp_path)])
    with patch.object(mcw, "_run") as run, pytest.raises(SystemExit):
        mcw.main()
    run.assert_not_called()


def test_compare_needs_no_tasks_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    monkeypatch.setattr("sys.argv", ["mcw", "compare", "--out", str(tmp_path)])
    with patch.object(mcw, "_compare") as compare:
        mcw.main()
    compare.assert_called_once()
