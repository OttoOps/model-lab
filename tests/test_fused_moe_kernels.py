import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parent.parent
KERNEL_FILES = [
    ROOT / "src" / "model_lab" / "gemma4_moe_fused" / "_kernels.py",
    ROOT / "src" / "model_lab" / "qwen35_moe_fused" / "_kernels.py",
]
FAKE_PACKAGE = {
    "__init__.py": "",
    "modular_qwen3_moe_fused.py": "class MoeFusedLinear: pass\n",
    "kernels/__init__.py": "",
    "kernels/indexing.py": "def get_expert_offsets_and_idx(): pass\n",
    "quantize/__init__.py": "",
    "quantize/layer.py": "class MoeFusedLinear4bit: pass\n",
}


def fake_repo(root: Path) -> Path:
    for rel, text in FAKE_PACKAGE.items():
        path = root / "qwen3_moe_fused" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("QWEN3_MOE_FUSED_REPO", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [m for m in sys.modules if m.split(".")[0] == "qwen3_moe_fused"]:
        monkeypatch.delitem(sys.modules, name)
    generic = ModuleType("transformers.utils.generic")
    generic.OutputRecorder = object  # type: ignore[attr-defined]
    utils = ModuleType("transformers.utils")
    utils.generic = generic  # type: ignore[attr-defined]
    transformers = ModuleType("transformers")
    transformers.utils = utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.utils", utils)
    monkeypatch.setitem(sys.modules, "transformers.utils.generic", generic)
    yield
    for name in [m for m in sys.modules if m.split(".")[0] == "qwen3_moe_fused"]:
        del sys.modules[name]


def load(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"_kernels_under_test_{path.parent.name}", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_env_var_wins_over_installed_package(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = fake_repo(tmp_path / "installed")
    checkout = fake_repo(tmp_path / "checkout")
    sys.path.insert(0, str(installed))
    monkeypatch.setenv("QWEN3_MOE_FUSED_REPO", str(checkout))

    module = load(path)

    assert str(checkout) == module.KERNEL_SOURCE
    assert sys.modules["qwen3_moe_fused"].__file__ == str(
        checkout / "qwen3_moe_fused" / "__init__.py"
    )
    assert module.MoeFusedLinear.__module__ == "qwen3_moe_fused.modular_qwen3_moe_fused"


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_installed_package_used_without_env_var(path: Path, tmp_path: Path) -> None:
    installed = fake_repo(tmp_path / "installed")
    sys.path.insert(0, str(installed))

    module = load(path)

    assert str(installed) == module.KERNEL_SOURCE
    assert sys.modules["qwen3_moe_fused"].__file__ == str(
        installed / "qwen3_moe_fused" / "__init__.py"
    )


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_env_var_without_package_is_an_error(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QWEN3_MOE_FUSED_REPO", str(tmp_path))

    with pytest.raises(ImportError, match="has no qwen3_moe_fused/ package"):
        load(path)


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_neither_source_is_an_error(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_find_spec = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> object:
        if name == "qwen3_moe_fused":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)

    with pytest.raises(ImportError, match="fused-MoE kernels not found"):
        load(path)


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_env_var_moves_checkout_ahead_of_installed_package(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = fake_repo(tmp_path / "installed")
    checkout = fake_repo(tmp_path / "checkout")
    sys.path.insert(0, str(installed))
    sys.path.append(str(checkout))
    monkeypatch.setenv("QWEN3_MOE_FUSED_REPO", str(checkout))

    load(path)

    assert sys.path.index(str(checkout)) == 0
    assert sys.path.count(str(checkout)) == 1
    assert sys.modules["qwen3_moe_fused"].__file__ == str(
        checkout / "qwen3_moe_fused" / "__init__.py"
    )


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_env_var_conflicting_with_loaded_copy_is_an_error(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installed = fake_repo(tmp_path / "installed")
    checkout = fake_repo(tmp_path / "checkout")
    sys.path.insert(0, str(installed))
    load(path)
    monkeypatch.setenv("QWEN3_MOE_FUSED_REPO", str(checkout))

    before = list(sys.path)
    with pytest.raises(ImportError, match="already imported from"):
        load(path)
    assert sys.path == before


@pytest.mark.parametrize("path", KERNEL_FILES, ids=lambda p: p.parent.name)
def test_env_var_with_namespace_copy_loaded_is_an_error(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    namespace = ModuleType("qwen3_moe_fused")
    namespace.__path__ = [str(tmp_path / "elsewhere" / "qwen3_moe_fused")]
    monkeypatch.setitem(sys.modules, "qwen3_moe_fused", namespace)
    checkout = fake_repo(tmp_path / "checkout")
    monkeypatch.setenv("QWEN3_MOE_FUSED_REPO", str(checkout))

    before = list(sys.path)
    with pytest.raises(ImportError, match="already imported from a namespace"):
        load(path)
    assert sys.path == before
