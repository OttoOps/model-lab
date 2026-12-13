import importlib.util

import pytest

collect_ignore = (
    [] if importlib.util.find_spec("gguf") else ["test_weights_lab_bytemap.py"]
)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--data", default=None, help="Path to DPO pairs JSON for test_dpo_data.py"
    )
    parser.addoption(
        "--tokenizer",
        default=None,
        help="HF tokenizer name/path for token-length checks",
    )
