import pytest

pytest.importorskip("prehend")

import subprocess
import sys


def test_tasks_dir_flag_is_accepted() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "model_lab.rlm.benchmark", "--help"],
        capture_output=True,
        text=True,
    )
    assert "--tasks-dir" in out.stdout
