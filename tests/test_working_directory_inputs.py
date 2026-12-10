import json
import os
import subprocess
import sys
from pathlib import Path

from model_lab.rlm.build_format_dpo import harvest_positives


def test_generate_reads_dotenv_from_the_working_directory(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("LOCAL_LLM_BASE_URL=http://checkout.invalid/v1\n")
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import model_lab.rlm.generate as g\nprint(g.LOCAL_LLM_BASE_URL)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "LOCAL_LLM_BASE_URL"}
    result = subprocess.run(
        [sys.executable, str(probe)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "http://checkout.invalid/v1"


def test_harvest_positives_reads_the_given_raw_dir(tmp_path: Path) -> None:
    move = "Looking first.\n```repl\nprint(len(context))\n```"
    records = [{"meta": True}, {"response": move}]
    (tmp_path / "task_a_2026-01-01.jsonl").write_text(
        "\n".join(json.dumps(r) for r in records) + "\n"
    )
    assert harvest_positives(raw_dir=tmp_path) == [("task_a", "print(len(context))")]
