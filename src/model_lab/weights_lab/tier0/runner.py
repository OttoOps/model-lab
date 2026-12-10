from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from model_lab.weights_lab.tier0.build import Tokenizer
from model_lab.weights_lab.tier0.config import RunConfig
from model_lab.weights_lab.tier0.tapio import Piece, read_tokens, write_tokenize_request

HERE = Path(__file__).parent
DEFAULT_COMMIT = "8e0ada4d3a1fd96d24d327634b6e03d0172760a8"
CACHE_ROOT = Path.home() / ".cache" / "weights-lab"


class TapError(RuntimeError):
    pass


def tap_source_sha() -> str:
    out = subprocess.run(
        [
            "bash",
            "-c",
            'cat "$0/tap/tap.cpp" "$0/tap/CMakeLists.txt" | sha256sum',
            str(HERE),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return out.split()[0][:12]


ENV_FILTER = ("LLAMA_", "GGML_", "CUDA_", "NVIDIA_")


def tap_env() -> dict[str, str]:
    """The caller's environment minus every variable llama.cpp, ggml, CUDA or
    the NVIDIA driver reads as an argument or numeric switch, so the tap runs
    with exactly the settings the baseline fingerprint records."""
    return {k: v for k, v in os.environ.items() if not k.startswith(ENV_FILTER)}


def tap_binary(commit: str = DEFAULT_COMMIT) -> Path:
    path = (
        CACHE_ROOT
        / f"llama-tap-{commit[:9]}-{tap_source_sha()}"
        / "build/bin/llama-tap"
    )
    if not path.is_file():
        raise TapError(
            f"{path} is missing: run bash src/model_lab/weights_lab/tier0/build_tap.sh"
        )
    return path


def model_args(files: Sequence[Path]) -> list[str]:
    """llama.cpp splits a --shard value on commas and honors quotes, so a path
    holding either would load files the screen never hashed."""
    if bad := [str(f) for f in files[1:] if "," in str(f) or '"' in str(f)]:
        raise TapError(f"shard paths may not contain a comma or quote: {bad}")
    args = ["-m", str(files[0])]
    for f in files[1:]:
        args += ["--shard", str(f)]
    return args


def make_tokenizer(binary: Path, files: Sequence[Path]) -> Tokenizer:
    def tokenize(docs: Sequence[Sequence[Piece]]) -> list[list[int]]:
        with tempfile.TemporaryDirectory(prefix="wl-tap-tok-") as tmp:
            req, out = Path(tmp) / "req.bin", Path(tmp) / "out.bin"
            write_tokenize_request(req, docs)
            env = {**tap_env(), "CUDA_VISIBLE_DEVICES": ""}
            res = subprocess.run(
                [
                    str(binary),
                    "tokenize",
                    "--tap-in",
                    str(req),
                    "--tap-out",
                    str(out),
                    *model_args(files),
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            if res.returncode != 0:
                raise TapError(f"tokenize failed: {res.stderr[-2000:]}")
            toks = read_tokens(out)
        if len(toks) != len(docs):
            raise TapError(f"tokenize returned {len(toks)} docs for {len(docs)}")
        return toks

    return tokenize


@dataclass(frozen=True)
class ScoreRun:
    spec: Path
    records: Path
    greedy: Path
    log: Path
    ref_in: Path | None = None
    ref_offset: int = 0
    ref_out: Path | None = None
    tail_in: Path | None = None
    tail_out: Path | None = None


def score_command(
    binary: Path,
    files: Sequence[Path],
    run: ScoreRun,
    n_ctx: int,
    rc: RunConfig,
    lane: bool,
) -> list[str]:
    cmd = [
        str(binary),
        "score",
        "--tap-in",
        str(run.spec),
        "--tap-out",
        str(run.records),
        "--tap-greedy-out",
        str(run.greedy),
    ]
    if run.ref_in is not None:
        cmd += [
            "--tap-ref-in",
            str(run.ref_in),
            "--tap-ref-offset",
            str(run.ref_offset),
        ]
    if run.tail_in is not None:
        cmd += ["--tap-ref-tail-in", str(run.tail_in)]
    if run.ref_out is not None:
        cmd += ["--tap-ref-out", str(run.ref_out)]
    if run.tail_out is not None:
        cmd += ["--tap-ref-tail-out", str(run.tail_out)]
    cmd += model_args(files)
    cmd += [
        "-c",
        str(n_ctx),
        "-b",
        str(rc.batch),
        "-ub",
        str(rc.ubatch),
        *rc.extra_args,
    ]
    if lane:
        gp = shutil.which("gpu-policy") or "gpu-policy"
        cmd = [gp, "run", "--need", str(rc.need_mib), "--wait", "--", *cmd]
    return cmd


def run_score(cmd: Sequence[str], log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    env = tap_env()
    with log.open("w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        res = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    text = log.read_text()
    if res.returncode != 0 or "TAP_DONE" not in text:
        raise TapError(f"llama-tap score exited {res.returncode}; see {log}")


def context_for(max_len: int) -> int:
    return ((max_len + 255) // 256) * 256
