from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from model_lab.weights_lab.manifest import Model
from model_lab.weights_lab.profiles import SERVE_262K, Profile

SPEC_FLAGS = ("--spec-type", "--spec-draft-n-max")


@dataclass(frozen=True)
class ServerProfile:
    name: str
    source: str
    placement: Profile
    ctx_size: int
    args: tuple[str, ...]
    draft_args: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)

    def placement_flags(self) -> list[str]:
        out: list[str] = []
        it = iter(self.placement.flags)
        for flag in it:
            value = next(it)
            if flag in SPEC_FLAGS:
                continue
            out += [flag, value]
        return out

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "source": self.source,
            "placement": self.placement.name,
            "ctx_size": self.ctx_size,
            "placement_flags": self.placement_flags(),
            "args": list(self.args),
            "draft_args": list(self.draft_args),
            "env": dict(self.env),
        }


SERVE_262K_SERVER = ServerProfile(
    name="serve-262k",
    source=(
        "~/qwen4-bench/eval/lcb_job.sh server flags (the LiveCodeBench baseline at the "
        "262k cap), "
        "with the environment ~/qwen4-bench/linux/run_ab.sh and opt/sweep.sh give "
        "bench2.sh "
        "(LLAMA_SPEC_EARLY=1, GGML_CUDA_GRAPH_OPT=2) and bench2.sh's --metrics."
    ),
    placement=SERVE_262K,
    ctx_size=282624,
    args=(
        "--load-mode",
        "mmap",
        "--lazy-mode",
        "off",
        "--flash-attn",
        "on",
        "--cache-type-k",
        "q4_0",
        "--cache-type-v",
        "q4_0",
        "--ctx-size",
        "282624",
        "--parallel",
        "1",
        "--batch-size",
        "4096",
        "--ubatch-size",
        "256",
        "--cache-ram",
        "0",
        "--kv-unified",
        "--jinja",
        "--reasoning-budget",
        "262144",
        "--temperature",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        "0.0",
        "--metrics",
    ),
    draft_args=("--spec-type", "draft-dflash2", "--spec-draft-n-max", "4"),
    env={"LLAMA_SPEC_EARLY": "1", "GGML_CUDA_GRAPH_OPT": "2"},
)

SERVER_PROFILES: dict[str, ServerProfile] = {p.name: p for p in (SERVE_262K_SERVER,)}


def _arg(args: Sequence[str], flag: str) -> str:
    i = list(args).index(flag)
    return args[i + 1]


def model_paths(model: Model) -> tuple[Path, list[Path]]:
    first, *rest = model.load
    return first, rest


def _server_head(binary: Path, model: Model, port: int, alias: str) -> list[str]:
    first, shards = model_paths(model)
    cmd = [
        str(binary),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--alias",
        alias,
        "--log-colors",
        "off",
        "--model",
        str(first),
    ]
    if shards:
        cmd += ["--shard", ",".join(str(p) for p in shards)]
    return cmd


def server_command(
    binary: Path,
    profile: ServerProfile,
    model: Model,
    drafter: Model | None,
    port: int,
    alias: str,
) -> list[str]:
    cmd = _server_head(binary, model, port, alias)
    if drafter is not None:
        cmd += ["--model-draft", str(drafter.load[0]), *profile.draft_args]
    return cmd + profile.placement_flags() + list(profile.args)


def load_check_command(
    binary: Path, model: Model, port: int, alias: str, ctx_size: int = 4096
) -> list[str]:
    """llama-server on the CPU alone with --check-tensors: every tensor's data is
    validated as it loads, and a tensor with a non-finite value stops the load."""
    return _server_head(binary, model, port, alias) + [
        "--check-tensors",
        "--device",
        "none",
        "--n-gpu-layers",
        "0",
        "--load-mode",
        "mmap",
        "--ctx-size",
        str(ctx_size),
    ]


def bench_command(
    binary: Path,
    profile: ServerProfile,
    model: Model,
    depths: Sequence[int],
    n_prompt: int,
    n_gen: int,
    reps: int,
) -> list[str]:
    first, shards = model_paths(model)
    cmd = [str(binary), "-m", str(first)]
    if shards:
        cmd += ["--shard", ",".join(str(p) for p in shards)]
    it = iter(profile.placement_flags())
    for flag in it:
        value = next(it)
        if flag in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
            cmd += ["-ngl", value]
        elif flag in ("-ot", "--override-tensor"):
            cmd += ["-ot", value.replace(",", ";")]
        else:
            raise ValueError(f"no llama-bench form for placement flag {flag!r}")
    return cmd + [
        "-fa",
        "1",
        "-ctk",
        _arg(profile.args, "--cache-type-k"),
        "-ctv",
        _arg(profile.args, "--cache-type-v"),
        "-b",
        _arg(profile.args, "--batch-size"),
        "-ub",
        _arg(profile.args, "--ubatch-size"),
        "-lm",
        _arg(profile.args, "--load-mode"),
        "-lzm",
        _arg(profile.args, "--lazy-mode"),
        "-d",
        ",".join(str(d) for d in depths),
        "-p",
        str(n_prompt),
        "-n",
        str(n_gen),
        "-r",
        str(reps),
        "-o",
        "json",
        "--progress",
    ]
