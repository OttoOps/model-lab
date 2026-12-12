from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

Device = Literal["GPU", "CPU"]

FFN_EXPS_REGEX = r"\.ffn_(up|down|gate|gate_up)_(ch|)exps"


@dataclass(frozen=True)
class Override:
    pattern: str
    device: Device


@dataclass(frozen=True)
class Profile:
    name: str
    source: str
    n_gpu_layers: int
    overrides: tuple[Override, ...]
    load_mtp: bool
    flags: tuple[str, ...] = field(default=())

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "source": self.source,
            "flags": list(self.flags),
            "n_gpu_layers": self.n_gpu_layers,
            "overrides": [
                {"pattern": o.pattern, "device": o.device} for o in self.overrides
            ],
            "load_mtp": self.load_mtp,
        }


def buffer_device(buft: str) -> Device:
    upper = buft.upper()
    if upper == "CPU" or upper.startswith("CPU_") or upper.endswith("_HOST"):
        return "CPU"
    if upper.startswith(("CUDA", "GPU", "VULKAN", "METAL", "ROCM")):
        return "GPU"
    raise ValueError(f"unknown buffer type {buft!r}")


def parse_override_tensor(arg: str) -> list[Override]:
    overrides: list[Override] = []
    for item in arg.split(","):
        pattern, sep, buft = item.rpartition("=")
        if not sep or not pattern:
            raise ValueError(f"bad --override-tensor item {item!r}")
        overrides.append(Override(pattern, buffer_device(buft)))
    return overrides


def n_cpu_moe_overrides(n: int) -> list[Override]:
    return [Override(rf"blk\.{i}{FFN_EXPS_REGEX}", "CPU") for i in range(n)]


def profile_from_flags(name: str, source: str, flags: Sequence[str]) -> Profile:
    n_gpu_layers = -1
    load_mtp = False
    overrides: list[Override] = []
    it = iter(flags)
    for flag in it:
        if flag in ("-ngl", "--n-gpu-layers", "--gpu-layers"):
            n_gpu_layers = int(next(it))
        elif flag in ("-ot", "--override-tensor"):
            overrides.extend(parse_override_tensor(next(it)))
        elif flag in ("-ncmoe", "--n-cpu-moe"):
            overrides.extend(n_cpu_moe_overrides(int(next(it))))
        elif flag in ("-cmoe", "--cpu-moe"):
            overrides.append(Override(FFN_EXPS_REGEX, "CPU"))
        elif flag == "--spec-type":
            spec_types = next(it).split(",")
            load_mtp = load_mtp or (
                "draft-mtp" in spec_types and "none" not in spec_types
            )
        elif flag == "--load-mtp":
            load_mtp = True
        else:
            raise ValueError(f"flag {flag!r} has no placement meaning here")
    if n_gpu_layers < 0:
        raise ValueError("profile needs an explicit -ngl")
    return Profile(name, source, n_gpu_layers, tuple(overrides), load_mtp, tuple(flags))


SERVE_262K = profile_from_flags(
    "serve-262k",
    "~/qwen4-bench/eval/lcb_job.sh: the LiveCodeBench baseline server at the 262k "
    "reasoning cap "
    "(--ctx-size 282624). models/rlm-models.ini has no active Qwen4 section; its "
    "disabled "
    "[qwen4-35b-a3b-q4kxl-256k] places tensors the same way except token_embd, which "
    "it "
    "leaves on the CPU.",
    [
        "--n-gpu-layers",
        "99",
        "--override-tensor",
        r"^token_embd\.weight$=CUDA0,per_layer_token_embd=CPU",
        "--spec-type",
        "draft-dflash2",
    ],
)

BF16_KLD = profile_from_flags(
    "bf16-kld",
    "~/qwen4-bench/eval/kld.sh: the BF16 llama-perplexity reference run (expert "
    "offload).",
    ["-ngl", "99", "-ncmoe", "30", "-ot", "per_layer_token_embd=CPU"],
)

PROFILES: dict[str, Profile] = {p.name: p for p in (SERVE_262K, BF16_KLD)}
