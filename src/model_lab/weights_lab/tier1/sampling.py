from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

REASONING_BUDGET = 262_144
ANSWER_BUDGET = 131_072
EFFORTS = ("xhigh", "high", "low")
EFFORT_RE = re.compile(r"Reasoning effort is set to (\w+)\.")


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 0.0
    reasoning_effort: str = "high"
    reasoning_budget: int = REASONING_BUDGET
    max_tokens: int = REASONING_BUDGET + ANSWER_BUDGET

    def __post_init__(self) -> None:
        if self.reasoning_effort not in EFFORTS:
            raise ValueError(
                f"reasoning_effort {self.reasoning_effort!r} not in {EFFORTS}"
            )
        if not 0 < self.reasoning_budget <= self.max_tokens:
            raise ValueError("need 0 < reasoning_budget <= max_tokens")

    def capped(
        self, ctx_size: int, prompt_tokens: int, answer_reserve: int
    ) -> Sampling:
        room = ctx_size - prompt_tokens
        if room <= answer_reserve:
            raise ValueError(
                f"prompt of {prompt_tokens} tokens leaves {room} of {ctx_size}, "
                f"under the {answer_reserve}-token answer reserve"
            )
        max_tokens = min(self.max_tokens, room)
        budget = min(self.reasoning_budget, max_tokens - answer_reserve)
        return replace(self, max_tokens=max_tokens, reasoning_budget=budget)

    def body(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "presence_penalty": self.presence_penalty,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_budget_tokens": self.reasoning_budget,
            "max_tokens": self.max_tokens,
        }

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


SERVER_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty")
NEUTRAL_SAMPLERS: dict[str, float] = {
    "mirostat": 0,
    "typical_p": 1.0,
    "xtc_probability": 0.0,
    "dry_multiplier": 0.0,
    "top_n_sigma": -1.0,
    "repeat_penalty": 1.0,
    "frequency_penalty": 0.0,
    "dynatemp_range": 0.0,
}
SAMPLER_CHAIN = ("top_k", "top_p", "min_p", "temperature")
NEUTRALIZED = frozenset({"penalties", "dry", "top_n_sigma", "typ_p", "xtc"})


@dataclass(frozen=True)
class Check:
    field: str
    expected: object
    actual: object

    @property
    def ok(self) -> bool:
        if isinstance(self.expected, float) and isinstance(self.actual, int | float):
            return math.isclose(self.expected, float(self.actual), abs_tol=1e-6)
        return self.expected == self.actual


def prompt_effort(prompt: str) -> str | None:
    found = EFFORT_RE.findall(prompt)
    return found[0] if found else None


def server_checks(
    expected: Sampling,
    params: Mapping[str, object],
    prompt: str | None,
    seed: int | None = None,
) -> list[Check]:
    checks = [Check(f, getattr(expected, f), params.get(f)) for f in SERVER_FIELDS]
    checks.append(Check("n_predict", expected.max_tokens, params.get("n_predict")))
    checks += [Check(k, v, params.get(k)) for k, v in NEUTRAL_SAMPLERS.items()]
    chain = params.get("samplers")
    active = (
        [x for x in chain if x not in NEUTRALIZED] if isinstance(chain, list) else None
    )
    checks.append(Check("samplers", list(SAMPLER_CHAIN), active))
    checks.append(
        Check(
            "reasoning_effort", expected.reasoning_effort, prompt_effort(prompt or "")
        )
    )
    if seed is not None:
        checks.append(Check("seed", seed, params.get("seed")))
    return checks


def request_checks(expected: Sampling, body: Mapping[str, object]) -> list[Check]:
    want = expected.body()
    return [Check(f"request.{k}", v, body.get(k)) for k, v in want.items()]


def failures(checks: Sequence[Check]) -> list[Check]:
    return [c for c in checks if not c.ok]
