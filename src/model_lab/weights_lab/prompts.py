from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ALIAS = "qwen4-35b-a3b"
SECTIONS = 60
LONG_76K_BLOCKS = 45
LONG_76K_SHA256 = "676b0070aea2693f92ae021ec29ff5684051ff6b9e54213c80d514edf914345b"


def archival_prompt(n_blocks: int) -> str:
    head = (
        f"Below is an archival dataset of {n_blocks} blocks. Read it carefully, then "
        "produce a "
        "detailed 1500-token statistical report analyzing patterns across blocks 0000 "
        "to "
        f"{n_blocks - 1:04d}, checking checksums, trends, and anomalies."
    )
    sections = " ".join(
        f"section_{k}: value={(k * 7919) % 99991} delta={(k * 39192) % 65537} "
        f"note=alpha_{k}_beta_{k}"
        for k in range(SECTIONS)
    )
    return (
        head
        + "\n\n"
        + "\n".join(f"[BLOCK {b:04d}] {sections}" for b in range(n_blocks))
    )


def long_request(n_blocks: int, temperature: float) -> dict[str, Any]:
    return {
        "model": ALIAS,
        "messages": [{"role": "user", "content": archival_prompt(n_blocks)}],
        "max_tokens": 1200,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
    }


def _chat(content: str, **extra: Any) -> dict[str, Any]:
    return {"model": ALIAS, "messages": [{"role": "user", "content": content}], **extra}


WARMUP = _chat("List the first 50 prime numbers.", max_tokens=128, temperature=0.0)


@dataclass(frozen=True)
class Case:
    name: str
    depth: int
    greedy: bool
    request: dict[str, Any] | None = None
    target_tokens: int | None = None


BENCH2_CASES: tuple[Case, ...] = (
    Case(
        "short_code_g",
        0,
        True,
        _chat(
            "Implement a complete C++20 lock-free ring buffer with unit tests and "
            "explain memory "
            "ordering choices.",
            max_tokens=1200,
            temperature=0.0,
        ),
    ),
    Case(
        "short_math_g",
        0,
        True,
        _chat(
            "Write a thorough step-by-step derivation of the prime number theorem and "
            "Chebyshev "
            "bounds with numerical examples.",
            max_tokens=1200,
            temperature=0.0,
        ),
    ),
    Case(
        "smoke_budget_s",
        0,
        False,
        _chat(
            "List every prime number below 3000, then give their sum.",
            max_tokens=8192,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=42,
            thinking_budget_tokens=256,
            chat_template_kwargs={"reasoning_effort": "xhigh"},
        ),
    ),
    Case("long_76k_g", 76_000, True, long_request(LONG_76K_BLOCKS, 0.0)),
)

DEPTH_CASES: tuple[Case, ...] = (
    Case("depth_32k_g", 32_768, True, target_tokens=32_768),
    Case("depth_128k_g", 131_072, True, target_tokens=131_072),
    Case("depth_262k_g", 262_144, True, target_tokens=262_144),
)

ALL_CASES = BENCH2_CASES + DEPTH_CASES
DEPTHS = (0, 32_768, 131_072, 262_144)


def blocks_for(
    target_tokens: int, head_tokens: int, block_tokens: int, slack: int
) -> int:
    n = (target_tokens - slack - head_tokens) // block_tokens
    if n < 1:
        raise ValueError(
            f"{target_tokens} tokens cannot hold one block of {block_tokens}"
        )
    return n


def depth_request(n_blocks: int) -> dict[str, Any]:
    req = long_request(n_blocks, 0.0)
    req["cache_prompt"] = False
    return req
