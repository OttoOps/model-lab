from __future__ import annotations

from collections.abc import Mapping, Sequence

from model_lab.weights_lab.tier0.tapio import Piece

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def _header(effort: str) -> list[Piece]:
    return [(f"{IM_START}system\nReasoning effort is set to {effort}.{IM_END}\n", True)]


def render_messages(messages: Sequence[Mapping[str, str]], effort: str) -> list[Piece]:
    """Text-only subset of the Qwen4 GGUF chat template: system and user turns as
    is, assistant turns with an empty think block, message text never parsed for
    special tokens."""
    pieces = _header(effort)
    for m in messages:
        role = "system" if m["role"] == "developer" else m["role"]
        if role in ("system", "user"):
            pieces += [(f"{IM_START}{role}\n", True), (m["content"], False)]
            pieces.append((f"{IM_END}\n", True))
        elif role == "assistant":
            pieces.append((f"{IM_START}assistant\n{THINK_OPEN}{THINK_CLOSE}", True))
            pieces += [(m["content"].strip(), False), (f"{IM_END}\n", True)]
        else:
            raise ValueError(f"unsupported role {role!r}")
    return pieces


def generation_prompt(
    messages: Sequence[Mapping[str, str]], effort: str
) -> list[Piece]:
    return [
        *render_messages(messages, effort),
        (f"{IM_START}assistant\n{THINK_OPEN}", True),
    ]


def completion_tail(content: str) -> list[Piece]:
    return [(THINK_CLOSE, True), (content, False), (IM_END, True)]
