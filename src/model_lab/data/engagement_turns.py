"""Turn-level predicates for engagement DPO pairs (v0.5).

The non-grounding failure is a FIRST-TURN decision: answer/refuse from parametric prior
vs start retrieving. These helpers locate that decision point in a trajectory flow
(assistant + [REPL Output] turns, as produced by the confab builder's flow filter).
"""

from typing import Any

from model_lab.data.confab_spans import is_repl_output


def first_engaged_turn(flow: list[dict[str, Any]]) -> dict[str, Any] | None:
    """First assistant turn immediately followed by a REPL-output turn, else None."""
    for i, t in enumerate(flow[:-1]):
        if t["role"] == "assistant" and is_repl_output(flow[i + 1]):
            return t
    return None


def is_no_engagement(turns: list[dict[str, Any]]) -> bool:
    """True if the trajectory never produced a REPL output (empty access trace)."""
    return not any(is_repl_output(t) for t in turns)


def final_assistant_turn(flow: list[dict[str, Any]]) -> dict[str, Any] | None:
    t: dict[str, Any]
    for t in reversed(flow):
        if t["role"] == "assistant":
            return t
    return None
