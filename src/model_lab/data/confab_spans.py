"""Pure text/span helpers for confab-DPO data building. Copied verbatim from
probe_output_conditioning.py so data scripts import them without probe's torch deps."""

import re
from typing import Any

DOCID_RE = re.compile(r"\b\d{2,3}(?:\.\d{1,2})?\b")  # 300.5 / 104 / 002
# Marks a REPL-output user msg. This module's consumer is the confab-DPO builder
# (build_confab_span_dpo_pairs.py), which operates on convert_to_dpo.trajectory_to_turns
# output -- and that relabels REPL-output turns to "[REPL Output]:\n<output>" (see
# convert_to_dpo.py:102), NOT "Code executed:". "Code executed:" is the sentinel used by
# probe_output_conditioning.py, which reads RAW trajectory messages directly (a
# different turn shape) -- do not conflate the two call sites.
REPL_PREFIX = "[REPL Output]:"


def find_char_spans(haystack: str, needle: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]]
    spans, i = [], 0
    if not needle:
        return spans
    while True:
        j = haystack.find(needle, i)
        if j < 0:
            break
        spans.append((j, j + len(needle)))
        i = j + len(needle)
    return spans


def is_repl_output(msg: dict[str, Any]) -> bool:
    """A REPL/tool-output turn: user role whose content is program output, not the
    task."""
    return msg.get("role") == "user" and msg.get("content", "").lstrip().startswith(
        REPL_PREFIX
    )


def prior_output_text(msgs: list[dict[str, Any]]) -> str:
    return "\n".join(m["content"] for m in msgs if is_repl_output(m))
