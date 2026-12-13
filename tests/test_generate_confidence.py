"""Tests for the confidence elicitation suffix in generate.py orchestrator prompts.

prehend's build_rlm_system_prompt calls .format(custom_tools_section=...) on the
WHOLE system prompt, so any literal braces in the suffix must be escaped or the
first completion of every --confidence run dies with KeyError before reaching
the model.
"""

import pytest

pytest.importorskip("prehend")

from prehend.core.types import QueryMetadata
from prehend.utils.prompts import build_rlm_system_prompt

from model_lab.rlm import generate


def _confidence_prompt(base: str) -> str:
    """The exact transformation make_rlm applies when confidence=True."""
    return base.replace(
        "{custom_tools_section}",
        generate.CONFIDENCE_SUFFIX + "\n\n{custom_tools_section}",
    )


def test_confidence_suffix_survives_prompt_format() -> None:
    prompt = _confidence_prompt(generate.ORCHESTRATOR_PROMPT)
    messages = build_rlm_system_prompt(
        system_prompt=prompt, query_metadata=QueryMetadata("some context")
    )
    rendered = messages[0]["content"]
    assert '{"confidence": N}' in rendered


def test_confidence_suffix_on_all_orchestrator_prompts() -> None:
    for name in (
        "ORCHESTRATOR_PROMPT",
        "COMPREHENSION_PROMPT",
        "MULTIHOP_PROMPT",
        "COMPREHENSION_NOSUB_PROMPT",
    ):
        prompt = _confidence_prompt(getattr(generate, name))
        messages = build_rlm_system_prompt(
            system_prompt=prompt, query_metadata=QueryMetadata("some context")
        )
        assert '{"confidence": N}' in messages[0]["content"], name
