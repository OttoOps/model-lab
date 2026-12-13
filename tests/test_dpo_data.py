"""Validate DPO pair files before committing to a long training run.

Catches the structural, role-ordering, and length problems that would either
crash DPOTrainer at step 0, silently produce NaN losses mid-run, or get
truncated into misleading negatives. Run this BEFORE launching train_dpo.py.

Usage:
    pytest tests/test_dpo_data.py --data trajectories/sft/dpo_pairs_12b_combined.json
    pytest tests/test_dpo_data.py  # uses default path from train_dpo.py
"""

import pytest

pytest.importorskip("bitsandbytes")

import json
from pathlib import Path
from typing import Any, cast

from model_lab.gemma4_unified.train_dpo import make_parser

DEFAULT_DATA = make_parser().get_default("data")
DEFAULT_MAX_LENGTH = make_parser().get_default("max_length")
DEFAULT_MAX_PROMPT_LENGTH = make_parser().get_default("max_prompt_length")


@pytest.fixture(scope="session")
def data_path(request: pytest.FixtureRequest) -> Path:
    p = request.config.getoption("--data") or DEFAULT_DATA
    path = Path(p)
    if not path.exists():
        pytest.skip(f"DPO data file not found: {path}")
    return path


@pytest.fixture(scope="session")
def pairs(data_path: Path) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], json.loads(data_path.read_text()))


@pytest.fixture(scope="session")
def tokenizer(request: pytest.FixtureRequest) -> Any:
    name = request.config.getoption("--tokenizer")
    if name is None:
        pytest.skip("--tokenizer not provided; skipping token-length checks")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


# ── structural checks ──────────────────────────────────────────────


def test_nonempty(pairs: list[dict[str, Any]]) -> None:
    assert len(pairs) > 0, "DPO file is empty"


def test_required_keys(pairs: list[dict[str, Any]]) -> None:
    for i, p in enumerate(pairs):
        for key in ("prompt", "chosen", "rejected"):
            assert key in p, f"pair {i}: missing key '{key}'"


def test_values_are_message_lists(pairs: list[dict[str, Any]]) -> None:
    for i, p in enumerate(pairs):
        for key in ("prompt", "chosen", "rejected"):
            val = p[key]
            assert isinstance(val, list), (
                f"pair {i}.{key}: expected list, got {type(val).__name__}"
            )
            assert len(val) > 0, f"pair {i}.{key}: empty message list"
            for j, msg in enumerate(val):
                assert isinstance(msg, dict), f"pair {i}.{key}[{j}]: expected dict"
                assert "role" in msg, f"pair {i}.{key}[{j}]: missing 'role'"
                assert "content" in msg, f"pair {i}.{key}[{j}]: missing 'content'"


def test_prompt_roles_are_system_or_user(pairs: list[dict[str, Any]]) -> None:
    for i, p in enumerate(pairs):
        for j, msg in enumerate(p["prompt"]):
            assert msg["role"] in ("system", "user"), (
                f"pair {i}.prompt[{j}]: unexpected role '{msg['role']}' "
                "(expected system/user)"
            )


def test_chosen_rejected_contain_assistant(pairs: list[dict[str, Any]]) -> None:
    for i, p in enumerate(pairs):
        chosen_roles = {m["role"] for m in p["chosen"]}
        rejected_roles = {m["role"] for m in p["rejected"]}
        assert "assistant" in chosen_roles, f"pair {i}.chosen: no assistant message"
        assert "assistant" in rejected_roles, f"pair {i}.rejected: no assistant message"


def test_no_empty_content(pairs: list[dict[str, Any]]) -> None:
    bad = []
    for i, p in enumerate(pairs):
        for key in ("prompt", "chosen", "rejected"):
            for j, msg in enumerate(p[key]):
                if not msg["content"] or not msg["content"].strip():
                    bad.append(f"pair {i}.{key}[{j}] (role={msg['role']})")
    assert not bad, f"Empty content in {len(bad)} messages: {bad[:10]}"


def test_no_duplicate_pairs(pairs: list[dict[str, Any]]) -> None:
    seen = set()
    dupes = []
    for i, p in enumerate(pairs):
        prompt_sig = json.dumps(p["prompt"], sort_keys=True)
        chosen_sig = json.dumps(p["chosen"], sort_keys=True)
        rejected_sig = json.dumps(p["rejected"], sort_keys=True)
        key = (prompt_sig, chosen_sig, rejected_sig)
        if key in seen:
            dupes.append(i)
        seen.add(key)
    assert not dupes, f"{len(dupes)} duplicate pairs at indices: {dupes[:20]}"


def test_chosen_differs_from_rejected(pairs: list[dict[str, Any]]) -> None:
    identical = []
    for i, p in enumerate(pairs):
        if p["chosen"] == p["rejected"]:
            identical.append(i)
    assert not identical, (
        f"{len(identical)} pairs where chosen == rejected: {identical[:20]}"
    )


# ── char-length checks (no tokenizer needed) ───────────────────────


def _total_chars(msgs: list[dict[str, Any]]) -> int:
    return sum(len(m["content"]) for m in msgs)


def test_no_runaway_rejected(pairs: list[dict[str, Any]]) -> None:
    """Rejected > 20K chars is a student spiral.

    It would be truncated into a misleading negative.
    """
    runaways = []
    for i, p in enumerate(pairs):
        rc = _total_chars(p["rejected"])
        if rc > 20_000:
            runaways.append((i, rc))
    assert not runaways, (
        f"{len(runaways)} runaway rejected trajectories (>20K chars): "
        + ", ".join(f"pair {i} ({c} chars)" for i, c in runaways[:10])
    )


def test_prompt_not_unreasonably_long(pairs: list[dict[str, Any]]) -> None:
    """Prompt over 16K chars likely exceeds max_prompt_length after tokenization."""
    long_prompts = [
        (i, _total_chars(p["prompt"]))
        for i, p in enumerate(pairs)
        if _total_chars(p["prompt"]) > 16_000
    ]
    assert not long_prompts, (
        f"{len(long_prompts)} prompts exceed 16K chars: "
        + ", ".join(f"pair {i} ({c} chars)" for i, c in long_prompts[:10])
    )


def test_chosen_not_trivially_short(pairs: list[dict[str, Any]]) -> None:
    """A chosen response under 10 chars is likely a grader/extraction error.

    It is not a real preference.
    """
    trivial = [
        (i, _total_chars(p["chosen"]))
        for i, p in enumerate(pairs)
        if _total_chars(p["chosen"]) < 10
    ]
    assert not trivial, f"{len(trivial)} chosen responses under 10 chars: " + ", ".join(
        f"pair {i} ({c} chars)" for i, c in trivial[:10]
    )


# ── token-length checks (require --tokenizer) ──────────────────────


def _tokenize_chat(tokenizer: Any, msgs: list[dict[str, Any]]) -> Any:
    return tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=False
    )


def test_token_lengths_within_budget(
    pairs: list[dict[str, Any]], tokenizer: Any
) -> None:
    """The longest (prompt + chosen/rejected) must fit within max_length.

    Pairs that exceed max_length get silently truncated by DPOTrainer, which
    can turn a sane rejected trajectory into a misleading partial negative.
    """
    over = []
    for i, p in enumerate(pairs):
        # Unused, but deleting it would skip a tokenizer call that can raise.
        prompt_toks = len(_tokenize_chat(tokenizer, p["prompt"]))  # noqa: F841
        chosen_toks = len(_tokenize_chat(tokenizer, p["prompt"] + p["chosen"]))
        rejected_toks = len(_tokenize_chat(tokenizer, p["prompt"] + p["rejected"]))
        worst = max(chosen_toks, rejected_toks)
        if worst > DEFAULT_MAX_LENGTH:
            over.append((i, worst))
    if over:
        over.sort(key=lambda x: -x[1])
        pytest.fail(
            f"{len(over)}/{len(pairs)} pairs exceed max_length={DEFAULT_MAX_LENGTH}: "
            + ", ".join(f"pair {i} ({t} toks)" for i, t in over[:10])
        )


def test_prompt_tokens_within_max_prompt_length(
    pairs: list[dict[str, Any]], tokenizer: Any
) -> None:
    over = []
    for i, p in enumerate(pairs):
        prompt_toks = len(_tokenize_chat(tokenizer, p["prompt"]))
        if prompt_toks > DEFAULT_MAX_PROMPT_LENGTH:
            over.append((i, prompt_toks))
    if over:
        over.sort(key=lambda x: -x[1])
        pytest.fail(
            f"{len(over)}/{len(pairs)} prompts exceed "
            f"max_prompt_length={DEFAULT_MAX_PROMPT_LENGTH}: "
            + ", ".join(f"pair {i} ({t} toks)" for i, t in over[:10])
        )


def test_no_degenerate_token_ratio(pairs: list[dict[str, Any]], tokenizer: Any) -> None:
    """Flag pairs where chosen is >5x longer than rejected (or vice versa).

    Extreme length asymmetry teaches length preference rather than content preference.
    """
    skewed = []
    for i, p in enumerate(pairs):
        c = len(_tokenize_chat(tokenizer, p["chosen"]))
        r = len(_tokenize_chat(tokenizer, p["rejected"]))
        if c == 0 or r == 0:
            skewed.append((i, c, r, float("inf")))
            continue
        ratio = max(c, r) / min(c, r)
        if ratio > 5.0:
            skewed.append((i, c, r, ratio))
    if skewed:
        pytest.fail(
            f"{len(skewed)} pairs with >5x token length ratio: "
            + ", ".join(
                f"pair {i} (chosen={c}, rejected={r}, ratio={rt:.1f}x)"
                for i, c, r, rt in skewed[:10]
            )
        )
