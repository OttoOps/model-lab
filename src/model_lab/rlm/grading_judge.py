"""LLM-judge for free-form (realism-set) answers, where the exact-phrase grader does not
apply. The judge model is the same local gemma-4-26B served by LM Studio; the LM call is
injected so the prompt logic stays unit-testable offline."""

import re
from collections.abc import Callable

JUDGE_INSTRUCTIONS = (
    "You grade whether a CANDIDATE answer is factually equivalent to a REFERENCE "
    "answer for a billing question. Ignore wording/format. Reply exactly 'VERDICT: "
    "YES' or 'VERDICT: NO'."
)


def build_judge_prompt(question: str, reference: str, answer: str) -> str:
    return (
        f"{JUDGE_INSTRUCTIONS}\n\nQUESTION: {question}\nREFERENCE: {reference}\n"
        f"CANDIDATE: {answer}\n\nVERDICT:"
    )


def parse_verdict(text: str) -> bool | None:
    # Take the LAST verdict, not the first: the instruction text itself contains the
    # literal "VERDICT: YES"/"VERDICT: NO" examples, so a model that echoes its
    # instructions before answering would otherwise match the echoed example. The real
    # verdict comes last.
    matches: list[str] = re.findall(r"verdict:\s*(yes|no)", (text or "").lower())
    if not matches:
        return None
    return matches[-1] == "yes"


def judge(
    question: str,
    reference: str,
    answer: str,
    complete_fn: Callable[[str], str],
) -> bool | None:
    """complete_fn(prompt:str)->str is any callable hitting the judge model."""
    return parse_verdict(complete_fn(build_judge_prompt(question, reference, answer)))
