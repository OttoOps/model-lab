from typing import Any

from model_lab.data.engagement_turns import (
    final_assistant_turn,
    first_engaged_turn,
    is_no_engagement,
)


def A(c: str) -> dict[str, Any]:
    return {"role": "assistant", "content": c}


def R(c: str) -> dict[str, Any]:
    return {"role": "user", "content": "[REPL Output]:\n" + c}


def U(c: str) -> dict[str, Any]:
    return {"role": "user", "content": c}


def test_first_engaged_turn_picks_turn_before_repl_output() -> None:
    flow = [A("find('104')"), R("| 104 | X |"), A("The answer is X [Doc 104]")]
    assert first_engaged_turn(flow) == flow[0]


def test_first_engaged_turn_none_when_no_repl() -> None:
    assert first_engaged_turn([A("The answer is X")]) is None


def test_is_no_engagement_true_only_with_zero_repl_turns() -> None:
    assert is_no_engagement([U("q"), A("It is X.")])
    assert not is_no_engagement([U("q"), A("find()"), R("row"), A("X")])


def test_final_assistant_turn() -> None:
    flow = [A("find('104')"), R("| 104 | X |"), A("done")]
    assert final_assistant_turn(flow) == flow[2]
    assert final_assistant_turn([R("x")]) is None
