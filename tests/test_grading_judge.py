import model_lab.rlm.grading_judge as gj


def test_build_judge_prompt_contains_all_parts() -> None:
    p = gj.build_judge_prompt(
        question="What is the limit?", reference="90 days", answer="ninety days"
    )
    assert "90 days" in p and "ninety days" in p and "What is the limit?" in p


def test_parse_verdict_reads_yes_no() -> None:
    assert gj.parse_verdict("VERDICT: YES, equivalent") is True
    assert gj.parse_verdict("verdict: no") is False
    assert gj.parse_verdict("unclear") is None


def test_parse_verdict_ignores_echoed_instruction() -> None:
    # model echoes the instruction (which contains both example verdicts) then gives
    # its real one
    echoed = gj.JUDGE_INSTRUCTIONS + "\nLooking at the answer... VERDICT: NO"
    assert gj.parse_verdict(echoed) is False
    echoed_yes = gj.JUDGE_INSTRUCTIONS + "\nThese match. VERDICT: YES"
    assert gj.parse_verdict(echoed_yes) is True


def test_judge_uses_injected_completion() -> None:
    calls: list[str] = []

    def fake(prompt: str) -> str:
        calls.append(prompt)
        return "VERDICT: YES"

    assert gj.judge("q", "90 days", "ninety days", fake) is True
    assert len(calls) == 1 and "90 days" in calls[0]
