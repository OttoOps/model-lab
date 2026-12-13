from model_lab.eval.check_teacher_format import scan_text


def test_clean_repl_output_passes() -> None:
    text = '{"role": "assistant", "content": "```repl\\nprint(1)\\n```"}'
    assert scan_text(text) == []


def test_tool_call_marker_fails() -> None:
    assert any("tool_call" in v for v in scan_text("x <tool_call> y"))
    assert any("tool_call" in v for v in scan_text("x <|tool_call> y"))


def test_think_marker_fails() -> None:
    assert any("think" in v for v in scan_text("a <think>plan</think> b"))


def test_qwen_template_marker_fails() -> None:
    assert any("im_start" in v for v in scan_text("<|im_start|>assistant"))


def test_missing_repl_fence_fails() -> None:
    assert any("repl" in v for v in scan_text('{"content": "hello"}'))
