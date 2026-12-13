from model_lab.data.build_v05_sft_blend import is_hard_positive, is_id_fidelity, mix


def test_is_hard_positive() -> None:
    r = {
        "prompt": "REPL output: a REPL output: b REPL output: c",
        "completion": "x",
    }
    assert is_hard_positive(r)
    assert not is_hard_positive({"prompt": "REPL output: a", "completion": "x"})


def test_is_id_fidelity() -> None:
    r = {"prompt": "doc '030.2' says", "completion": "cited [030.2]"}
    assert is_id_fidelity(r)
    assert not is_id_fidelity({"prompt": "doc '030.2'", "completion": "cited [100.1]"})


def test_mix_ratio_and_hard_positive_duplication() -> None:
    new = [{"prompt": f"n{i}", "completion": "c"} for i in range(100)]
    hard = {
        "prompt": "REPL output: 1 REPL output: 2 REPL output: 3",
        "completion": "c [1]",
    }
    anchor = [hard] + [
        {"prompt": f"a{i} '030.2'", "completion": "[030.2]"} for i in range(400)
    ]
    blend = mix(new, anchor, replay_frac=0.45, seed=1)
    n_replay = len(blend) - len(new)
    assert abs(n_replay / len(blend) - 0.45) < 0.05
    assert sum(1 for r in blend if r is hard or r == hard) == 2
