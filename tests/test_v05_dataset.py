from model_lab.data.build_v05_dataset import combine

S = [{"source": "swap", "task_id": f"s{i}"} for i in range(4)]
E = [{"source": "engagement", "task_id": f"e{i}"} for i in range(9)]


def test_cap_engagement_at_ratio():
    combined, audit = combine(S, E, cap_ratio=1.0)
    assert audit["swap"] == 4 and audit["engagement"] == 4
    assert audit["engagement_dropped_by_cap"] == 5


def test_interleave_round_robin():
    combined, _ = combine(S, E, cap_ratio=1.0)
    assert [p["source"] for p in combined[:4]] == ["swap", "engagement"] * 2


def test_no_cap_when_engagement_small():
    combined, audit = combine(S, E[:2], cap_ratio=1.0)
    assert audit["engagement"] == 2 and audit["engagement_dropped_by_cap"] == 0
    assert len(combined) == 6


def test_deterministic():
    a, _ = combine(S, E, cap_ratio=1.0)
    b, _ = combine(S, E, cap_ratio=1.0)
    assert a == b
