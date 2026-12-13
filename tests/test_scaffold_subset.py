"""Pilot subset builder: deterministic, stratified, pin-aware."""

from typing import Any

import pytest

from model_lab.scaffold_loop.build_pilot_subset import build_split, build_subset


def _asks() -> list[dict[str, Any]]:
    cov = [{"question": f"covered q{i:02d}", "covered": True} for i in range(40)]
    unc = [{"question": f"uncovered q{i:02d}", "covered": False} for i in range(10)]
    return cov + unc


def test_deterministic_and_stratified() -> None:
    a = build_subset(_asks(), 10, 5, seed=42, pins=[])
    b = build_subset(_asks(), 10, 5, seed=42, pins=[])
    assert a == b
    assert sum(1 for x in a if x["covered"]) == 10
    assert sum(1 for x in a if not x["covered"]) == 5
    assert build_subset(_asks(), 10, 5, seed=43, pins=[]) != a


def test_pins_force_inclusion_within_quota() -> None:
    out = build_subset(_asks(), 10, 5, seed=42, pins=["covered q39", "uncovered q09"])
    qs = [x["question"] for x in out]
    assert "covered q39" in qs and "uncovered q09" in qs
    assert len(out) == 15


def test_overdraw_fails_loudly() -> None:
    with pytest.raises(SystemExit):
        build_subset(_asks(), 41, 5, seed=42, pins=[])


def test_split_disjoint_stratified_deterministic() -> None:
    asks = _asks()
    train1, hold1 = build_split(asks, 20, 5, 7, 4, seed=42, pins=[])
    train2, hold2 = build_split(asks, 20, 5, 7, 4, seed=42, pins=[])
    assert train1 == train2 and hold1 == hold2
    tq = {a["question"] for a in train1}
    hq = {a["question"] for a in hold1}
    assert not tq & hq
    assert sum(a["covered"] for a in train1) == 20 and len(train1) == 25
    assert sum(a["covered"] for a in hold1) == 7 and len(hold1) == 11


def test_split_overdraw_fails_loudly() -> None:
    with pytest.raises(SystemExit):
        build_split(_asks(), 20, 5, 7, 6, seed=1, pins=[])  # uncovered pool exhausted
