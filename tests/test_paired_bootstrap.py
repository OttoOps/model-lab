"""The bootstrap must resample ASKS, not rows, and must not manufacture significance."""

from typing import Any

from model_lab.eval.paired_bootstrap import bootstrap_diff, per_ask_rates


def _ask(
    i: int,
    covered: bool = True,
    gold: tuple[str, ...] = ("001",),
    expected: str = "7 days",
) -> dict[str, Any]:
    return {
        "question": f"q{i} " + "x" * 60,
        "gold_ids": list(gold),
        "covered": covered,
        "expected_answer": expected,
    }


def _artifact(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"rows": [{"question": r.get("q", "")[:60], "raw": r} for r in rows]}


def test_reps_are_averaged_within_an_ask_not_counted_as_independent() -> None:
    asks = [_ask(0), _ask(1)]
    # ask0: 2 of 3 reps cite gold. ask1: 0 of 3.
    art = _artifact(
        [
            {"citations": ["001"], "answer": "7 days"},
            {"citations": ["001"], "answer": "7 days"},
            {"citations": ["009"], "answer": "9 days"},
            {"citations": ["009"], "answer": "9 days"},
            {"citations": ["009"], "answer": "9 days"},
            {"citations": ["009"], "answer": "9 days"},
        ]
    )
    r = per_ask_rates(art, asks)
    assert r["gold_recall"] == {0: 2 / 3, 1: 0.0}


def test_chunk_part_citations_map_back_to_the_parent_doc() -> None:
    asks = [_ask(0, gold=("002",))]
    art = _artifact([{"citations": ["002.1"], "answer": "7"}] * 3)
    assert per_ask_rates(art, asks)["gold_recall"] == {0: 1.0}


def test_uncovered_asks_are_excluded() -> None:
    asks = [_ask(0), _ask(1, covered=False)]
    art = _artifact([{"citations": ["001"], "answer": "7 days"}] * 6)
    assert set(per_ask_rates(art, asks)["gold_recall"]) == {0}


def test_unscorable_expected_answer_is_dropped_from_answer_match_not_zeroed() -> None:
    # "Survey" has no salient token: the heuristic cannot judge it either way.
    asks = [_ask(0, expected="Survey")]
    art = _artifact([{"citations": ["001"], "answer": "Survey"}] * 3)
    r = per_ask_rates(art, asks)
    assert r["answer_match"] == {}, "unscorable ask must not be scored False"
    assert r["gold_recall"] == {0: 1.0}, "but it still counts for citation metrics"


def test_identical_arms_give_zero_diff_and_a_ci_straddling_zero() -> None:
    a = {i: 0.5 for i in range(40)}
    out = bootstrap_diff(a, dict(a), resamples=2000, seed=0)
    assert out["diff"] == 0.0
    assert out["ci95"] == [0.0, 0.0]
    assert not out["significant"]


def test_a_uniformly_better_arm_is_significant() -> None:
    a = {i: 1.0 for i in range(40)}
    b = {i: 0.0 for i in range(40)}
    out = bootstrap_diff(a, b, resamples=2000, seed=0)
    assert out["diff"] == 100.0
    assert out["ci95"][0] > 0 and out["significant"]


def test_clustering_widens_the_ci_it_does_not_narrow_it() -> None:
    """v2 asks each fact twice (verbatim + paraphrase).

    Those two are correlated, so treating them as independent observations
    doubles the apparent n and shrinks the CI on data that carries no extra
    information. Clustering must give back the WIDER, honest interval."""
    # 20 facts, each contributing 2 perfectly-correlated asks (40 asks, but only 20
    # facts).
    a, b, clusters = {}, {}, {}
    for f in range(20):
        val = 1.0 if f % 2 else 0.0  # half favour A, half favour B: a true wash
        for k in range(2):
            i = f * 2 + k
            a[i], b[i] = val, 1.0 - val
            clusters[i] = f"fact{f}"

    naive = bootstrap_diff(a, b, resamples=4000, seed=0)  # asks as independent
    clustered = bootstrap_diff(a, b, resamples=4000, seed=0, clusters=clusters)

    assert naive["n_asks"] == 40 and clustered["n_clusters"] == 20
    naive_w = naive["ci95"][1] - naive["ci95"][0]
    clust_w = clustered["ci95"][1] - clustered["ci95"][0]
    assert clust_w > naive_w, (
        f"clustering must not manufacture confidence: naive width {naive_w}, "
        f"clustered {clust_w}"
    )
    assert not clustered["significant"]


def test_a_noisy_wash_is_not_significant() -> None:
    # Half the asks favor A, half favor B, by the same margin: a true zero effect.
    a = {i: (1.0 if i % 2 else 0.0) for i in range(40)}
    b = {i: (0.0 if i % 2 else 1.0) for i in range(40)}
    out = bootstrap_diff(a, b, resamples=2000, seed=0)
    assert not out["significant"], f"manufactured significance from a wash: {out}"
    assert out["ci95"][0] < 0 < out["ci95"][1]
