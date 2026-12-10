from __future__ import annotations

import math
import random
from itertools import combinations

import pytest

from model_lab.weights_lab.tier1.stats import (
    Generation,
    Observation,
    Variance,
    clustered_mean,
    efficiency,
    flips,
    flips_table,
    mean_pass_at_k,
    minimum_detectable_effect,
    paired_difference,
    pass_at_k,
    required_items,
    summarize,
    variance_components,
)


def brute_pass_at_k(n: int, c: int, k: int) -> float:
    samples = [1] * c + [0] * (n - c)
    subsets = list(combinations(range(n), k))
    return sum(any(samples[i] for i in s) for s in subsets) / len(subsets)


@pytest.mark.parametrize("n", [1, 2, 4, 7])
def test_pass_at_k_matches_enumeration(n: int) -> None:
    for c in range(n + 1):
        for k in range(1, n + 1):
            assert pass_at_k(n, c, k) == pytest.approx(brute_pass_at_k(n, c, k))


def test_pass_at_1_is_the_mean() -> None:
    assert pass_at_k(16, 5, 1) == pytest.approx(5 / 16)


def test_pass_at_k_rejects_bad_counts() -> None:
    with pytest.raises(ValueError):
        pass_at_k(4, 5, 1)
    with pytest.raises(ValueError):
        pass_at_k(4, 2, 5)
    with pytest.raises(ValueError):
        pass_at_k(4, 2, 0)


def test_mean_pass_at_k_averages_items() -> None:
    obs = [Observation("a", s) for s in (1, 0, 0, 0)] + [
        Observation("b", s) for s in (1, 1, 1, 1)
    ]
    assert mean_pass_at_k(obs, 1).mean == pytest.approx((0.25 + 1) / 2)
    assert mean_pass_at_k(obs, 2).mean == pytest.approx((0.5 + 1) / 2)


def test_mean_pass_at_k_needs_binary_scores() -> None:
    with pytest.raises(ValueError):
        mean_pass_at_k([Observation("a", 0.5)], 1)


def test_clustered_se_with_singleton_clusters_is_hc1() -> None:
    xs = [1.0, 0.0, 1.0, 1.0, 0.0]
    est = clustered_mean([Observation(str(i), x) for i, x in enumerate(xs)])
    n = len(xs)
    mean = sum(xs) / n
    hc1 = math.sqrt(n / (n - 1) * sum((x - mean) ** 2 for x in xs) / n**2)
    assert est.mean == pytest.approx(mean)
    assert est.se == pytest.approx(hc1)
    sample_sd = math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1))
    assert est.se == pytest.approx(sample_sd / math.sqrt(n))


def test_clustered_se_grows_with_within_cluster_correlation() -> None:
    rng = random.Random(0)
    obs = []
    for item in range(40):
        p = rng.random()
        for _ in range(8):
            obs.append(Observation(f"q{item}", float(rng.random() < p)))
    clustered = clustered_mean(obs)
    naive = clustered_mean([Observation(str(i), o.score) for i, o in enumerate(obs)])
    assert clustered.mean == pytest.approx(naive.mean)
    assert clustered.se > naive.se
    assert clustered.clusters == 40


def test_clustered_se_uses_explicit_cluster() -> None:
    obs = [
        Observation("a", 1.0, "doc1"),
        Observation("b", 1.0, "doc1"),
        Observation("c", 0.0, "doc2"),
        Observation("d", 0.0, "doc2"),
    ]
    est = clustered_mean(obs)
    assert est.clusters == 2
    assert est.se == pytest.approx(math.sqrt(2 * (1.0**2 + 1.0**2) / 16))


def test_clustered_se_single_cluster_is_nan() -> None:
    assert math.isnan(clustered_mean([Observation("a", 1.0)]).se)


def test_ci_is_symmetric() -> None:
    est = clustered_mean([Observation(str(i), float(i % 2)) for i in range(10)])
    lo, hi = est.ci()
    assert est.mean - lo == pytest.approx(hi - est.mean)
    assert hi - est.mean == pytest.approx(1.959964 * est.se, rel=1e-5)


def test_flips_count_exactly_at_k1() -> None:
    base = [Observation(i, s) for i, s in zip("abcd", (1, 1, 0, 0), strict=True)]
    cand = [Observation(i, s) for i, s in zip("abcd", (1, 0, 1, 1), strict=True)]
    f = flips(base, cand)
    assert (f.constructive, f.destructive, f.net, f.items) == (2, 1, 1, 4)


def test_flips_expected_at_k_above_one() -> None:
    base = [Observation("a", s) for s in (1, 0, 0, 0)]
    cand = [Observation("a", s) for s in (1, 1, 1, 0)]
    f = flips(base, cand)
    assert f.constructive == pytest.approx(0.75 * 0.75)
    assert f.destructive == pytest.approx(0.25 * 0.25)


def test_flips_need_same_items() -> None:
    with pytest.raises(ValueError):
        flips([Observation("a", 1)], [Observation("b", 1)])


def test_paired_difference_and_table() -> None:
    base = [Observation(i, s) for i, s in zip("abcd", (1, 1, 0, 0), strict=True)]
    cand = [Observation(i, s) for i, s in zip("abcd", (1, 1, 1, 0), strict=True)]
    d = paired_difference(base, cand)
    assert d.mean == pytest.approx(0.25)
    table = flips_table({"gpqa": base}, {"gpqa": cand, "other": cand})
    assert list(table) == ["gpqa"]
    assert table["gpqa"]["constructive"] == 1
    assert table["gpqa"]["delta"] == pytest.approx(0.25)


def test_variance_components_recover_simulation() -> None:
    rng = random.Random(1)
    k = 8
    obs = []
    ps = [rng.betavariate(2, 2) for _ in range(2000)]
    for i, p in enumerate(ps):
        for _ in range(k):
            obs.append(Observation(str(i), float(rng.random() < p)))
    v = variance_components(obs)
    mean_p = sum(ps) / len(ps)
    between = sum((p - mean_p) ** 2 for p in ps) / (len(ps) - 1)
    within = sum(p * (1 - p) for p in ps) / len(ps)
    assert v.between == pytest.approx(between, rel=0.1)
    assert v.within == pytest.approx(within, rel=0.05)
    assert v.k == k


def test_required_items_matches_closed_form() -> None:
    v = Variance(between=0.1, within=0.15, k=4, items=100)
    n = required_items(0.05, v, k=4)
    per_item = 2 * (0.1 + 0.15 / 4)
    z = 1.959964 + 0.841621
    assert n == math.ceil(z**2 * per_item / 0.05**2)
    assert required_items(0.05, v, k=16) < n
    assert required_items(0.05, v, k=4, correlation=0.5) < n


def test_mde_inverts_required_items() -> None:
    v = Variance(between=0.12, within=0.2, k=4, items=50)
    n = required_items(0.08, v, k=4)
    assert minimum_detectable_effect(n, v, k=4) <= 0.08
    assert minimum_detectable_effect(n - 1, v, k=4) > 0.08


def test_lcb_hard_16_resolution_matches_issue() -> None:
    sd = 0.38
    v = Variance(between=sd**2, within=0.0, k=1, items=16)
    mde = minimum_detectable_effect(16, v, k=1, correlation=0.5)
    assert 0.23 <= mde <= 0.31


def test_efficiency_rates() -> None:
    gens = [
        Generation(reasoning_chars=1500, completion_tokens=900, wall_s=10),
        Generation(50_000, 255_000, 900, finish_reason="length"),
        Generation(8000, 4000, 50, finish_reason="stop", max_tokens=300_000),
        Generation(reasoning_chars=1999, completion_tokens=1000, wall_s=40),
    ]
    e = efficiency(gens, solved=2)
    assert e.rushing_rate == 0.5
    assert e.exhaustion_rate == 0.25
    assert Generation(
        10, 20_000, 1.0, finish_reason="stop", max_tokens=20_000
    ).exhausted
    assert e.tokens_per_solve == pytest.approx((900 + 255_000 + 4000 + 1000) / 2)
    assert e.wall_s_per_solve == pytest.approx(500)
    assert math.isinf(efficiency(gens, solved=0).tokens_per_solve)


def test_summarize_reports_pass_at_k_up_to_min_samples() -> None:
    obs = [Observation("a", s) for s in (1, 0)] + [Observation("b", s) for s in (1, 1)]
    out = summarize(obs, [Generation(3000, 10, 1.0)] * 4, k_values=(1, 2, 4))
    assert out["mean"] == pytest.approx(0.75)
    assert out["pass_at_k"] == {"1": pytest.approx(0.75), "2": pytest.approx(1.0)}
    assert "efficiency" in out


def test_summarize_skips_pass_at_k_for_fractional_scores() -> None:
    out = summarize([Observation("a", 0.5), Observation("b", 0.25)], [], (1,))
    assert "pass_at_k" not in out
    assert "efficiency" not in out
