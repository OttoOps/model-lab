from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist

RUSHING_REASONING_CHARS = 2000


@dataclass(frozen=True)
class Observation:
    item: str
    score: float
    cluster: str | None = None

    @property
    def group(self) -> str:
        return self.cluster if self.cluster is not None else self.item


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float
    n: int
    clusters: int

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        z = NormalDist().inv_cdf(0.5 + level / 2)
        return self.mean - z * self.se, self.mean + z * self.se


def pass_at_k(n: int, c: int, k: int) -> float:
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c} n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k} n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def item_counts(obs: Iterable[Observation]) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for o in obs:
        if o.score not in (0.0, 1.0):
            raise ValueError(f"pass@k needs binary scores, item {o.item} has {o.score}")
        out[o.item][0] += 1
        out[o.item][1] += int(o.score)
    return {k: (v[0], v[1]) for k, v in out.items()}


def mean_pass_at_k(obs: Iterable[Observation], k: int) -> Estimate:
    counts = item_counts(obs)
    if not counts:
        raise ValueError("no observations")
    values = [Observation(i, pass_at_k(n, c, k)) for i, (n, c) in counts.items()]
    return clustered_mean(values)


def clustered_mean(obs: Sequence[Observation]) -> Estimate:
    n = len(obs)
    if n == 0:
        raise ValueError("no observations")
    mean = sum(o.score for o in obs) / n
    resid: dict[str, float] = defaultdict(float)
    for o in obs:
        resid[o.group] += o.score - mean
    g = len(resid)
    if g < 2:
        return Estimate(mean, math.nan, n, g)
    var = g / (g - 1) * sum(r * r for r in resid.values()) / (n * n)
    return Estimate(mean, math.sqrt(var), n, g)


def item_means(obs: Iterable[Observation]) -> dict[str, float]:
    sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for o in obs:
        sums[o.item][0] += o.score
        sums[o.item][1] += 1
    return {k: s / c for k, (s, c) in sums.items()}


def paired_difference(
    baseline: Sequence[Observation], candidate: Sequence[Observation]
) -> Estimate:
    base = item_means(baseline)
    cand = item_means(candidate)
    if set(base) != set(cand):
        missing = sorted(set(base) ^ set(cand))
        raise ValueError(f"unpaired items: {missing[:5]}")
    clusters = {o.item: o.group for o in [*baseline, *candidate]}
    diffs = [Observation(i, cand[i] - base[i], clusters[i]) for i in sorted(base)]
    return clustered_mean(diffs)


@dataclass(frozen=True)
class Flips:
    constructive: float
    destructive: float
    items: int

    @property
    def net(self) -> float:
        return self.constructive - self.destructive


def flips(baseline: Sequence[Observation], candidate: Sequence[Observation]) -> Flips:
    base = item_means(baseline)
    cand = item_means(candidate)
    if set(base) != set(cand):
        raise ValueError("flips need the same items in both runs")
    up = sum((1 - base[i]) * cand[i] for i in base)
    down = sum(base[i] * (1 - cand[i]) for i in base)
    return Flips(up, down, len(base))


@dataclass(frozen=True)
class Variance:
    between: float
    within: float
    k: float
    items: int

    def item_mean_variance(self, k: int | None = None) -> float:
        return self.between + self.within / (k if k is not None else self.k)


def variance_components(obs: Iterable[Observation]) -> Variance:
    per: dict[str, list[float]] = defaultdict(list)
    for o in obs:
        per[o.item].append(o.score)
    if len(per) < 2:
        raise ValueError("need at least two items")
    ks = [len(v) for v in per.values()]
    k_mean = sum(ks) / len(ks)
    within_terms = [
        sum((x - sum(v) / len(v)) ** 2 for x in v) / (len(v) - 1)
        for v in per.values()
        if len(v) > 1
    ]
    within = sum(within_terms) / len(within_terms) if within_terms else 0.0
    means = [sum(v) / len(v) for v in per.values()]
    grand = sum(means) / len(means)
    total = sum((m - grand) ** 2 for m in means) / (len(means) - 1)
    harmonic_k = len(ks) / sum(1 / k for k in ks)
    between = max(total - within / harmonic_k, 0.0)
    return Variance(between, within, k_mean, len(per))


def _z(alpha: float, power: float) -> float:
    nd = NormalDist()
    return nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)


def required_items(
    delta: float,
    var: Variance,
    k: int,
    alpha: float = 0.05,
    power: float = 0.8,
    correlation: float = 0.0,
) -> int:
    if delta <= 0:
        raise ValueError("delta must be positive")
    per_item = 2 * var.item_mean_variance(k) - 2 * correlation * var.between
    if per_item <= 0:
        return 1
    return max(1, math.ceil(_z(alpha, power) ** 2 * per_item / delta**2))


def minimum_detectable_effect(
    n_items: int,
    var: Variance,
    k: int,
    alpha: float = 0.05,
    power: float = 0.8,
    correlation: float = 0.0,
) -> float:
    if n_items < 1:
        raise ValueError("n_items must be positive")
    per_item = 2 * var.item_mean_variance(k) - 2 * correlation * var.between
    return _z(alpha, power) * math.sqrt(max(per_item, 0.0) / n_items)


@dataclass(frozen=True)
class Generation:
    reasoning_chars: int
    completion_tokens: int
    wall_s: float
    finish_reason: str | None = None
    max_tokens: int | None = None

    @property
    def exhausted(self) -> bool:
        capped = (
            self.max_tokens is not None and self.completion_tokens >= self.max_tokens
        )
        return self.finish_reason == "length" or capped


@dataclass(frozen=True)
class Efficiency:
    generations: int
    rushing_rate: float
    exhaustion_rate: float
    tokens_per_solve: float
    wall_s_per_solve: float
    solved: float


def efficiency(
    gens: Sequence[Generation],
    solved: float,
    rushing_chars: int = RUSHING_REASONING_CHARS,
) -> Efficiency:
    n = len(gens)
    if n == 0:
        raise ValueError("no generations")
    tokens = sum(g.completion_tokens for g in gens)
    wall = sum(g.wall_s for g in gens)
    return Efficiency(
        generations=n,
        rushing_rate=sum(g.reasoning_chars < rushing_chars for g in gens) / n,
        exhaustion_rate=sum(g.exhausted for g in gens) / n,
        tokens_per_solve=tokens / solved if solved > 0 else math.inf,
        wall_s_per_solve=wall / solved if solved > 0 else math.inf,
        solved=solved,
    )


def summarize(
    obs: Sequence[Observation], gens: Sequence[Generation], k_values: Iterable[int]
) -> dict[str, object]:
    mean = clustered_mean(obs)
    out: dict[str, object] = {
        "items": len(item_means(obs)),
        "observations": len(obs),
        "mean": mean.mean,
        "se": mean.se,
        "ci95": list(mean.ci()),
    }
    if all(o.score in (0.0, 1.0) for o in obs):
        min_n = min(n for n, _ in item_counts(obs).values())
        out["pass_at_k"] = {
            str(k): mean_pass_at_k(obs, k).mean for k in k_values if k <= min_n
        }
    if gens:
        solved = sum(o.score for o in obs)
        out["efficiency"] = efficiency(gens, solved).__dict__
    return out


def flips_table(
    baseline: Mapping[str, Sequence[Observation]],
    candidate: Mapping[str, Sequence[Observation]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for suite in sorted(baseline.keys() & candidate.keys()):
        f = flips(baseline[suite], candidate[suite])
        d = paired_difference(baseline[suite], candidate[suite])
        out[suite] = {
            "constructive": f.constructive,
            "destructive": f.destructive,
            "net": f.net,
            "items": f.items,
            "delta": d.mean,
            "delta_se": d.se,
        }
    return out
