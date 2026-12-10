from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class Estimate:
    mean: float
    se: float
    n: int
    clusters: int

    def as_dict(self) -> dict[str, float | int]:
        return {
            "mean": self.mean,
            "se": self.se,
            "n": self.n,
            "clusters": self.clusters,
        }


def token_margin(
    target: npt.ArrayLike,
    logp: npt.ArrayLike,
    top1: npt.ArrayLike,
    logp_top1: npt.ArrayLike,
    logp_top2: npt.ArrayLike,
) -> FloatArray:
    """log p(target) minus the best log-prob among the other tokens."""
    t = np.asarray(target)
    best_other = np.where(t == np.asarray(top1), logp_top2, logp_top1)
    return np.asarray(logp, dtype=np.float64) - np.asarray(best_other, dtype=np.float64)


def watch_margin(
    logp_watch: npt.ArrayLike,
    watch_id: int,
    top1: npt.ArrayLike,
    logp_top1: npt.ArrayLike,
    logp_top2: npt.ArrayLike,
) -> FloatArray:
    """log p(watch) minus the best log-prob among the other tokens."""
    best_other = np.where(np.asarray(top1) == watch_id, logp_top2, logp_top1)
    return np.asarray(logp_watch, dtype=np.float64) - np.asarray(
        best_other, dtype=np.float64
    )


def log_survival(logp_stop: npt.ArrayLike) -> float:
    """log P(no stop token is sampled at any of these positions)."""
    lp = np.asarray(logp_stop, dtype=np.float64)
    return float(np.sum(np.log1p(-np.exp(np.minimum(lp, -1e-12)))))


def clustered_mean(values: npt.ArrayLike, clusters: npt.ArrayLike) -> Estimate:
    """Mean with a cluster-robust (CR1) standard error.

    Var = G/(G-1) * sum_g (sum_{i in g} (v_i - mean))^2 / N^2, which reduces to
    s^2/N when every cluster holds one value.
    """
    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(clusters)
    if v.shape != c.shape or v.ndim != 1:
        raise ValueError("values and clusters must be 1-D and the same length")
    n = int(v.size)
    if n == 0:
        return Estimate(math.nan, math.nan, 0, 0)
    mean = float(v.mean())
    _, inverse = np.unique(c, return_inverse=True)
    sums = np.bincount(inverse, weights=v - mean)
    g = int(sums.size)
    if g < 2:
        return Estimate(mean, math.nan, n, g)
    var = g / (g - 1) * float(np.sum(sums**2)) / n**2
    return Estimate(mean, math.sqrt(var), n, g)


def first_divergence(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


@dataclass(frozen=True)
class GreedyAgreement:
    prefix: Estimate
    exact: float
    tokens: int

    def as_dict(self) -> dict[str, object]:
        return {
            "prefix_agreement": self.prefix.as_dict(),
            "exact_rate": self.exact,
            "tokens": self.tokens,
        }


def greedy_agreement(
    stock: Sequence[Sequence[int]], candidate: Sequence[Sequence[int]]
) -> GreedyAgreement:
    """Share of each greedy continuation that matches stock before the first
    differing token, and the share of continuations that match in full."""
    if len(stock) != len(candidate):
        raise ValueError("stock and candidate hold different prompt counts")
    if not stock:
        return GreedyAgreement(Estimate(math.nan, math.nan, 0, 0), math.nan, 0)
    n_tok = len(stock[0])
    if any(len(s) != n_tok for s in stock) or any(len(c) != n_tok for c in candidate):
        raise ValueError("continuations differ in length")
    frac = np.array(
        [first_divergence(s, c) / n_tok for s, c in zip(stock, candidate, strict=True)]
    )
    est = clustered_mean(frac, np.arange(frac.size))
    return GreedyAgreement(est, float(np.mean(frac == 1.0)), n_tok)


def percentiles(values: npt.ArrayLike, qs: Sequence[float]) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {f"p{q:g}": math.nan for q in qs}
    return {f"p{q:g}": float(np.percentile(v, q)) for q in qs}


def contrast(pass_values: Sequence[float], fail_values: Sequence[float]) -> float:
    """Mean over PASS traces minus mean over FAIL traces."""
    if not pass_values or not fail_values:
        return math.nan
    return float(np.mean(pass_values) - np.mean(fail_values))
