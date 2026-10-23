"""Estimators of atomloss.results.stats against brute-force simulation of clustered data."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
import scipy.stats

from atomloss.results import (
    Z95,
    DecoderStats,
    PairStats,
    cluster_variance,
    effective_shots,
    mcnemar,
    paired_covariance,
    ratio,
    timeout_bounds,
    wilson_ci,
    wilson_interval,
)
from atomloss.results.stats import _binom_half_cdf

# Per-pattern failure probability q_i: a mixture of benign and bad loss patterns.
RATES = np.array([0.02, 0.3])
WEIGHTS = np.array([0.9, 0.1])
MEAN_Q = float(RATES @ WEIGHTS)


def true_var_of_mean(n: int, m: int) -> float:
    """Exact Var(p̂) for n patterns, k_i ~ Binomial(m, q_i): (Var(q) + E[q(1-q)]/m) / n."""
    var_q = float(RATES**2 @ WEIGHTS) - MEAN_Q**2
    within = float((RATES * (1 - RATES)) @ WEIGHTS)
    return (var_q + within / m) / n


def clustered_counts(rng: np.random.Generator, reps: int, n: int, m: int) -> np.ndarray:
    """int [reps, n] failures per pattern."""
    q = rng.choice(RATES, p=WEIGHTS, size=(reps, n))
    return rng.binomial(m, q)


def stats_from_counts(k: np.ndarray, m: int) -> DecoderStats:
    s = DecoderStats(m=m)
    s.add_chunk(k, np.zeros(k.size * m, dtype=np.uint8), 0.0)
    return s


@pytest.mark.parametrize("m", [1, 3, 10])
def test_cluster_variance_is_sample_variance_of_pattern_rates(m: int) -> None:
    rng = np.random.default_rng(1)
    k = clustered_counts(rng, 1, 257, m)[0]
    s = stats_from_counts(k, m)
    assert s.ler == k.sum() / (k.size * m)
    assert s.ler_var == pytest.approx(np.var(k / m, ddof=1) / k.size, rel=1e-12)
    assert s.ler_se == pytest.approx(math.sqrt(s.ler_var), rel=1e-15)


def test_m1_is_binomial_up_to_n_over_n_minus_1() -> None:
    n, e = 1000, 37
    p = e / n
    assert cluster_variance(n, 1, e, e) == pytest.approx(p * (1 - p) / n * n / (n - 1), rel=1e-14)


def test_small_and_degenerate_samples() -> None:
    assert math.isnan(cluster_variance(0, 1, 0, 0))
    # One pattern: s1² is not estimable; binomial fallback.
    assert cluster_variance(1, 4, 1, 1) == pytest.approx(0.25 * 0.75 / 4)
    assert cluster_variance(5, 2, 0, 0) == 0.0
    with pytest.raises(ValueError, match="inconsistent"):
        cluster_variance(4, 3, 6, 8)  # n Q < E²
    empty = DecoderStats(m=2)
    assert math.isnan(empty.ler) and math.isnan(empty.ler_var)
    assert empty.ci95 == (0.0, 1.0)


@pytest.mark.parametrize("m", [1, 3])
def test_variance_estimator_unbiased_by_simulation(m: int) -> None:
    """E[ler_var] = Var(p̂); adding the binomial term p̂(1−p̂)/(n m) double counts that noise."""
    reps, n = 4000, 200
    rng = np.random.default_rng(100 + m)
    k = clustered_counts(rng, reps, n, m)
    p_hat = k.sum(axis=1) / (n * m)
    ler_var = np.array([stats_from_counts(row, m).ler_var for row in k])
    truth = true_var_of_mean(n, m)
    assert ler_var.mean() == pytest.approx(truth, rel=0.03)
    assert p_hat.var(ddof=1) == pytest.approx(truth, rel=0.08)
    double_counted = ler_var + p_hat * (1 - p_hat) / (n * m)  # s1²/n + p(1-p)/(n m)
    assert double_counted.mean() > 1.5 * truth  # about 2x for m = 1, 1.8x here for m = 3


@pytest.mark.parametrize(
    ("m", "n", "scale"),
    [(1, 2000, 1.0), (3, 1000, 1.0), (1, 5000, 0.1)],  # last: ~25 errors per run
)
def test_wilson_coverage_by_monte_carlo(m: int, n: int, scale: float) -> None:
    reps = 2000
    rng = np.random.default_rng(7 * m + n)
    q = rng.choice(RATES * scale, p=WEIGHTS, size=(reps, n))
    k = rng.binomial(m, q)
    p_true = MEAN_Q * scale
    covered = 0
    for row in k:
        lo, hi = stats_from_counts(row, m).ci95
        covered += lo <= p_true <= hi
    assert covered / reps == pytest.approx(0.95, abs=0.03)


def test_wilson_interval_solves_score_equation() -> None:
    for p_hat, n in [(0.1, 50.0), (0.003, 12345.6), (0.5, 7.0), (0.97, 300.0)]:
        lo, hi = wilson_interval(p_hat, n)
        assert 0.0 < lo < p_hat < hi < 1.0
        for bound in (lo, hi):  # (p̂ - p)² = z² p (1 - p) / n
            assert (p_hat - bound) ** 2 == pytest.approx(Z95**2 * bound * (1 - bound) / n, rel=1e-9)


def test_wilson_ci_edge_cases() -> None:
    n = 1000
    lo, hi = wilson_ci(0, n, 0.0)
    assert lo == 0.0 and hi == pytest.approx(Z95**2 / (n + Z95**2))
    lo, hi = wilson_ci(n, n, 0.0)
    assert hi == 1.0 and lo == pytest.approx(n / (n + Z95**2))
    assert wilson_ci(0, 0, math.nan) == (0.0, 1.0)
    # n_eff from the variance: a larger variance gives a wider interval.
    narrow = wilson_ci(50, 1000, 0.05 * 0.95 / 1000)
    wide = wilson_ci(50, 1000, 0.05 * 0.95 / 250)
    assert wide[0] < narrow[0] < 0.05 < narrow[1] < wide[1]
    assert narrow == pytest.approx(wilson_interval(0.05, 1000.0))
    assert wide == pytest.approx(wilson_interval(0.05, 250.0))


def correlated_pair(
    rng: np.random.Generator, n: int, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Failures [m, n] of two decoders sharing the shots (common random numbers)."""
    q = rng.choice(RATES, p=WEIGHTS, size=n)
    u = rng.random((m, n))
    fa = u < q
    fb = (u < 0.7 * q) ^ (rng.random((m, n)) < 0.01)
    return fa, fb, fa.sum(axis=0), fb.sum(axis=0)


def stats_and_pair(
    fa: np.ndarray, fb: np.ndarray, m: int, n_a: int, n_b: int
) -> tuple[DecoderStats, DecoderStats, PairStats]:
    a = stats_from_counts(fa[:, :n_a].sum(axis=0), m)
    b = stats_from_counts(fb[:, :n_b].sum(axis=0), m)
    pair = PairStats()
    n_ab = min(n_a, n_b)
    pair.add_chunk(fa[:, :n_ab].ravel(), fb[:, :n_ab].ravel(), m)
    return a, b, pair


@pytest.mark.parametrize(("m", "n_a", "n_b"), [(1, 600, 600), (3, 400, 400), (3, 250, 400)])
def test_paired_covariance_and_ratio_by_simulation(m: int, n_a: int, n_b: int) -> None:
    reps = 2000
    rng = np.random.default_rng(11 * m + n_a)
    pa, pb, cov, se_paired, se_indep, log_r = [], [], [], [], [], []
    for _ in range(reps):
        fa, fb, _, _ = correlated_pair(rng, max(n_a, n_b), m)
        a, b, pair = stats_and_pair(fa, fb, m, n_a, n_b)
        pa.append(a.ler)
        pb.append(b.ler)
        cov.append(paired_covariance(a, b, pair))
        r = ratio(a, b, pair)
        se_paired.append(r.se_log)
        se_indep.append(ratio(a, b).se_log)
        log_r.append(math.log(r.value))
    empirical_cov = np.cov(pa, pb)[0, 1]
    assert np.mean(cov) == pytest.approx(empirical_cov, rel=0.1)
    empirical_sd = np.std(log_r, ddof=1)
    assert np.mean(se_paired) == pytest.approx(empirical_sd, rel=0.1)
    assert np.mean(se_indep) > 1.3 * empirical_sd  # ignoring the covariance overstates the SE


def test_paired_covariance_formula_equal_samples() -> None:
    rng = np.random.default_rng(3)
    m, n = 3, 50
    fa, fb, ka, kb = correlated_pair(rng, n, m)
    a, b, pair = stats_and_pair(fa, fb, m, n, n)
    expected = (np.dot(ka, kb) / m**2 - n * a.ler * b.ler) / (n - 1) / n
    assert paired_covariance(a, b, pair) == pytest.approx(expected, rel=1e-12)
    assert pair.sum_ka_kb == int(np.dot(ka, kb))
    with pytest.raises(ValueError, match="equal m"):
        paired_covariance(a, DecoderStats(m=1), pair)


def test_ratio_without_errors() -> None:
    a = DecoderStats(patterns=10, m=1, shots=10, errors=0, sum_sq=0)
    b = DecoderStats(patterns=10, m=1, shots=10, errors=2, sum_sq=2)
    r = ratio(a, b)
    assert r.value == 0.0 and r.se_log == math.inf and r.ci95 == (0.0, math.inf)
    assert ratio(b, a).value == math.inf
    assert math.isnan(ratio(a, a).value)


@pytest.mark.parametrize(
    ("b", "c"), [(0, 0), (0, 5), (5, 0), (7, 7), (3, 12), (40, 61), (2000, 2150), (1, 30000)]
)
def test_mcnemar_matches_scipy(b: int, c: int) -> None:
    res = mcnemar(b, c)
    n = b + c
    if n == 0:
        assert res.p_exact == res.p_chi2 == 1.0
        return
    assert res.p_exact == pytest.approx(scipy.stats.binomtest(min(b, c), n, 0.5).pvalue, rel=1e-9)
    chi2 = (max(abs(b - c) - 1, 0)) ** 2 / n
    assert res.chi2 == pytest.approx(chi2)
    assert res.p_chi2 == pytest.approx(scipy.stats.chi2.sf(chi2, 1), rel=1e-9, abs=1e-300)


def test_binom_half_cdf_exact_small_n() -> None:
    for n in range(1, 40):
        for k in range(n // 2 + 1):
            exact = Fraction(sum(math.comb(n, j) for j in range(k + 1)), 2**n)
            assert _binom_half_cdf(k, n) == pytest.approx(float(exact), rel=1e-12)


def test_timeout_bounds() -> None:
    s = DecoderStats(patterns=100, m=1, shots=100, errors=10, sum_sq=10, solver_timeouts=3)
    s.hard_timeouts = 2
    s.flag_no_candidate = 7  # solved shots: not part of the bound
    assert timeout_bounds(s) == (0.05, 0.15)
    s.solver_timeouts = 50
    assert timeout_bounds(s) == (0.0, 0.62)
    s.solver_timeouts = 98
    assert timeout_bounds(s) == (0.0, 1.0)
    assert timeout_bounds(DecoderStats()) == (0.0, 1.0)


def test_degenerate_rate_uses_patterns_as_effective_size() -> None:
    """Without errors (or successes) clustering is unknown: n_eff = n patterns, not N shots."""
    n, m = 100, 10
    none = DecoderStats(patterns=n, m=m, shots=n * m, errors=0, sum_sq=0)
    assert none.ci95 == wilson_interval(0.0, n) and none.ci95[1] == pytest.approx(
        Z95**2 / (n + Z95**2)
    )
    every = DecoderStats(patterns=n, m=m, shots=n * m, errors=n * m, sum_sq=n * m * m)
    assert every.ci95 == wilson_interval(1.0, n)
    one = DecoderStats(patterns=1000, m=1, shots=1000, errors=0, sum_sq=0)
    assert one.ci95 == wilson_interval(0.0, 1000)  # m = 1: n = N, unchanged
    assert effective_shots(0, 1000, 0.0) == 1000.0  # no pattern count: N
    assert effective_shots(0, 1000, 0.0, patterns=100) == 100.0
    assert effective_shots(50, 1000, 0.0, patterns=100) == 1000.0  # 0 < p̂ < 1, var 0: N


def test_wilson_coverage_with_frequent_zero_counts() -> None:
    """Strongly clustered, rare failures (P(E=0) ~ 0.1): n_eff = N at E = 0 under-covers (~0.85)."""
    reps, n, m, mean, conc = 2000, 1000, 5, 0.001, 1.0
    rng = np.random.default_rng(2024)
    q = rng.beta(mean * conc, (1 - mean) * conc, size=(reps, n))
    k = rng.binomial(m, q)
    covered = sum(lo <= mean <= hi for lo, hi in (stats_from_counts(row, m).ci95 for row in k))
    assert covered / reps >= 0.93
