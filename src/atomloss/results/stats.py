"""Estimators for clustered logical-error data (stdlib only).

Data model: ``n`` loss patterns, each decoded on ``m`` shots (Pauli replicas of the same pattern).
Pattern ``i`` fails on ``k_i`` of its ``m`` shots. The sufficient statistics are ``n``, ``m``,
``E = Σ k_i`` and ``Q = Σ k_i²``; every estimator below is a function of them, so merging runs
(summing ``n``, ``E``, ``Q``) is exact.

- ``p̂ = E / (n m)``: logical error rate per shot.
- ``s1² = (Q/m² − n p̂²) / (n − 1)``: unbiased sample variance of the per-pattern rates ``k_i/m``.
- ``Var(p̂) = s1² / n``: cluster (between-pattern) variance. The per-pattern rates already carry
  the within-pattern binomial noise, so no extra ``p̂(1−p̂)/(n m)`` term is added (it would count
  that noise twice). For ``m = 1`` (``k_i ∈ {0, 1}``) the estimator is ``p̂(1−p̂)/(n−1)``, the
  binomial variance up to the factor ``n/(n−1)``.
- Confidence intervals are Wilson intervals with the effective sample size
  ``n_eff = p̂(1−p̂) / Var(p̂)``, capped at ``N``. Without errors (or without successes) the data
  say nothing about clustering, so ``n_eff`` falls back to the number of patterns ``n``, the
  conservative end of ``n ≤ n_eff ≤ N`` (``= N`` for ``m = 1``).

Paired comparisons of two decoders A and B on the same shots use ``Σ k_A,i k_B,i`` (covariance of
the two rates) and the per-shot discordant counts (McNemar).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from atomloss.results.schema import DecoderStats, PairStats

Z95: Final = 1.959963984540054  # two-sided 95 % standard-normal quantile

__all__ = [
    "Z95",
    "McNemar",
    "Ratio",
    "cluster_variance",
    "effective_shots",
    "mcnemar",
    "paired_covariance",
    "ratio",
    "timeout_bounds",
    "wilson_ci",
    "wilson_interval",
]


def cluster_variance(patterns: int, m: int, errors: int, sum_sq: int) -> float:
    """``Var(p̂) = s1²/n`` from the sufficient statistics (exact integer numerator).

    ``s1²`` is not estimable from a single pattern; for ``n == 1`` the binomial ``p̂(1−p̂)/N`` is
    returned instead. ``n == 0`` gives nan.
    """
    n = patterns
    if n <= 0:
        return math.nan
    if n == 1:
        p = errors / m
        return p * (1.0 - p) / m
    # s1²/n = (n Q − E²) / (n² (n−1) m²); n Q ≥ E² by Cauchy–Schwarz.
    num = n * sum_sq - errors * errors
    if num < 0:
        raise ValueError(f"inconsistent statistics: n*Q < E**2 (n={n}, E={errors}, Q={sum_sq})")
    return num / (n * n * (n - 1) * m * m)


def effective_shots(errors: int, shots: int, var: float, patterns: int | None = None) -> float:
    """``n_eff = p̂(1−p̂)/var``, capped at ``N = shots``.

    For ``p̂ ∈ {0, 1}`` the variance carries no information: ``n_eff = patterns`` when given (the
    lower end of ``n ≤ n_eff ≤ N`` under the clustered model, i.e. full within-pattern
    correlation), else ``N``. A variance of 0 or nan with ``0 < p̂ < 1`` also gives ``N``.
    """
    if errors <= 0 or errors >= shots:
        return float(shots if patterns is None else min(patterns, shots))
    if not var > 0.0:
        return float(shots)
    p = errors / shots
    return min(float(shots), p * (1.0 - p) / var)


def wilson_interval(p: float, n: float, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a proportion ``p`` observed on ``n`` (possibly effective) trials."""
    if not n > 0.0:
        return (0.0, 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(max(p * (1.0 - p), 0.0) / n + z2 / (4.0 * n * n)) / denom
    lo = 0.0 if p <= 0.0 else max(0.0, center - half)
    hi = 1.0 if p >= 1.0 else min(1.0, center + half)
    return (lo, hi)


def wilson_ci(
    errors: int, shots: int, var: float, z: float = Z95, *, patterns: int | None = None
) -> tuple[float, float]:
    """Wilson interval for ``p̂ = E/N`` with ``n_eff`` from the (cluster) variance ``var``.

    Pass ``patterns`` (``n``) for clustered data so that ``E == 0`` or ``E == N`` uses ``n_eff = n``.
    """
    if shots <= 0:
        return (0.0, 1.0)
    return wilson_interval(errors / shots, effective_shots(errors, shots, var, patterns), z)


def paired_covariance(a: DecoderStats, b: DecoderStats, pair: PairStats) -> float:
    """``Cov(p̂_A, p̂_B)`` of two decoders run on (a prefix of) the same loss patterns.

    With ``n`` common patterns this is ``(Σ k_A k_B/m² − n p̂_A p̂_B)/(n−1)/n``. When one decoder
    stopped earlier, only ``n_AB = pair.shots/m`` patterns are shared and the covariance of the two
    means is ``n_AB s_AB / (n_A n_B)``, with ``s_AB`` estimated on the shared patterns using the
    full-sample rates. Returns 0 when fewer than two patterns are shared.
    """
    if a.m != b.m:
        raise ValueError(f"paired decoders need equal m, got {a.m} and {b.m}")
    m = a.m
    if pair.shots % m:
        raise ValueError(f"paired shots {pair.shots} is not a multiple of m={m}")
    n_ab, n_a, n_b = pair.shots // m, a.patterns, b.patterns
    if n_ab > min(n_a, n_b):
        raise ValueError(f"paired patterns {n_ab} exceed the decoders' patterns ({n_a}, {n_b})")
    if n_ab < 2:
        return 0.0
    # n_AB (S n_A n_B − n_AB E_A E_B) / ((n_AB − 1) n_A² n_B² m²), integer numerator.
    num = n_ab * (pair.sum_ka_kb * n_a * n_b - n_ab * a.errors * b.errors)
    return num / ((n_ab - 1) * n_a * n_a * n_b * n_b * m * m)


@dataclass(frozen=True, slots=True)
class Ratio:
    """``R = p̂_A / p̂_B`` with a delta-method standard error of ``ln R``."""

    value: float
    se_log: float
    ci95: tuple[float, float]  # exp(ln R ± z se_log)


def ratio(a: DecoderStats, b: DecoderStats, pair: PairStats | None = None, z: float = Z95) -> Ratio:
    """Ratio of two logical error rates.

    ``Var(ln R) = Var_A/p_A² + Var_B/p_B² − 2 Cov_AB/(p_A p_B)``; pass ``pair`` for paired samples
    (positively correlated decoders give a much tighter interval), omit it for independent ones.
    With zero errors on either side ``ln R`` is undefined: ``se_log = inf`` and ``ci95 = (0, inf)``.
    """
    pa, pb = a.ler, b.ler
    if a.errors <= 0 or b.errors <= 0:
        value = pa / pb if pb > 0.0 else (math.inf if pa > 0.0 else math.nan)
        return Ratio(value, math.inf, (0.0, math.inf))
    cov = paired_covariance(a, b, pair) if pair is not None else 0.0
    var_log = a.ler_var / (pa * pa) + b.ler_var / (pb * pb) - 2.0 * cov / (pa * pb)
    se = math.sqrt(max(var_log, 0.0))
    r = pa / pb
    return Ratio(r, se, (r * math.exp(-z * se), r * math.exp(z * se)))


@dataclass(frozen=True, slots=True)
class McNemar:
    """McNemar test of equal error rates from the discordant shot counts.

    Shots are treated as independent pairs, which is approximate for ``m > 1``.
    """

    a_only: int  # shots where only A failed
    b_only: int  # shots where only B failed
    chi2: float  # continuity-corrected statistic (|b − c| − 1)² / (b + c)
    p_chi2: float  # chi-square (1 dof) p-value of chi2
    p_exact: float  # two-sided exact binomial p-value


def mcnemar(a_only: int, b_only: int) -> McNemar:
    """McNemar test (exact binomial and continuity-corrected chi-square)."""
    if a_only < 0 or b_only < 0:
        raise ValueError("discordant counts must be non-negative")
    n = a_only + b_only
    if n == 0:
        return McNemar(a_only, b_only, 0.0, 1.0, 1.0)
    chi2 = max(abs(a_only - b_only) - 1, 0) ** 2 / n
    p_chi2 = math.erfc(math.sqrt(chi2 / 2.0))
    p_exact = min(1.0, 2.0 * _binom_half_cdf(min(a_only, b_only), n))
    return McNemar(a_only, b_only, chi2, p_chi2, p_exact)


def _binom_half_cdf(k: int, n: int) -> float:
    """``P(X ≤ k)`` for ``X ~ Binomial(n, 1/2)`` and ``k ≤ n/2``.

    Sums the pmf from ``k`` downwards (terms shrink geometrically below the mode) relative to
    ``pmf(k)``, which is computed in log space; stops once the terms are negligible.
    """
    if 2 * k > n:
        raise ValueError("k must not exceed n/2")
    log_pk = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)
    total, term = 0.0, 1.0
    for j in range(k, -1, -1):
        total += term
        if term < 1e-17 * total:
            break
        term *= j / (n - j + 1)  # pmf(j−1) / pmf(j)
    return min(1.0, math.exp(log_pk) * total)


def timeout_bounds(stats: DecoderStats) -> tuple[float, float]:
    """Bounds on the LER if every timed-out shot (solver or hard) could be either outcome.

    ``[max(0, E − T)/N, min(N, E + T)/N]`` with ``T = solver_timeouts + hard_timeouts``.
    """
    n = stats.shots
    if n <= 0:
        return (0.0, 1.0)
    t = stats.solver_timeouts + stats.hard_timeouts
    return (max(0, stats.errors - t) / n, min(n, stats.errors + t) / n)
