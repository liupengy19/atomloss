"""WLS and GLM fits: exactness on noiseless data, recovery and CI coverage on binomial data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from atomloss.analysis import (
    dispersion,
    fit_effective_distance,
    ler_from_per_round,
    per_round_glm,
    weighted_linear_fit,
)
from atomloss.results.stats import cluster_variance


def test_wls_matches_closed_form() -> None:
    rng = np.random.default_rng(3)
    x = np.linspace(-2.0, 3.0, 9)
    sigma = rng.uniform(0.5, 2.0, x.size)
    y = 1.5 - 0.7 * x + sigma * rng.standard_normal(x.size)
    fit = weighted_linear_fit(x, y, sigma)
    design = np.stack([np.ones_like(x), x], axis=1) / sigma[:, None]
    params, *_ = np.linalg.lstsq(design, y / sigma, rcond=None)
    cov = np.linalg.inv(design.T @ design) * fit.scale
    assert fit.intercept == pytest.approx(params[0]) and fit.slope == pytest.approx(params[1])
    assert fit.slope_se == pytest.approx(math.sqrt(cov[1, 1]))
    assert fit.cov == pytest.approx(cov[0, 1])
    resid = (y - params[0] - params[1] * x) / sigma
    assert fit.chi2 == pytest.approx(float(resid @ resid)) and fit.dof == 7
    assert fit.scale == max(1.0, fit.chi2 / 7)
    np.testing.assert_allclose(fit.predict(x), params[0] + params[1] * x)


def test_wls_noiseless_line_is_exact() -> None:
    x = np.log([0.01, 0.012, 0.014, 0.016])
    fit = weighted_linear_fit(x, 2.0 + 3.25 * x, np.full(4, 0.1))
    assert fit.slope == pytest.approx(3.25, abs=1e-12) and fit.chi2 == pytest.approx(0, abs=1e-20)
    assert fit.scale == 1.0  # never shrinks the errors


def test_wls_input_checks() -> None:
    with pytest.raises(ValueError):
        weighted_linear_fit([1.0], [1.0], [1.0])
    with pytest.raises(ValueError):
        weighted_linear_fit([1.0, 1.0], [1.0, 2.0], [1.0, 1.0])
    with pytest.raises(ValueError):
        weighted_linear_fit([1.0, 2.0], [1.0, 2.0], [1.0, 0.0])


def _binomial_data(rng: np.random.Generator, beta: float, shots: int, rounds: int, amp: float):
    p = np.array([0.008, 0.009, 0.010, 0.011, 0.012])
    eps = amp * (p / 0.01) ** beta
    ler = ler_from_per_round(eps, rounds)
    errors = rng.binomial(shots, ler)
    return p, errors


def test_wls_recovers_slope_and_covers() -> None:
    """Effective-distance WLS on binomial data: unbiased and ~95 % CI coverage."""
    rng = np.random.default_rng(11)
    beta, rounds, shots = 4.0, 21, 20_000
    hits, slopes = 0, []
    trials = 400
    for _ in range(trials):
        p, e = _binomial_data(rng, beta, shots, rounds, amp=2e-3)
        ler = e / shots
        se = np.sqrt(ler * (1 - ler) / shots)
        fit = fit_effective_distance(p, ler, se, np.full(5, rounds))
        slopes.append(fit.slope)
        hits += abs(fit.slope - beta) <= 1.96 * fit.slope_se
    assert abs(np.mean(slopes) - beta) < 4 * np.std(slopes) / math.sqrt(trials)
    assert 0.92 <= hits / trials <= 0.99


def test_glm_handles_low_counts_and_covers() -> None:
    """The GLM uses zero-error points and still covers the true slope."""
    rng = np.random.default_rng(12)
    beta, rounds, shots = 5.0, 27, 2000
    hits, zero_points, unidentified, trials = 0, 0, 0, 300
    for _ in range(trials):
        p, e = _binomial_data(rng, beta, shots, rounds, amp=3e-5)
        zero_points += int((e == 0).sum())
        if np.count_nonzero(e) < 2:  # all errors at one p: no finite MLE
            with pytest.raises(ValueError, match="not identifiable"):
                per_round_glm(np.log(p), e, np.full(5, shots), np.full(5, rounds))
            unidentified += 1
            continue
        fit = per_round_glm(np.log(p), e, np.full(5, shots), np.full(5, rounds))
        hits += abs(fit.slope - beta) <= 1.96 * fit.slope_se
    assert zero_points > trials  # about one zero-error point per data set: WLS cannot use them
    assert unidentified < 10
    assert 0.92 <= hits / (trials - unidentified) <= 0.99


def test_glm_agrees_with_wls_on_large_counts() -> None:
    rng = np.random.default_rng(5)
    shots, rounds = 10**6, 15
    p, e = _binomial_data(rng, 3.0, shots, rounds, amp=5e-3)
    ler = e / shots
    se = np.sqrt(ler * (1 - ler) / shots)
    wls = fit_effective_distance(p, ler, se, np.full(5, rounds))
    glm = fit_effective_distance(
        p, ler, se, np.full(5, rounds), method="glm", errors=e, shots=np.full(5, shots)
    )
    assert glm.slope == pytest.approx(wls.slope, abs=0.1 * wls.slope_se)
    assert glm.slope_se == pytest.approx(wls.slope_se, rel=0.05)


def test_glm_exact_on_noiseless_counts() -> None:
    p = np.array([0.01, 0.012, 0.014, 0.016])
    eps = 1e-3 * (p / 0.01) ** 2.5
    shots = np.full(4, 10**9)
    errors = np.round(ler_from_per_round(eps, 9) * shots)
    fit = per_round_glm(np.log(p), errors, shots, np.full(4, 9))
    assert fit.slope == pytest.approx(2.5, abs=1e-4)
    assert fit.intercept == pytest.approx(math.log(1e-3) - 2.5 * math.log(0.01), abs=1e-3)


def test_glm_dispersion_widens_errors() -> None:
    p = np.array([0.01, 0.012, 0.014, 0.016])
    shots = np.full(4, 20_000)
    errors = np.round(ler_from_per_round(1e-3 * (p / 0.01) ** 3, 15) * shots)  # chi2 ~ 0
    plain = per_round_glm(np.log(p), errors, shots, np.full(4, 15))
    wide = per_round_glm(np.log(p), errors, shots, np.full(4, 15), phi=np.full(4, 2.0))
    assert plain.scale == wide.scale == 1.0
    assert wide.slope == pytest.approx(plain.slope, rel=1e-9)
    assert wide.slope_se == pytest.approx(plain.slope_se * math.sqrt(2), rel=1e-6)


def test_glm_rejects_no_errors() -> None:
    with pytest.raises(ValueError, match="no errors"):
        per_round_glm([0.0, 1.0], [0, 0], [100, 100], [9, 9])


def test_dispersion_from_cluster_variance() -> None:
    # Patterns of m = 4 shots with fully correlated outcomes: variance m times binomial.
    n, m = 1000, 4
    k = np.zeros(n, dtype=np.int64)
    k[:100] = m
    var = cluster_variance(n, m, int(k.sum()), int(k @ k))
    phi = dispersion(np.array([k.sum(), 0]), np.array([n * m, n * m]), np.array([var, 0.0]))
    assert phi[0] == pytest.approx(4.0 * (n * m) / (n * m - 1) * (n - 1) / n, rel=1e-2)
    assert phi[1] == phi[0]  # not estimable: median of the others
    np.testing.assert_array_equal(dispersion([3], [10], None), [1.0])


def test_glm_converges_when_deviance_changes_are_rounding_noise() -> None:
    """Near the optimum the deviance (a sum of terms of size ~ shots) changes only by
    floating-point noise of order 1e-16 · Σ shots; IRLS step halving must accept such a step
    rather than fail.

    The counts below (338 to 773 errors in about 20 000 shots per point, m = 1) put the fit
    in exactly that regime."""
    p = np.linspace(0.0084, 0.0116, 5)
    errors = np.array([338, 410, 507, 633, 773])
    shots = np.array([23526, 20667, 20000, 20000, 20000])
    p_hat = errors / shots
    # m = 1 cluster variance p(1-p)/(N-1), so phi = N/(N-1) (exact values matter here)
    var = np.array(
        [cluster_variance(int(n), 1, int(e), int(e)) for e, n in zip(errors, shots, strict=True)]
    )
    fit = fit_effective_distance(
        p, p_hat, np.sqrt(var), np.full(5, 15), method="glm", errors=errors, shots=shots, var=var
    )
    plain = per_round_glm(np.log(p), errors, shots, np.full(5, 15))
    assert fit.slope == pytest.approx(plain.slope, abs=1e-4)
    assert fit.slope_se == pytest.approx(plain.slope_se, rel=1e-3)


def test_glm_converges_on_large_shot_counts() -> None:
    """Deviance noise grows with the shot count; 1e8 shots per point still converge."""
    p = np.array([0.01, 0.011, 0.012, 0.013, 0.014])
    shots = np.full(5, 10**8)
    rng = np.random.default_rng(2)
    errors = rng.binomial(shots, ler_from_per_round(2e-4 * (p / 0.01) ** 3.5, 21))
    fit = per_round_glm(np.log(p), errors, shots, np.full(5, 21), phi=np.full(5, 1.00001))
    assert abs(fit.slope - 3.5) < 5 * fit.slope_se
