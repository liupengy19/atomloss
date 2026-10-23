from __future__ import annotations

import numpy as np
import pytest

from atomloss.analysis import (
    PerRound,
    fold,
    ler_from_per_round,
    per_round_ci,
    per_round_derivative,
    per_round_rate,
    per_round_se,
)


@pytest.mark.parametrize("rounds", [1, 3, 9, 27, 39])
def test_inversion_is_exact(rounds: int) -> None:
    eps = np.concatenate([[0.0, 1e-15, 1e-12], np.geomspace(1e-9, 0.49, 60), [0.5]])
    ler = ler_from_per_round(eps, rounds)
    assert np.all((ler >= 0) & (ler <= 0.5)) and np.all(np.diff(ler) >= 0)
    back = per_round_rate(ler, rounds)
    # Exact while P is not saturated at 1/2 in double precision ((1 - 2ε)^R > 1e-6).
    ok = (1 - 2 * eps) ** rounds > 1e-6
    np.testing.assert_allclose(back[ok], eps[ok], rtol=1e-9, atol=0)
    assert np.all(np.diff(back) >= 0) and back[-1] == 0.5


def test_small_rates_have_no_cancellation() -> None:
    # (1 - (1 - 2P)^(1/R)) / 2 ~ P / R for tiny P; the naive formula loses all digits here.
    assert per_round_rate(1e-14, 27) == pytest.approx(1e-14 / 27, rel=1e-9)


def test_fold() -> None:
    np.testing.assert_allclose(fold([0.2, 0.5, 0.7, 1.0]), [0.2, 0.5, 0.3, 0.0], atol=1e-16)
    assert per_round_rate(0.7, 9) == pytest.approx(per_round_rate(0.3, 9), rel=1e-12)
    assert np.isnan(per_round_rate(0.7, 9, folded=False))


def test_single_round_is_identity() -> None:
    p = np.array([0.0, 0.1, 0.5])
    np.testing.assert_allclose(per_round_rate(p, 1), p)
    np.testing.assert_array_equal(per_round_derivative(p, 1), [1.0, 1.0, 1.0])


def test_derivative_matches_finite_differences() -> None:
    p = np.array([1e-4, 0.01, 0.1, 0.3, 0.45, 0.49])
    for rounds in (3, 15, 27):
        h = 1e-7 * p
        fd = (per_round_rate(p + h, rounds) - per_round_rate(p - h, rounds)) / (2 * h)
        np.testing.assert_allclose(per_round_derivative(p, rounds), fd, rtol=1e-5)
        se = np.full_like(p, 0.003)
        np.testing.assert_allclose(per_round_se(p, se, rounds), fd * se, rtol=1e-5)


def test_derivative_diverges_at_one_half() -> None:
    # At P = 1/2 the derivative of the per-round rate diverges for R > 1.
    assert per_round_derivative(0.5, 15) == np.inf
    assert per_round_derivative(0.4999, 15) > 100
    assert per_round_se(0.3, 0.0, 15) == 0.0


def test_ci_maps_wilson_endpoints() -> None:
    lo, hi = per_round_ci([0.1, 0.45, 0.55], [0.2, 0.52, 0.6], 9)
    np.testing.assert_allclose(lo, per_round_rate([0.1, 0.45, 0.4], 9))
    expected_hi = np.array([float(per_round_rate(0.2, 9)), 0.5, float(per_round_rate(0.45, 9))])
    np.testing.assert_allclose(hi, expected_hi)
    lo, hi = per_round_ci([0.55], [0.6], 9, folded=False)
    assert np.isnan(lo[0]) and np.isnan(hi[0])


def test_per_round_bundle() -> None:
    pr = PerRound.from_arrays([0.1, 0.3], [0.01, 0.02], [0.08, 0.27], [0.12, 0.33], [9, 15])
    np.testing.assert_allclose(pr.eps, per_round_rate([0.1, 0.3], [9, 15]))
    assert np.all(pr.lo < pr.eps) and np.all(pr.eps < pr.hi)
    assert np.all(pr.se > 0)
