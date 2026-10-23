"""Scaling-collapse thresholds and crossings on data simulated from known parameters."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, simulate, write

from atomloss.analysis import (
    collapse_model,
    crossing_point,
    crossings,
    fit_crossing,
    fit_threshold,
    ler_from_per_round,
    load_results,
    threshold,
)
from atomloss.analysis.threshold import group_seed

THETA = np.array([0.02, 1.2, 0.02, 0.6, 3.0])  # pc, nu, a, b, c
P_GRID = np.linspace(0.016, 0.024, 5)
DISTANCES = (5, 7, 9)
SHOTS = 20_000


def grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p, d = (a.ravel() for a in np.meshgrid(P_GRID, DISTANCES))
    return p, d.astype(float), 3.0 * d


def true_ler() -> np.ndarray:
    p, d, rounds = grid()
    return ler_from_per_round(collapse_model(THETA, p, d), rounds)


def sample(rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    p, d, rounds = grid()
    e = rng.binomial(SHOTS, true_ler())
    ler = e / SHOTS
    return p, d, ler, np.sqrt(ler * (1 - ler) / (SHOTS - 1)), rounds


def test_noiseless_collapse_is_exact() -> None:
    p, d, rounds = grid()
    fit = fit_threshold(p, d, true_ler(), np.full(p.size, 1e-4), rounds, bootstrap=0)
    np.testing.assert_allclose(fit.theta, THETA, rtol=1e-6)
    assert fit.chi2 < 1e-12 and fit.dof == p.size - 5 and fit.scale == 1.0
    assert fit.distances == DISTANCES and not fit.at_bound
    np.testing.assert_allclose(fit.predict(p, d), collapse_model(THETA, p, d), rtol=1e-6)
    assert math.isnan(fit.pc_boot_se) and fit.boot == 0
    assert fit.pc_ci[0] < fit.pc < fit.pc_ci[1]  # Jacobian interval without bootstrap


def test_noisy_fit_recovers_parameters() -> None:
    fit = fit_threshold(*sample(np.random.default_rng(4)), bootstrap=200, seed=1)
    assert fit.pc_ci[0] < THETA[0] < fit.pc_ci[1]
    assert abs(fit.nu - THETA[1]) < 4 * fit.nu_se
    assert fit.boot == 200 and fit.pc_boot_se > 0
    assert fit.pc_boot_se == pytest.approx(fit.pc_se, rel=0.5)
    assert 0.2 < fit.chi2_red < 3.0


def test_bootstrap_is_seeded() -> None:
    data = sample(np.random.default_rng(5))
    a = fit_threshold(*data, bootstrap=50, seed=3)
    b = fit_threshold(*data, bootstrap=50, seed=3)
    c = fit_threshold(*data, bootstrap=50, seed=4)
    assert a.pc_ci == b.pc_ci and a.pc_ci != c.pc_ci
    assert group_seed(0, ("k",)).entropy == group_seed(0, ("k",)).entropy
    assert group_seed(0, ("k",)).spawn_key == ()


def test_fit_input_checks() -> None:
    p, d, ler, se, rounds = sample(np.random.default_rng(6))
    five = d == 5
    with pytest.raises(ValueError, match="2 distances"):
        fit_threshold(p[five], d[five], ler[five], se[five], rounds[five])
    with pytest.raises(ValueError, match="6 points"):
        fit_threshold(p[:3], d[[0, 5, 10]], ler[:3], se[:3], rounds[:3])
    with pytest.raises(ValueError, match="positive error"):
        fit_threshold(p, d, ler, np.zeros_like(se), rounds)


def _coverage(trials: int, bootstrap: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pc_hits = nu_hits = 0
    for k in range(trials):
        fit = fit_threshold(*sample(rng), bootstrap=bootstrap, seed=k)
        pc_hits += fit.pc_ci[0] <= THETA[0] <= fit.pc_ci[1]
        nu_hits += abs(fit.nu - THETA[1]) <= 1.96 * fit.nu_se
    return pc_hits / trials, nu_hits / trials


def test_collapse_coverage_smoke() -> None:
    pc_cov, nu_cov = _coverage(trials=25, bootstrap=60, seed=10)
    assert pc_cov >= 0.8 and nu_cov >= 0.8


@pytest.mark.slow
def test_collapse_coverage() -> None:
    """The bootstrap interval of pc (and the Jacobian interval of nu) cover ~95 % of the time."""
    pc_cov, nu_cov = _coverage(trials=200, bootstrap=200, seed=11)
    assert 0.9 <= pc_cov <= 0.99, pc_cov
    assert nu_cov >= 0.88, nu_cov  # conservative: errors scaled by max(1, chi2/dof)


# ------------------------------------------------------------------------------------------------
# Crossings
# ------------------------------------------------------------------------------------------------


def test_crossing_of_two_power_laws_is_exact() -> None:
    p = np.geomspace(0.01, 0.03, 6)
    pc = 0.0173
    e1 = 0.05 * (p / pc) ** 2
    e2 = 0.05 * (p / pc) ** 4  # log-log lines: the interpolants cross exactly at pc
    value, roots = crossing_point(p, e1, p, e2)
    assert roots == 1 and value == pytest.approx(pc, rel=1e-12)
    # Different p grids, common range only.
    value, _ = crossing_point(p, e1, p[1:], e2[1:])
    assert value == pytest.approx(pc, rel=1e-12)
    assert crossing_point(p, e1, p, 2 * e1) == (math.nan, 0) or math.isnan(
        crossing_point(p, e1, p, 2 * e1)[0]
    )
    with pytest.raises(ValueError, match="repeated"):
        crossing_point(np.array([0.01, 0.01]), e1[:2], p, e2)


def test_crossing_median_of_several_roots() -> None:
    p = np.array([1.0, 2.0, 3.0, 4.0])
    e1 = np.exp([0.0, 1.0, 0.0, 1.0])
    e2 = np.exp([0.5, 0.5, 0.5, 0.5])
    value, roots = crossing_point(p, e1, p, e2)
    assert roots == 3
    u = np.log(p)
    mids = [u[0] + 0.5 * (u[1] - u[0]), u[1] + 0.5 * (u[2] - u[1]), u[2] + 0.5 * (u[3] - u[2])]
    assert value == pytest.approx(math.exp(mids[1]))


def test_fit_crossing_with_bootstrap() -> None:
    p, d, ler, se, rounds = sample(np.random.default_rng(8))
    m5, m9 = d == 5, d == 9
    fit = fit_crossing(
        p[m5], ler[m5], se[m5], rounds[m5], p[m9], ler[m9], se[m9], rounds[m9], seed=2
    )
    assert fit.roots >= 1 and fit.boot > 150 and fit.boot_total == 200
    assert abs(fit.pc - THETA[0]) < 4 * fit.se and fit.ci[0] < fit.pc < fit.ci[1]


def test_grouped_threshold_and_crossings(tmp_path: Path) -> None:
    cfg = config_dict(distances=DISTANCES, p=tuple(P_GRID), decoders=("mle", "avg"))
    shift = {"mle": 0.0, "avg": -0.002}

    def rate(label: str, d: int, p: float) -> float:
        theta = THETA + np.array([shift[label], 0, 0, 0, 0])
        return float(ler_from_per_round(collapse_model(theta, p, d), 3 * d)[()])

    write(simulate(cfg, rate, SHOTS, 9), tmp_path / "r.json")
    ds = load_results(tmp_path)
    fits = {r.info["decoder"]: r for r in threshold(ds, bootstrap=100)}
    assert set(fits) == {"mle", "avg"}
    for label, r in fits.items():
        assert r.fit is not None and r.points == 15 and r.excluded == 0 and r.note == ""
        assert abs(r.pc - THETA[0] - shift[label]) < 4 * max(r.pc_se, r.fit.pc_boot_se)
        assert r.fit.pc_ci[0] < r.pc < r.fit.pc_ci[1]
        row = r.row()
        assert row["distances"] == DISTANCES and row["pc"] == r.pc and row["boot"] == 100
    only = threshold(ds, distances=(5, 7), bootstrap=0)
    assert all(r.fit is not None and r.fit.distances == (5, 7) for r in only)
    assert [r.note for r in threshold(ds.select(d=5), bootstrap=0)] == [
        "a collapse needs at least 2 distances, got [5]"
    ] * 2
    cross = crossings(ds, bootstrap=50)
    assert [(c.d1, c.d2) for c in cross] == [(5, 7), (7, 9)] * 2
    assert all(c.fit is not None for c in cross)
    pairs = crossings(ds.select(decoder="mle"), pairs=[(9, 5)], bootstrap=0)
    assert [(c.d1, c.d2) for c in pairs] == [(5, 9)]
    assert abs(pairs[0].pc - THETA[0]) < 0.002


def test_points_at_one_half_are_left_out(tmp_path: Path) -> None:
    cfg = config_dict(distances=DISTANCES, p=tuple(P_GRID))

    def rate(label: str, d: int, p: float) -> float:
        if d == 9 and p == P_GRID[-1]:
            return 0.5  # simulated E is close to N/2; force it below
        return float(ler_from_per_round(collapse_model(THETA, p, d), 3 * d)[()])

    result = simulate(cfg, rate, SHOTS, 12)
    stats = result.points[-1].decoders["mle"]
    stats.errors = stats.sum_sq = SHOTS // 2  # P' = 1/2 exactly: infinite per-round error
    write(result, tmp_path / "r.json")
    (fit,) = threshold(load_results(tmp_path), bootstrap=0)
    assert fit.fit is not None and fit.excluded == 1 and fit.points == 14
