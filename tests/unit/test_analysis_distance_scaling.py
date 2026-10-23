from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, simulate, write

from atomloss.analysis import (
    distance_scaling,
    fit_distance_scaling,
    ler_from_per_round,
    load_results,
)

LAMBDA = 2.5


def eps_true(d: int) -> float:
    return 0.02 * LAMBDA ** (-(d - 3) / 2)


def test_noiseless_lambda_is_exact() -> None:
    d = np.array([3, 5, 7, 9])
    rounds = 3 * d
    ler = ler_from_per_round([eps_true(int(x)) for x in d], rounds)
    fit = fit_distance_scaling(d, ler, np.full(4, 1e-5), rounds)
    assert math.exp(-2 * fit.slope) == pytest.approx(LAMBDA, rel=1e-9)


def test_beta_coverage_on_binomial_data() -> None:
    rng = np.random.default_rng(21)
    d = np.array([3, 5, 7, 9])
    rounds = 3 * d
    ler_true = ler_from_per_round([eps_true(int(x)) for x in d], rounds)
    beta = -math.log(LAMBDA) / 2
    hits, trials, shots = 0, 400, 50_000
    for _ in range(trials):
        e = rng.binomial(shots, ler_true)
        ler = e / shots
        fit = fit_distance_scaling(d, ler, np.sqrt(ler * (1 - ler) / shots), rounds)
        hits += abs(fit.slope - beta) <= 1.96 * fit.slope_se
    assert 0.92 <= hits / trials <= 0.99


def test_grouped_lambda(tmp_path: Path) -> None:
    cfg = config_dict(distances=(3, 5, 7, 9), p=(0.01, 0.02), decoders=("mle", "avg"))

    def rate(label: str, d: int, p: float) -> float:
        lam = LAMBDA if p == 0.01 else 1.5
        return float(ler_from_per_round(0.02 * lam ** (-(d - 3) / 2), 3 * d))

    write(simulate(cfg, rate, 100_000, 3), tmp_path / "r.json")
    ds = load_results(tmp_path)
    results = distance_scaling(ds)
    assert len(results) == 4  # 2 decoders x 2 p
    for r in results:
        assert r.distances == (3, 5, 7, 9) and r.p in (0.01, 0.02)
        true = LAMBDA if r.p == 0.01 else 1.5
        assert abs(r.lam - true) < 4 * r.lam_se
        lo, hi = r.lam_ci()
        assert lo < r.lam < hi
        assert r.lam_se == pytest.approx(2 * r.lam * r.beta_se)
        assert r.row()["lam"] == r.lam
    glm = distance_scaling(ds, method="glm")
    for a, b in zip(results, glm, strict=True):
        assert b.lam == pytest.approx(a.lam, abs=a.lam_se)
    few = distance_scaling(ds.select(d=3))
    assert all(r.fit is None and "fewer than 2" in r.note and math.isnan(r.lam) for r in few)
