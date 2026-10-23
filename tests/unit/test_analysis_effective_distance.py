from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, simulate, write

from atomloss.analysis import (
    Dataset,
    effective_distance,
    ler_from_per_round,
    load_results,
    mean_relative_distance,
    per_round_rate,
)

P_GRID = (0.006, 0.007, 0.008, 0.009, 0.010)


def eps_true(d: int, p: float) -> float:
    return 0.03 * (p / 0.012) ** ((d + 1) / 2)


def rate(label: str, d: int, p: float) -> float:
    return float(ler_from_per_round(eps_true(d, p), 3 * d))


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> Dataset:
    root = tmp_path_factory.mktemp("effdist")
    cfg = config_dict(distances=(3, 5, 7), p=P_GRID)
    write(simulate(cfg, rate, 200_000, 7), Path(root) / "r.json")
    return load_results(root)


def test_slopes_recover_the_exponent(ds: Dataset) -> None:
    results = effective_distance(ds)
    assert [r.d for r in results] == [3, 5, 7]
    for r in results:
        assert r.fit is not None and r.method == "wls" and r.points + r.excluded == 5
        assert r.d is not None
        true = (r.d + 1) / 2
        assert abs(r.slope - true) < 4 * r.slope_se, (r.d, r.slope, r.slope_se)
        assert r.relative == pytest.approx(r.slope / r.d)
        assert r.relative_se == pytest.approx(r.slope_se / r.d)
        row = r.row()
        assert row["d"] == r.d and row["slope"] == r.slope and "series" in row
        assert r.info["decoder"] == "mle"


def test_min_errors_and_missing_fits(ds: Dataset) -> None:
    strict = effective_distance(ds, min_errors=10**6)
    assert all(r.fit is None and r.note.startswith("fewer than 2") for r in strict)
    assert all(math.isnan(r.slope) for r in strict)
    # A threshold between the error counts drops the lowest-p point and keeps the fit.
    d7 = ds.select(d=7)
    cut = int(sorted(d7.column("E"))[1])
    (some,) = effective_distance(d7, min_errors=cut)
    assert some.excluded == 1 and some.points == 4 and some.fit is not None
    assert some.p_min == P_GRID[1]


def test_glm_matches_wls_with_many_errors(ds: Dataset) -> None:
    wls = effective_distance(ds)
    glm = effective_distance(ds, method="glm")
    for a, b in zip(wls, glm, strict=True):
        assert b.method == "glm" and b.excluded == 0
        assert b.slope == pytest.approx(a.slope, abs=0.5 * a.slope_se)


def test_mean_relative_distance(ds: Dataset) -> None:
    results = effective_distance(ds)
    (mean,) = mean_relative_distance(results)
    assert mean.distances == (3, 5, 7)
    ds_ = [3, 5, 7]
    assert mean.value == pytest.approx(
        np.mean([r.slope / d for r, d in zip(results, ds_, strict=True)])
    )
    se2 = sum((r.slope_se / d) ** 2 for r, d in zip(results, ds_, strict=True))
    assert mean.se == pytest.approx(math.sqrt(se2) / 3)
    assert "d" not in mean.key and mean.info["decoder"] == "mle"


def test_by_any_column(ds: Dataset) -> None:
    # One fit over all distances is a valid (if meaningless) group: d is then not unique.
    (r,) = effective_distance(ds, by=("decoder",))
    assert r.d is None and math.isnan(r.relative) and r.points == 15


def test_per_round_rates_of_the_records(ds: Dataset) -> None:
    rec = ds.select(d=5, p_index=4)[0]
    assert per_round_rate(rec.ler, rec.rounds) == pytest.approx(eps_true(5, 0.010), rel=0.05)
