"""Monte Carlo coverage of the analysis intervals in regimes the other tests leave out: per-round
intervals near P = 1/2 and at a handful of errors, ratios of decoders that stopped after different
numbers of patterns (pair statistics over the shared prefix), and collapse thresholds on a small-d
grid with clustered data and shot counts that follow the stopping rule (heteroscedastic)."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, make_result

from atomloss.analysis import (
    collapse_model,
    compare_records,
    fit_threshold,
    ler_from_per_round,
    per_round_ci,
)
from atomloss.analysis.dataset import Record, _file_records
from atomloss.results import DecoderStats, PairStats, PointResult, pair_key
from atomloss.results.stats import Z95, cluster_variance, wilson_ci


def _per_round_coverage(eps: float, rounds: int, shots: int, trials: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    ler = float(ler_from_per_round(eps, rounds))
    hits = 0
    for e in rng.binomial(shots, ler, size=trials):
        e = int(e)
        lo, hi = wilson_ci(e, shots, cluster_variance(shots, 1, e, e), patterns=shots)
        eps_lo, eps_hi = per_round_ci(lo, hi, rounds)
        hits += float(eps_lo) <= eps <= float(eps_hi)
    return hits / trials


@pytest.mark.parametrize(
    ("eps", "rounds", "shots"),
    [
        (0.08, 27, 2000),  # P = 0.4955: the delta method covers ~85 %, the mapped Wilson ~97 %
        (0.15, 27, 2000),  # P = 1/2 to 1e-9
        (5e-6, 9, 100_000),  # ~5 errors
    ],
)
def test_per_round_interval_coverage(eps: float, rounds: int, shots: int) -> None:
    assert 0.93 <= _per_round_coverage(eps, rounds, shots, 3000, seed=rounds + shots) <= 0.99


def _paired_records(
    template: dict, rng: np.random.Generator, n_a: int, n_b: int, m: int
) -> tuple[Record, Record]:
    """Decoders A (rate 0.03) and B (0.05) on shared, correlated shots; A decodes the first n_a
    patterns, B the first n_b; the pair statistics cover the common prefix."""
    n = max(n_a, n_b)
    weight = np.tile(rng.gamma(2.0, 0.5, size=n), (m, 1))
    shared = rng.random((m, n))
    fails = {}
    for label, rate in (("mle", 0.03), ("avg", 0.05)):
        u = np.where(rng.random((m, n)) < 0.8, shared, rng.random((m, n)))
        fails[label] = u < np.clip(rate * weight, 0.0, 1.0)
    stats = {}
    for label, k in (("mle", n_a), ("avg", n_b)):
        s = DecoderStats(m=m)
        s.add_chunk(fails[label][:, :k].sum(axis=0), np.zeros(k * m, dtype=np.uint8), 0.0)
        stats[label] = s
    common = min(n_a, n_b)
    pair = PairStats()
    pair.add_chunk(fails["mle"][:, :common].ravel(), fails["avg"][:, :common].ravel(), m)
    point = PointResult(
        d=5,
        p=0.01,
        p_index=0,
        rounds=15,
        status="done",
        decoders=stats,
        paired={pair_key("mle", "avg"): pair},
    )
    result = replace(template["result"], points=[point])
    records: list[Record] = []
    _file_records(result, Path("r.json"), records, [])
    return records[0], records[1]


@pytest.mark.parametrize(("n_a", "n_b", "m"), [(3000, 6000, 2), (9000, 3000, 1)])
def test_paired_ratio_over_a_shared_prefix_covers(n_a: int, n_b: int, m: int) -> None:
    """One decoder stopped earlier: Cov(P_A, P_B) only from the shared patterns; the interval
    of ln(P_A/P_B) still has its nominal coverage, and is narrower than an unpaired one."""
    cfg = config_dict(decoders=("mle", "avg"), distances=(5,), p=(0.01,))
    template = {"result": make_result(cfg, [])}
    rng = np.random.default_rng(n_a + n_b + m)
    truth = math.log(0.03 / 0.05)
    hits, paired_se, logs = 0, [], []
    trials = 400
    for _ in range(trials):
        a, b = _paired_records(template, rng, n_a, n_b, m)
        cmp = compare_records(a, b)
        assert cmp.paired and a.decoder == "mle"
        hits += abs(math.log(cmp.value) - truth) <= Z95 * cmp.se_log
        paired_se.append(cmp.se_log)
        logs.append(math.log(cmp.value))
    assert 0.92 <= hits / trials <= 0.98
    assert np.mean(paired_se) == pytest.approx(np.std(logs), rel=0.12)


THETA = np.array([0.012, 1.0, 0.025, 2.0, 30.0])  # pc, nu, a, b, c
GRID = np.linspace(0.0102, 0.0138, 5)  # +-15 % around pc


def _clustered_threshold_data(rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """d = 3, 5, 7 on 5 p; m = 2 shots per pattern with Beta pattern rates; shots until ~300
    errors (at least 5000 patterns)."""
    rows = []
    for d in (3, 5, 7):
        for p in GRID:
            ler = float(ler_from_per_round(collapse_model(THETA, p, d), 3 * d))
            n = max(5000, math.ceil(300 / (2 * ler) * rng.uniform(1.0, 1.5)))
            k = rng.binomial(2, rng.beta(3.0 * ler, 3.0 * (1 - ler), size=n))
            s = DecoderStats(m=2, patterns=n, shots=2 * n, errors=int(k.sum()))
            s.sum_sq = int((k * k).sum())
            rows.append((p, d, s.ler, s.ler_se, 3 * d))
    return tuple(np.array(col, dtype=np.float64) for col in zip(*rows, strict=True))


@pytest.mark.slow
def test_collapse_coverage_small_distances_clustered() -> None:
    rng = np.random.default_rng(31)
    trials, hits, values = 120, 0, []
    for k in range(trials):
        fit = fit_threshold(*_clustered_threshold_data(rng), bootstrap=100, seed=k)
        hits += fit.pc_ci[0] <= THETA[0] <= fit.pc_ci[1]
        values.append(fit.pc)
    assert 0.88 <= hits / trials <= 0.995
    assert abs(np.mean(values) - THETA[0]) < 3 * np.std(values) / math.sqrt(trials)  # no bias
