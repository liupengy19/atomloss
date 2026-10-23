"""Decoder ratios: paired standard errors against Monte Carlo, matching, McNemar, timeouts."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from test_analysis_synthetic import config_dict, make_result, simulate, write

from atomloss.analysis import (
    compare,
    compare_records,
    load_results,
    match,
    pair_stats,
    per_round_rate,
    timeout_bounds,
    timeouts,
)
from atomloss.results import DecoderStats, PointResult


def rate(label: str, d: int, p: float) -> float:
    return {"mle": 0.05, "avg": 0.06, "naive": 0.09}[label]


def _ratios(tmp_path: Path, m: int, trials: int, shots: int) -> tuple[np.ndarray, ...]:
    cfg = config_dict(decoders=("mle", "avg"), distances=(3,), p=(0.01,))
    log_r, se_paired, se_indep = [], [], []
    for k in range(trials):
        result = simulate(cfg, rate, shots, 100 + k, m=m, concentration=1.0, correlation=0.8)
        path = write(result, tmp_path / f"r{m}_{k}.json")
        a, b = (load_results(path).select(decoder=x)[0] for x in ("mle", "avg"))
        paired = compare_records(a, b)
        assert paired.paired and paired.cov > 0
        indep = compare_records(a, b.__class__(**{**_fields(b), "file": "elsewhere"}))
        assert not indep.paired and indep.cov == 0
        log_r.append(math.log(paired.value))
        se_paired.append(paired.se_log)
        se_indep.append(indep.se_log)
    return np.array(log_r), np.array(se_paired), np.array(se_indep)


def _fields(rec: object) -> dict[str, object]:
    return {name: getattr(rec, name) for name in rec.__dataclass_fields__}  # type: ignore[attr-defined]


@pytest.mark.parametrize("m", [1, 4])
def test_paired_ratio_se_matches_monte_carlo(tmp_path: Path, m: int) -> None:
    log_r, se_paired, se_indep = _ratios(tmp_path, m, trials=150, shots=8000)
    empirical = log_r.std(ddof=1)
    # The std of a 150-sample std has a relative error of ~6 %.
    assert np.mean(se_paired) == pytest.approx(empirical, rel=0.2)
    assert np.mean(se_indep) > 1.3 * empirical  # ignoring the pairing overstates the error
    truth = math.log(rate("mle", 3, 0.01) / rate("avg", 3, 0.01))
    coverage = np.mean(np.abs(log_r - truth) <= 1.96 * se_paired)
    assert 0.88 <= coverage <= 1.0


def test_pair_orientation_and_mcnemar(tmp_path: Path) -> None:
    cfg = config_dict(decoders=("mle", "avg", "naive"), distances=(3, 5), p=(0.01, 0.02))
    write(simulate(cfg, rate, 5000, 1), tmp_path / "r.json")
    ds = load_results(tmp_path)
    a, b = ds.select(decoder="mle", d=3, p_index=0)[0], ds.select(decoder="avg", d=3, p_index=0)[0]
    ab, ba = pair_stats(a, b), pair_stats(b, a)
    assert ab is not None and ba is not None
    assert (ab.a_only, ab.b_only) == (ba.b_only, ba.a_only) and ab.sum_ka_kb == ba.sum_ka_kb
    assert pair_stats(a, a) is None
    other = ds.select(decoder="avg", d=5, p_index=0)[0]
    assert pair_stats(a, other) is None  # different point
    x, y = compare_records(a, b), compare_records(b, a)
    assert x.value == pytest.approx(1 / y.value) and x.se_log == pytest.approx(y.se_log)
    assert x.test is not None and y.test is not None and x.test.p_exact == y.test.p_exact
    assert x.test.a_only == ab.a_only
    rows = [c.row() for c in compare(ds, "mle", {"decoder": "avg"})]
    assert len(rows) == 4 and all(r["paired"] and r["mcnemar_p"] is not None for r in rows)
    assert rows[0]["a"] == "mle" and rows[0]["b"] == "avg" and "setup" in rows[0]


def test_per_round_ratio() -> None:
    cfg = config_dict(decoders=("mle", "avg"), distances=(5,), p=(0.01,))
    result = simulate(cfg, rate, 20_000, 2)
    from atomloss.analysis.dataset import Dataset, _file_records

    records: list = []
    _file_records(result, Path("x.json"), records, [])
    a, b = Dataset(records).select(decoder="mle")[0], Dataset(records).select(decoder="avg")[0]
    plain, per = compare_records(a, b), compare_records(a, b, per_round=True)
    expected = per_round_rate(a.ler, a.rounds) / per_round_rate(b.ler, b.rounds)
    assert per.value == pytest.approx(expected)
    # For small P, ε ≈ P/R: nearly the same ratio and error.
    assert per.value == pytest.approx(plain.value, rel=0.05)
    assert per.se_log == pytest.approx(plain.se_log, rel=0.1)


def test_match_across_files_and_ambiguity(tmp_path: Path) -> None:
    for label in ("mle", "avg"):  # one decoder per file, same setup
        cfg = config_dict(decoders=(label,), distances=(3, 5))
        write(simulate(cfg, rate, 4000, 3 if label == "mle" else 4), tmp_path / f"{label}.json")
    ds = load_results(tmp_path)
    pairs, missing_a, missing_b = match(ds, "mle", "avg")
    assert len(pairs) == 6 and missing_a == missing_b == 0
    results = compare(ds, "mle", "avg")
    assert all(not c.paired and c.test is None for c in results)
    assert results[0].info["variant"] == "MIDSWAP" and "decoder" not in results[0].info
    _, missing_a, _ = match(ds, "mle", {"decoder": "avg", "d": 3})
    assert missing_a == 3
    with pytest.raises(ValueError, match="several records"):
        match(ds, {"variant": "MIDSWAP"}, "avg", on=("d", "p"))


def test_zero_errors_give_infinite_interval(tmp_path: Path) -> None:
    cfg = config_dict(decoders=("mle", "avg"), distances=(3,), p=(0.01,))
    result = simulate(cfg, lambda label, d, p: 0.0 if label == "mle" else 0.1, 1000, 1)
    write(result, tmp_path / "r.json")
    (c,) = compare(load_results(tmp_path), "mle", "avg")
    assert c.value == 0.0 and c.se_log == math.inf and c.ci == (0.0, math.inf)


def test_timeout_bounds(tmp_path: Path) -> None:
    cfg = config_dict(distances=(3,), p=(0.01, 0.02))
    stats = [
        DecoderStats(patterns=100, m=1, shots=100, errors=10, sum_sq=10, solver_timeouts=3),
        DecoderStats(patterns=100, m=1, shots=100, errors=2, sum_sq=2, hard_timeouts=5),
    ]
    points = [
        PointResult(d=3, p=p, p_index=j, rounds=9, status="done", decoders={"mle": s})
        for j, (p, s) in enumerate(zip((0.01, 0.02), stats, strict=True))
    ]
    write(make_result(cfg, points), tmp_path / "r.json")
    ds = load_results(tmp_path)
    first, second = (timeout_bounds(r) for r in ds)
    assert (first.lo, first.hi, first.timeouts) == (0.07, 0.13, 3)
    assert (second.lo, second.hi, second.fraction) == (0.0, 0.07, 0.05)
    assert first.eps_lo == pytest.approx(per_round_rate(0.07, 9))
    assert first.eps_lo < first.eps < first.eps_hi
    assert len(timeouts(ds, only_nonzero=True)) == 2
    row = first.row()
    assert row["timeouts"] == 3 and row["ler_hi"] == 0.13
