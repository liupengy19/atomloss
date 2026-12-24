"""Check the released per-point counts against the campaign and the paper's paired ratios."""

import csv
import importlib
import statistics
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import scipy.sparse as sp

from atomloss.analysis.per_round import per_round_rate
from atomloss.config.spec import expand, load_spec
from atomloss.decoders.base import Status

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks" / "belief_matching"


def rows(name: str) -> list[dict[str, str]]:
    with (BASE / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def key(row: dict[str, str]) -> tuple[str, str, int, float, float]:
    return row["study"], row["circuit"], int(row["d"]), float(row["eta"]), float(row["p"])


def test_milp_retry_checks_the_incumbent(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gurobipy")
    from atomloss.decoders.gurobi import MilpSolution, ParityMilp

    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    replay = importlib.import_module("replay_belief_matching")
    model = ParityMilp(
        syndrome=np.array([True, True]),
        a_x=sp.csc_array(np.eye(2, dtype=bool)),
        c=np.array([0.25, 1.0]),
        o_x=np.array([True, False]),
        a_y=sp.csc_array(np.eye(2, dtype=bool)),
        w=np.array([1.0, 2.0]),
        o_y=np.array([False, False]),
        group_ptr=np.array([0, 2]),
    )
    sol = MilpSolution(
        Status.OK,
        2,
        True,
        2.25,
        2.25,
        1,
        0.0,
        0.0,
        np.array([True, False]),
        np.array([False, True]),
    )
    replay.check_witness(model, sol)
    for changed, reason in [
        (replace(sol, x=None), "incumbent"),
        (replace(sol, y=np.ones(2, dtype=bool)), "one-hot"),
        (replace(sol, x=np.ones(2, dtype=bool)), "parity"),
        (replace(sol, prediction=False), "observable"),
        (replace(sol, objective=0.25), "objective"),
    ]:
        with pytest.raises(RuntimeError, match=reason):
            replay.check_witness(model, changed)


def test_milp_retry_limits_preserve_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("gurobipy")
    from atomloss.decoders import gurobi

    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    replay = importlib.import_module("replay_belief_matching")
    prepared = Mock()
    prepared.open.return_value.params = gurobi.SolverParams(mip_gap=0.001)
    monkeypatch.setattr(replay, "_prepared", prepared, raising=False)
    monkeypatch.setattr(replay, "_inputs", [object()], raising=False)
    solve = Mock()
    solve.return_value.status = Status.TIMEOUT_INCUMBENT
    monkeypatch.setattr(gurobi, "solve_parity_milp", solve)
    with pytest.raises(RuntimeError, match="exhausted"):
        replay._solve((0, 0))
    params = [call.args[1] for call in solve.call_args_list]
    assert [p.time_limit for p in params] == [300, 1200, 10_800]
    assert all(p.mip_gap == 0.001 and p.hard_timeout > p.time_limit for p in params)


def test_comparisons_and_sweeps_cover_the_generated_points() -> None:
    expected = Counter()
    comparators = {
        "ebp_or_rt_av1": "ip",
        "ebp_z1_rt_av1": "z1",
        "ebp_rt_av1_uf": "uf",
        "envelope_mle": "milp",
    }
    for _, cfg in expand(load_spec(ROOT / "specs/belief_matching.toml")):
        study = str(cfg.meta.tags["study"])
        circuit = str(cfg.meta.tags["circuit"])
        eta = float(cfg.meta.tags["loss_share"])
        for pt in cfg.points():
            if study in {"near", "tail"}:
                expected[study, circuit, pt.d, eta, pt.p, "sweep"] += 1
                continue
            for name in cfg.decoders:
                if name in comparators:
                    group = "higher" if study.startswith("higher") else "fixed"
                    expected[group, circuit, pt.d, eta, pt.p, comparators[name]] += 1
    paired = rows("paired")
    sweep = rows("sweep")
    assert len(paired) == 105 and len(sweep) == 354
    observed = Counter((*key(r), r["comparator"]) for r in paired)
    observed.update(
        (r["part"], r["circuit"], int(r["d"]), float(r["eta"]), float(r["p"]), "sweep")
        for r in sweep
    )
    assert observed == expected
    for r in sweep:
        for label in ("bmpe", "em"):
            assert int(r[f"{label}_failures"]) / int(r[f"{label}_shots"]) == float(
                r[f"{label}_ler"]
            )


def test_two_shot_histograms_and_solver_records(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    bm = importlib.import_module("belief_matching")
    paired = rows("paired")
    solver = rows("solver")
    assert len(solver) == 45
    checks = {key(r): r for r in solver}
    margins = {}
    for r in paired:
        n = int(r["shots"])
        assert n == (24576 if r["study"] == "higher" and int(r["d"]) >= 11 else 100000)
        hist = np.array([int(r[k]) for k in bm.BINS]).reshape((3, 3, 3))
        assert hist.sum() * 2 == n and hist.min() >= 0
        common = hist.sum(axis=1)
        assert np.array_equal(common, margins.setdefault(key(r), common))
        if r["comparator"] == "milp":
            s = checks.pop(key(r))
            assert int(s["success"]) + int(s["trivial"]) == n == int(s["shots"])
            assert int(s["limits"]) == int(s["fallback"]) == 0
            assert int(s["changed_predictions"]) <= int(s["original_limits"])
            assert 0 <= float(s["max_rel_gap"]) <= 0.001
            assert float(s["max_objective_delta"]) < 1e-7
            assert int(s["bmpe_only"]) + int(s["both"]) == int(r["bmpe_errors"])
            assert int(s["milp_only"]) + int(s["both"]) == int(r["comparator_errors"])
    assert not checks
    recovered = list(bm.summaries(paired))
    assert len(recovered) == 105
    for r in recovered:
        eps = per_round_rate(r["comparator_errors"] / r["shots"], 3 * int(r["d"]))
        assert r["comparator_eps"] == pytest.approx(eps)
    d5 = [
        r
        for r in recovered
        if r["comparator"] == "milp" and r["study"] == "fixed" and r["d"] == "5"
    ]
    ratios = [r["bmpe_over_comparator"] for r in d5]
    assert len(d5) == 6 and (round(min(ratios), 2), round(max(ratios), 2)) == (1.21, 1.74)
    assert (
        round(min(r["gap_closed"] for r in d5), 4),
        round(max(r["gap_closed"] for r in d5), 4),
    ) == (0.7344, 0.9432)
    pooled = list(bm.summaries([r for r in paired if r["comparator"] == "milp"], pooled=True))
    assert len(pooled) == 15
    summaries = {(r["study"], r["circuit"], r["d"]): r for r in pooled}
    for point, expected in [
        (("fixed", "memory", "13"), (1.87123, 1.60928, 2.19461)),
        (("fixed", "transversal", "11"), (6.53198, 4.87230, 9.42282)),
        (("higher", "memory", "13"), (1.16327, 1.03916, 1.30097)),
    ]:
        ratio = [summaries[point]["bmpe_over_comparator" + s] for s in ("", "_lo95", "_hi95")]
        assert ratio == pytest.approx(expected, abs=5e-6)


def test_paired_milp_gap_changes() -> None:
    current = {key(r): r for r in rows("paired") if r["comparator"] == "milp"}
    bins = ("delta_neg2", "delta_neg1", "delta_0", "delta_pos1", "delta_pos2")
    for r in rows("milp_gap"):
        target = current.pop(key(r))
        n = int(r["shots"])
        assert r["shots"] == target["shots"]
        assert r["milp_0p1pct_errors"] == target["comparator_errors"]
        change = int(r["milp_0p1pct_errors"]) - int(r["milp_1pct_errors"])
        assert int(r["introduced"]) - int(r["fixed"]) == change
        assert int(r["introduced"]) + int(r["fixed"]) == int(r["changed"])
        hist = np.array([int(r[b]) for b in bins])
        assert hist.min() >= 0 and 2 * hist.sum() == n
        assert hist @ np.arange(-2, 3) == change
        assert float(r["change_pp"]) == pytest.approx(100 * change / n)
        family = 2 if r["study"] == "higher" else int(r["circuit"] == "transversal")
        rng = np.random.default_rng([20261223, family, int(r["d"]), round(10 * float(r["eta"]))])
        draws = rng.multinomial(n // 2, hist / (n // 2), size=4000)
        bounds = np.quantile(100 * (draws @ np.arange(-2, 3)) / n, [0.025, 0.975])
        assert bounds == pytest.approx([float(r["change_pp_lo95"]), float(r["change_pp_hi95"])])
    assert not current


def test_sweep_bootstrap_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    sweep = importlib.import_module("sweep_belief_matching")
    first = [r for r in rows("sweep_loops") if r["loop"] == "0"]
    assert len(first) == 354
    for (_, cfg, pt), row in zip(sweep.sweep_grid(), first, strict=True):
        tags = cfg.meta.tags
        assert (tags["circuit"], tags["study"], tags["loss_share"], pt.d, pt.p) == (
            row["circuit"],
            row["part"],
            float(row["eta"]),
            int(row["d"]),
            float(row["p"]),
        )


def test_timing_units_and_backend_medians() -> None:
    def point(row: dict[str, str]) -> tuple[str, int, float, float]:
        return row["circuit"], int(row["d"]), float(row["eta"]), float(row["p"])

    archived = rows("timings")
    release = rows("backend_timings")
    expected = {
        point(r)
        for r in rows("paired")
        if r["comparator"] == "ip" and int(r["d"]) <= (11 if r["circuit"] == "memory" else 9)
    }
    assert len(archived) == len(release) == len(expected) == 24
    assert {point(r) for r in archived} == {point(r) for r in release} == expected
    for r in archived:
        assert r["em"] == "em_pub"
        for label in ["em", "bmpe"]:
            per_round = float(r[label + "_ms_shot"]) / (3 * int(r["d"]))
            assert per_round > 0 and float(r[label + "_ms_round"]) == pytest.approx(per_round)
        assert float(r["bmpe_over_em"]) == pytest.approx(
            float(r["bmpe_ms_shot"]) / float(r["em_ms_shot"])
        )
    bmpe = {point(r): float(r["bmpe_ms_shot"]) for r in archived if r["d"] == "5"}
    milp = rows("milp_timings")
    assert len(milp) == 6 and {point(r) for r in milp} == set(bmpe)
    for r in milp:
        assert [int(r[k]) for k in ("seed", "warmup", "shots", "repeat")] == [21, 20, 200, 2]
        assert float(r["mip_gap"]) == 0.001
        assert float(r["bmpe_ms_shot"]) == bmpe[point(r)]
        ms = statistics.median([float(r["milp_1"]), float(r["milp_2"])])
        control = statistics.median([float(r["control_1"]), float(r["control_2"])])
        assert float(r["milp_ms_shot"]) == ms > 0
        assert float(r["control_1pct_ms_shot"]) == control > 0
        assert float(r["milp_ms_round"]) == pytest.approx(ms / 15)
        assert float(r["milp_over_bmpe"]) == pytest.approx(ms / bmpe[point(r)])
        assert float(r["milp_over_control"]) == pytest.approx(ms / control)
    for r in release:
        assert r["pymatching"] == "2.4.0+atomloss.1"
        assert [int(r[k]) for k in ("seed", "warmup", "shots", "repeat")] == [21, 100, 1000, 3]
        for label in ["rebuild", "inplace"]:
            runs = [float(r[f"{label}_{j}"]) for j in range(1, 4)]
            assert min(runs) > 0 and float(r[label + "_ms_shot"]) == statistics.median(runs)
        assert float(r["speedup"]) == pytest.approx(
            float(r["rebuild_ms_shot"]) / float(r["inplace_ms_shot"])
        )


@pytest.mark.slow
def test_recover_sweeps_and_crossings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    sweep = importlib.import_module("sweep_belief_matching")
    tables = sweep.analyze(rows("sweep_loops"))
    assert {k: len(v) for k, v in tables.items()} == {
        "sweep": 354,
        "crossings": 30,
        "crossing_ratios": 12,
    }
    for name, recovered in tables.items():
        for row, ref in zip(recovered, rows(name), strict=True):
            assert row.keys() == ref.keys()
            for k, v in row.items():
                if v is None:
                    assert ref[k] == ""
                elif isinstance(v, str):
                    assert ref[k] == v
                else:
                    assert v == pytest.approx(float(ref[k]), abs=1e-12, rel=1e-8)
