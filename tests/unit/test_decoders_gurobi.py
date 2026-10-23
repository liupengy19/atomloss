"""atomloss.decoders.gurobi: parity MILP vs brute force, status contract, Env handling, session loop.

Everything except the import check needs a Gurobi license (marker ``gurobi``; the
``gurobi_env`` fixture skips without one).
"""

from __future__ import annotations

import itertools
import math
import subprocess
import sys
from functools import cache

import numpy as np
import pytest
import scipy.sparse as sp
import stim

from atomloss.config.decoders import EnvelopeMLEConfig
from atomloss.decoders.base import ProblemView, ShotInputs, Status
from atomloss.decoders.dem import SparseDEM, csc_from_columns

gp = pytest.importorskip("gurobipy")
gurobi = pytest.importorskip("atomloss.decoders.gurobi")
ParityMilp = gurobi.ParityMilp
SolverParams = gurobi.SolverParams
MilpInfeasibleError = gurobi.MilpInfeasibleError
solve_parity_milp = gurobi.solve_parity_milp

EXACT = SolverParams(mip_gap=0.0)


def brute_force(milp) -> tuple[float, set[bool]]:
    """Minimum objective and the set of optimal predictions (inf, {} if infeasible)."""
    a_x = milp.a_x.toarray().astype(np.int64)
    n_x = a_x.shape[1]
    groups = []
    a_y = np.zeros((a_x.shape[0], 0), dtype=np.int64)
    if milp.a_y is not None:
        a_y = milp.a_y.toarray().astype(np.int64)
        groups = [range(lo, hi) for lo, hi in itertools.pairwise(milp.group_ptr.tolist())]
    best, preds = math.inf, set()
    s = milp.syndrome.astype(np.int64)
    for bits in itertools.product((0, 1), repeat=n_x):
        x = np.array(bits, dtype=np.int64)
        base_syn = a_x @ x
        base_cost = float(milp.c @ x)
        base_obs = int(milp.o_x.astype(np.int64) @ x)
        for choice in itertools.product(*groups):
            syn, cost, obs = base_syn.copy(), base_cost, base_obs
            for j in choice:
                syn = syn + a_y[:, j]
                cost += float(milp.w[j])
                obs += int(milp.o_y[j])
            if np.array_equal(syn % 2, s):
                if cost < best - 1e-9:
                    best, preds = cost, {bool(obs % 2)}
                elif abs(cost - best) <= 1e-9:
                    preds.add(bool(obs % 2))
    return best, preds


def random_milp(rng: np.random.Generator):
    d = int(rng.integers(2, 6))
    n_groups = int(rng.integers(0, 3))
    sizes = rng.integers(1, 4, size=n_groups)
    n_x = int(rng.integers(1, 15 - int(sizes.sum())))
    weights = np.array([-0.5, 0.0, 0.5, 1.0, 1.0, 2.0, 0.25])  # repeated values: ties
    a_x = sp.csc_array((rng.random((d, n_x)) < 0.4).astype(np.uint8))
    kw = {}
    if n_groups:
        n_y = int(sizes.sum())
        kw = {
            "a_y": sp.csc_array((rng.random((d, n_y)) < 0.4).astype(np.uint8)),
            "w": rng.choice(weights, size=n_y),
            "o_y": rng.random(n_y) < 0.5,
            "group_ptr": np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        }
    return ParityMilp(
        syndrome=rng.random(d) < 0.5,
        a_x=a_x,
        c=rng.choice(weights, size=n_x),
        o_x=rng.random(n_x) < 0.5,
        **kw,
    )


@pytest.mark.gurobi
def test_brute_force_agreement(gurobi_env) -> None:
    rng = np.random.default_rng(2024)
    solved = infeasible = ties = 0
    for _ in range(250):
        milp = random_milp(rng)
        assert milp.num_x + milp.num_y <= 14
        best, preds = brute_force(milp)
        if math.isinf(best):
            with pytest.raises(MilpInfeasibleError, match="syndrome weight"):
                solve_parity_milp(milp, EXACT, env=gurobi_env)
            infeasible += 1
            continue
        sol = solve_parity_milp(milp, EXACT, env=gurobi_env)
        assert sol.status is Status.OK and not sol.use_fallback
        assert abs(sol.objective - best) <= 1e-7
        assert sol.prediction in preds
        ties += len(preds) == 2
        # the incumbent is a feasible assignment with that objective
        syn = milp.a_x.toarray().astype(int) @ sol.x
        cost = float(milp.c @ sol.x)
        if milp.a_y is not None:
            syn = syn + milp.a_y.toarray().astype(int) @ sol.y
            cost += float(milp.w @ sol.y)
            for lo, hi in itertools.pairwise(milp.group_ptr.tolist()):
                assert sol.y[lo:hi].sum() == 1
        np.testing.assert_array_equal(syn % 2, milp.syndrome)
        assert abs(cost - sol.objective) <= 1e-7
        solved += 1
    assert solved > 100 and infeasible > 10 and ties > 5


@cache
def hard_instance(seed: int):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.02,
        before_measure_flip_probability=0.02,
        after_reset_flip_probability=0.02,
    )
    dem = circuit.detector_error_model()
    sparse = SparseDEM.from_stim(dem, 0)
    det, _, _ = dem.compile_sampler(seed=3).sample(seed + 1)
    return ParityMilp(det[seed], sparse.H, sparse.weights(), sparse.obs)


@pytest.mark.gurobi
def test_status_contract(gurobi_env) -> None:
    milp = hard_instance(0)
    exact = solve_parity_milp(milp, EXACT, env=gurobi_env)
    assert exact.status is Status.OK and exact.gurobi_status == gp.GRB.OPTIMAL
    assert exact.bound == pytest.approx(exact.objective)
    # TimeLimit 1e-3: a solver timeout, with or without an incumbent, never an exception
    quick = solve_parity_milp(milp, SolverParams(time_limit=1e-3), env=gurobi_env)
    assert quick.gurobi_status == gp.GRB.TIME_LIMIT
    if quick.solcount:
        assert quick.status is Status.TIMEOUT_INCUMBENT and quick.prediction is not None
        assert not quick.use_fallback
    else:
        assert quick.status is Status.TIMEOUT_NO_INCUMBENT and quick.use_fallback
        assert quick.prediction is None and math.isnan(quick.objective) and quick.x is None
    # deterministic limits
    none = solve_parity_milp(
        milp, SolverParams().with_params(IterationLimit=0, Heuristics=0, Presolve=0), env=gurobi_env
    )
    assert none.status is Status.TIMEOUT_NO_INCUMBENT and none.use_fallback and none.solcount == 0
    one = solve_parity_milp(milp, SolverParams().with_params(SolutionLimit=1), env=gurobi_env)
    assert one.status is Status.TIMEOUT_INCUMBENT and one.solcount >= 1 and not one.use_fallback
    assert one.objective >= exact.objective - 1e-9
    statuses = set()
    for seed in range(3):  # WorkLimit: deterministic, incumbent or not depending on the shot
        work = solve_parity_milp(hard_instance(seed), SolverParams(work_limit=1e-4), env=gurobi_env)
        assert work.status is Status.WORK_LIMIT and work.gurobi_status == gp.GRB.WORK_LIMIT
        assert work.use_fallback == (work.solcount == 0)
        statuses.add(work.solcount > 0)
    assert statuses == {True, False}
    # in-process deadline -> terminate() -> HARD_TIMEOUT, always the fallback
    hard = solve_parity_milp(milp, SolverParams(hard_timeout=1e-4), env=gurobi_env)
    assert hard.status is Status.HARD_TIMEOUT and hard.gurobi_status == gp.GRB.INTERRUPTED
    assert hard.use_fallback
    relaxed = solve_parity_milp(milp, SolverParams(mip_gap=0.0, hard_timeout=600), env=gurobi_env)
    assert relaxed.status is Status.OK and relaxed.objective == pytest.approx(exact.objective)


@pytest.mark.gurobi
def test_unexplained_interrupt_is_keyboard_interrupt(gurobi_env) -> None:
    del gurobi_env
    with pytest.raises(KeyboardInterrupt):
        gurobi._status(gp.GRB.INTERRUPTED, 0, False, hard_instance(0))


def test_validation() -> None:
    a = sp.csc_array(np.eye(3, dtype=np.uint8))
    ok = ParityMilp(np.zeros(3, bool), a, np.ones(3), np.zeros(3, bool))
    ok.validate()
    with pytest.raises(ValueError):
        ParityMilp(np.zeros(2, bool), a, np.ones(3), np.zeros(3, bool)).validate()
    with pytest.raises(ValueError):
        ParityMilp(np.zeros(3, bool), a, np.ones(3), np.zeros(3, bool), w=np.ones(1)).validate()
    with pytest.raises(ValueError, match="non-empty"):
        ParityMilp(
            np.zeros(3, bool),
            a,
            np.ones(3),
            np.zeros(3, bool),
            a,
            np.ones(3),
            np.zeros(3, bool),
            np.array([0, 0, 3]),
        ).validate()


@pytest.mark.gurobi
def test_solver_params(gurobi_env) -> None:
    cfg = EnvelopeMLEConfig(time_limit=5.0, mip_gap=0.02, work_limit=3.0, gurobi_params={"Seed": 3})
    params = SolverParams.from_config(cfg)
    assert params == SolverParams(5.0, 0.02, 3.0, 120.0, (("Seed", 3),))
    assert params.with_params(Seed=4, Cuts=2).gurobi_params == (("Seed", 4), ("Cuts", 2))
    with gp.Model(env=gurobi_env) as model:
        params.apply(model)
        assert model.Params.TimeLimit == 5.0 and model.Params.MIPGap == 0.02
        assert model.Params.WorkLimit == 3.0 and model.Params.Seed == 3
    with gp.Model(env=gurobi_env) as model:
        SolverParams().apply(model)
        assert math.isinf(model.Params.WorkLimit)


def test_unknown_gurobi_parameter_fails_at_prepare_time() -> None:
    """A misspelt parameter is rejected when the params are built (in the parent, no Env), not
    by the first solve in every worker; Gurobi names are case-insensitive."""
    with pytest.raises(ValueError, match="'Cut'"):
        SolverParams.from_config(EnvelopeMLEConfig(gurobi_params={"Cut": 1}))
    with pytest.raises(ValueError, match="'Cutz'"):
        SolverParams().with_params(Cutz=0)
    params = SolverParams.from_config(EnvelopeMLEConfig(gurobi_params={"cuts": 0, "THREADS": 1}))
    assert params.gurobi_params == (("cuts", 0), ("THREADS", 1))


@pytest.mark.gurobi
def test_env_is_persistent_per_process(gurobi_env, monkeypatch: pytest.MonkeyPatch) -> None:
    del gurobi_env
    env = gurobi.get_env()
    assert gurobi.get_env() is env
    milp = hard_instance(1)
    first = solve_parity_milp(milp, EXACT)
    assert gurobi.get_env() is env and solve_parity_milp(milp, EXACT).objective == first.objective
    real = gurobi.os.getpid()
    monkeypatch.setattr(gurobi.os, "getpid", lambda: real + 1)  # as seen by a forked child
    child = gurobi.get_env()
    assert child is not env and gurobi.get_env() is child
    gurobi.close_env()
    monkeypatch.undo()
    env.dispose()
    assert gurobi._ENV.env is None


def test_no_env_at_import() -> None:
    code = (
        "import atomloss.decoders.gurobi as g, gurobipy; "
        "assert g._ENV.env is None and g._ENV.pid is None; print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ok"


# --- MilpSession -------------------------------------------------------------------------------


class RecordingFallback:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def predict(self, det: np.ndarray) -> np.ndarray:
        self.calls.append(len(det))
        return np.ones(len(det), dtype=np.bool_)


A_X = csc_from_columns([[0], [0, 1], [1, 2], [2, 3], [3]], 4)  # a repetition-code chain
C = np.array([1.0, 1.2, 1.1, 0.9, 1.3])
O_X = np.array([True, False, False, False, False])
PATTERNS = {0: ([[], [1, 2]], [0.1, 0.4], [False, True]), 1: ([[3], []], [0.2, 0.3], [True, False])}


class ToySession(gurobi.MilpSession):
    def build(self, inputs: ShotInputs, k: int):
        blocks, w, o, sizes = [], [], [], []
        for m in inputs.heralds(k, candidates_only=True).tolist():
            cols, weights, flips = PATTERNS[m]
            blocks.append(csc_from_columns(cols, 4))
            w += weights
            o += flips
            sizes.append(len(cols))
        if not blocks:
            return ParityMilp(inputs.det[k], A_X, C, O_X)
        return ParityMilp(
            inputs.det[k],
            A_X,
            C,
            O_X,
            sp.hstack(blocks, format="csc"),
            np.array(w),
            np.array(o, dtype=bool),
            np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64),
        )


def toy_batch():
    from atomloss.loss.batch import ShotBatch

    det = np.array(
        [[0, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1], [0, 0, 0, 0]],
        dtype=np.uint8,
    )
    her = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 1, 1], [0, 0, 0], [1, 1, 0]], np.uint8)
    pack = lambda a: np.packbits(a.T, axis=1, bitorder="little")  # noqa: E731
    obs = np.zeros((6, 1), dtype=np.uint8)
    return ShotBatch(det=pack(det), obs=pack(obs), herald=pack(her), n_patterns=6, m=1)


VIEW = ProblemView(np.arange(4), 0, 4, 3, np.array([True, True, False]))


@pytest.mark.gurobi
def test_session_loop(gurobi_env) -> None:
    del gurobi_env
    fallback = RecordingFallback()
    session = ToySession(VIEW, EXACT, fallback)
    batch = toy_batch()
    seen: list[int] = []
    result = session.decode(batch, hard_timeout=[4], on_shot=seen.append)
    assert seen == [1, 2, 3, 5]  # trivial shot 0 and killed shot 4 are not solved
    np.testing.assert_array_equal(
        result.status,
        [Status.OK, Status.OK, Status.OK, Status.FLAG_NO_CANDIDATE, Status.HARD_TIMEOUT, Status.OK],
    )
    assert result.objective is not None and result.objective[0] == 0.0
    assert math.isnan(result.objective[4]) and fallback.calls == [1] and result.pred[4]
    assert not result.pred[0]
    from atomloss.decoders.base import shot_inputs

    inputs = shot_inputs(VIEW, batch)
    for k in (1, 2, 3, 5):
        best, preds = brute_force(session.build(inputs, k))
        assert result.objective[k] == pytest.approx(best)
        assert bool(result.pred[k]) in preds
    sub = session.decode(batch, np.array([5, 1]))
    np.testing.assert_array_equal(sub.pred, result.pred[[5, 1]])
    np.testing.assert_array_equal(sub.status, result.status[[5, 1]])
    assert result.seconds > 0 and session.env is gurobi.get_env()
    session.close()


@pytest.mark.gurobi
def test_session_falls_back_without_incumbent(gurobi_env) -> None:
    del gurobi_env
    fallback = RecordingFallback()
    params = SolverParams().with_params(IterationLimit=0, Heuristics=0, Presolve=0)
    result = ToySession(VIEW, params, fallback).decode(toy_batch())
    assert result.status[0] == Status.OK and not result.pred[0]  # trivial: no solve
    # no iterations, no heuristics: no incumbent -> fallback (RecordingFallback predicts True)
    np.testing.assert_array_equal(result.status[1:], Status.TIMEOUT_NO_INCUMBENT)
    assert result.pred[1:].all() and fallback.calls == [5]  # one batched fallback call


@pytest.mark.gurobi
def test_session_fallback_has_no_objective(gurobi_env, monkeypatch: pytest.MonkeyPatch) -> None:
    """A deadline hit with an incumbent still uses the fallback, and reports no objective (the
    incumbent's would not belong to the prediction)."""
    del gurobi_env

    def deadline_with_incumbent(milp: ParityMilp, params: SolverParams, **_: object):
        x = np.zeros(milp.num_x, dtype=np.bool_)
        return gurobi.MilpSolution(
            Status.HARD_TIMEOUT, gp.GRB.INTERRUPTED, False, 3.0, 2.0, 1, 0.1, 0.1, x, None
        )

    monkeypatch.setattr(gurobi, "solve_parity_milp", deadline_with_incumbent)
    fallback = RecordingFallback()
    result = ToySession(VIEW, EXACT, fallback).decode(toy_batch(), [0, 1, 4])
    np.testing.assert_array_equal(
        result.status, [Status.OK, Status.HARD_TIMEOUT, Status.HARD_TIMEOUT]
    )
    assert result.objective is not None and result.objective[0] == 0.0
    assert np.isnan(result.objective[1:]).all() and result.pred[1:].all()
    assert fallback.calls == [2]


@pytest.mark.gurobi
def test_objective_is_the_rounded_incumbent(gurobi_env) -> None:
    """``objective`` is c.x + w.y of the returned (rounded) solution, correctly rounded."""
    rng = np.random.default_rng(7)
    solved = 0
    for _ in range(40):
        milp = random_milp(rng)
        try:
            sol = solve_parity_milp(milp, EXACT, env=gurobi_env)
        except MilpInfeasibleError:
            continue
        assert sol.x is not None and sol.y is not None
        terms = milp.c[sol.x].tolist() + ([] if milp.w is None else milp.w[sol.y].tolist())
        assert sol.objective == math.fsum(terms)
        solved += 1
    assert solved > 20


@pytest.mark.gurobi
def test_session_infeasible_raises_with_context(gurobi_env) -> None:
    del gurobi_env

    class Broken(ToySession):
        def build(self, inputs: ShotInputs, k: int):
            return ParityMilp(inputs.det[k], A_X[:, :1], C[:1], O_X[:1])

    with pytest.raises(MilpInfeasibleError, match="batch shot 1, heralded measurements"):
        Broken(VIEW, EXACT, RecordingFallback()).decode(toy_batch(), [0, 1])
