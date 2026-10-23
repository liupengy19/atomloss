"""atomloss.decoders.average_mle: averaged DEMs and per-shot DEMs vs a plain-Python reference
(dicts of mechanisms, one event and one herald at a time), the per-event DEMs, weights, MILPs vs
brute force and the session contract (the last two need Gurobi).

The loss rates are unequal (``loss`` != ``idle_loss``), so the per-measurement averages have
non-uniform event weights (the golden fixtures use equal rates).
"""

from __future__ import annotations

import itertools
import math
import pickle
from functools import cache

import numpy as np
import pytest

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import AverageMLEConfig
from atomloss.config.enums import Basis, Envelope, Experiment, Order, Variant
from atomloss.decoders.base import ProblemView, Status, shot_inputs
from atomloss.decoders.cache import PrepCache
from atomloss.decoders.dem import SparseDEM, logit_weights
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch
from atomloss.loss.model import Csr, flat_instructions

pytest.importorskip("gurobipy")
from atomloss.decoders import average_mle
from atomloss.decoders.average_mle import (
    AveragedDems,
    PreparedAverageMLE,
    average_measurement_dems,
)
from atomloss.decoders.gurobi import ParityMilp, SolverParams, solve_parity_milp

NOISE = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.004,
    idle_loss=0.0015,
    herald_flip=0.003,
)
# (experiment, detectors, observable): a memory problem and the transversal Z_1 problem
PROBLEMS = [
    (Experiment.MEMORY, (), ""),
    (Experiment.TRANSVERSAL_CNOT, ("Z_1",), "Z_1"),
]
EXACT = SolverParams(mip_gap=0.0)
Key = tuple[tuple[int, ...], bool]


@cache
def bundle(experiment: Experiment = Experiment.MEMORY, noise: NoiseRates = NOISE) -> CircuitBundle:
    bases = (Basis.Z,) if experiment is Experiment.MEMORY else (Basis.Z, Basis.Z)
    spec = CircuitSpec(
        variant=Variant.MIDSWAP,
        experiment=experiment,
        bases=bases,
        x_order=(Order.N0, Order.N3),
        z_order=(Order.Z0, Order.Z3),
    )
    return build_circuit(spec, 3, noise)


@cache
def problem(
    experiment: Experiment = Experiment.MEMORY,
    detectors: tuple[str, ...] = (),
    observable: str = "",
) -> LossProblem:
    return LossProblem.build(bundle(experiment), detectors, observable)


@cache
def prepared(
    experiment: Experiment = Experiment.MEMORY,
    detectors: tuple[str, ...] = (),
    observable: str = "",
) -> PreparedAverageMLE:
    cfg = AverageMLEConfig(detectors=detectors, observable=observable)
    return average_mle.prepare(problem(experiment, detectors, observable), cfg)


@cache
def batch(experiment: Experiment = Experiment.MEMORY) -> ShotBatch:
    return LossSampler(bundle(experiment).circuit, NOISE.herald_flip).sample(60, 2, seed=5)


# --- plain-Python reference ---------------------------------------------------------------------


def reference_measure_dem(p: LossProblem, rows: EventRows, m: int) -> dict[Key, float]:
    """Averaged DEM of measurement ``m``: every candidate event's rows scaled by ``p_e / sum p``,
    equal mechanisms folded with ``p1 + p2 - 2 p1 p2`` in event order."""
    events = p.model.measurement_to_loss.row(m).tolist()
    probs = [float(p.model.loss_prob[e]) for e in events]
    total_prob = sum(probs)
    this_dem: dict[Key, float] = {}
    for e, prob in zip(events, probs, strict=True):
        scaled = [
            (key, q * (prob / total_prob))
            for key, q in zip(rows.event_keys(e), rows.dem.p[rows.rows(e)].tolist(), strict=True)
        ]
        for key, p2 in scaled:
            if key in this_dem:
                p1 = this_dem[key]
                this_dem[key] = p1 + p2 - 2 * p1 * p2
            else:
                this_dem[key] = p2
    return this_dem


def reference_shot_dem(graphs: list[dict[Key, float]]) -> dict[Key, float]:
    """XOR combination of ``graphs``: ``(1 - prod (1 - 2 p)) / 2`` per mechanism, in list order."""
    if len(graphs) == 1:
        return graphs[0]
    edge_to_probs: dict[Key, list[float]] = {}
    for graph in graphs:
        for key, p in graph.items():
            edge_to_probs.setdefault(key, []).append(p)
    out = {}
    for key, probs in edge_to_probs.items():
        combined = 1.0
        for p in probs:
            combined = combined * (1 - 2 * p)
        out[key] = (1 - combined) * 0.5
    return out


def as_dict(dem: SparseDEM) -> dict[Key, float]:
    return dict(zip(dem.column_keys(), dem.p.tolist(), strict=True))


@pytest.mark.parametrize(("experiment", "detectors", "observable"), PROBLEMS)
def test_measurement_dems_match_reference(experiment, detectors, observable) -> None:
    p = problem(experiment, detectors, observable)
    dems = prepared(experiment, detectors, observable).dems
    rows = EventRows.build(p, Envelope.REMOVE_GATES)
    assert len(set(p.model.loss_prob.tolist())) == 2  # non-uniform event weights
    nonuniform = 0
    for m in range(p.num_measurements):
        want = reference_measure_dem(p, rows, m)
        got = dems.measurement_dem(m)
        assert got.column_keys() == list(want), m  # same mechanisms, same order
        np.testing.assert_array_equal(got.p, list(want.values()))  # bit-identical
        probs = p.model.loss_prob[p.model.measurement_to_loss.row(m)]
        nonuniform += len(set(probs.tolist())) > 1
    assert nonuniform > 10
    # union table: the Pauli DEM first (DEM order), then the other averaged mechanisms
    pauli = p.loss_free_dem()
    assert dems.num_pauli == pauli.num_errors
    keys = dems.union.column_keys()
    assert keys[: dems.num_pauli] == pauli.column_keys()
    np.testing.assert_array_equal(dems.union.p[: dems.num_pauli], pauli.p)
    assert not dems.union.p[dems.num_pauli :].any()
    assert len(set(keys)) == len(keys)
    assert set(keys[dems.num_pauli :]) == set(_entry_keys(dems)) - set(keys[: dems.num_pauli])


def _entry_keys(dems: AveragedDems) -> list[Key]:
    keys = dems.union.column_keys()
    return [keys[j] for j in dems.edge.tolist()]


@pytest.mark.parametrize(("experiment", "detectors", "observable"), PROBLEMS)
def test_shot_dems_match_reference(experiment, detectors, observable) -> None:
    p = problem(experiment, detectors, observable)
    dems = prepared(experiment, detectors, observable).dems
    rows = EventRows.build(p, Envelope.REMOVE_GATES)
    pauli = as_dict(p.loss_free_dem())
    keys = dems.union.column_keys()
    rng = np.random.default_rng(3)
    for size in [0, 1, 1, 2, 3, 5, 8, 12, 20]:
        heralds = np.sort(rng.choice(p.num_measurements, size=size, replace=False))
        measured = [reference_measure_dem(p, rows, m) for m in heralds]
        want = reference_shot_dem([pauli, *measured])
        cols, prob = dems.combine(heralds)
        assert np.all(np.diff(cols) > 0)
        got = {keys[j]: q for j, q in zip(cols.tolist(), prob.tolist(), strict=True)}
        assert got.keys() == want.keys()  # same mechanisms
        touched = set().union(*measured)
        for key, q in got.items():
            if key in touched:
                assert q == want[key]  # bit-identical
            else:  # untouched Pauli mechanisms keep their probability (reference: within an ulp)
                assert q == pauli[key] and q == pytest.approx(want[key], rel=1e-15)
    # no herald: the Pauli DEM as is
    cols, prob = dems.combine(np.zeros(0, dtype=np.int32))
    np.testing.assert_array_equal(cols, np.arange(dems.num_pauli))
    np.testing.assert_array_equal(prob, p.loss_free_dem().p)


def test_average_measurement_dems_by_hand() -> None:
    # events 0..4 with rows (mechanism id, p); measurement 0 <- {0, 1}, 1 <- {}, 2 <- {2, 3},
    # 3 <- {4} (probability 0)
    event_rows = [[(5, 0.5), (7, 0.5)], [(7, 0.5), (9, 0.25)], [(9, 0.5)], [(5, 0.5)], [(5, 0.5)]]
    event_ptr = np.cumsum([0] + [len(r) for r in event_rows])
    row_key = np.array([k for r in event_rows for k, _ in r])
    row_p = np.array([q for r in event_rows for _, q in r])
    m2l = Csr.from_lists([[0, 1], [], [2, 3], [4]])
    loss_prob = np.array([0.1, 0.3, 0.0, 0.2, 0.0])
    ptr, key, p = average_measurement_dems(event_ptr, row_key, row_p, m2l, loss_prob, num_keys=10)
    np.testing.assert_array_equal(ptr, [0, 3, 3, 4, 4])
    np.testing.assert_array_equal(key, [5, 7, 9, 5])
    w0, w1 = 0.1 / (0.1 + 0.3), 0.3 / (0.1 + 0.3)
    p7 = 0.5 * w0 + 0.5 * w1 - 2 * (0.5 * w0) * (0.5 * w1)
    np.testing.assert_array_equal(p, [0.5 * w0, p7, 0.25 * w1, 0.5])


def test_event_dems_randomise_every_lost_readout() -> None:
    """An event whose measurement enters a detector or the observable always has a non-empty DEM
    (the ``X_ERROR(0.5)`` before its measurement randomises the readout), and so has the average."""
    for experiment, detectors, observable in PROBLEMS:
        p = problem(experiment, detectors, observable)
        rows = EventRows.build(p, Envelope.REMOVE_GATES)
        dems = prepared(experiment, detectors, observable).dems
        visible = measurements_in_detectors(p)
        l2m = p.model.loss_to_measurement
        events = [e for e in range(p.num_loss) if len(l2m.row(e))]
        assert events and all(rows.reachable[events])
        checked = 0
        for e in events:
            if int(l2m.row(e)[0]) in visible:
                assert rows.counts()[e] > 0, e
                checked += 1
        assert checked == len(events) if not detectors else 0 < checked < len(events)
        has_candidate = p.model.measurement_to_loss.lengths() > 0
        for m in range(p.num_measurements):
            if has_candidate[m] and m in visible:
                assert dems.ptr[m + 1] > dems.ptr[m], m
        assert np.all((dems.p > 0) & (dems.p <= 0.5))


def measurements_in_detectors(p: LossProblem) -> set[int]:
    """Measurements referenced by a DETECTOR or by the problem's observable."""
    out: set[int] = set()
    num = 0
    for op in flat_instructions(p.circuit):
        if op.name == "DETECTOR" or (
            op.name == "OBSERVABLE_INCLUDE" and int(op.gate_args_copy()[0]) == p.obs_index
        ):
            out.update(num + t.value for t in op.targets_copy())
        num += op.num_measurements
    return out


def gf2_rank(columns: list[list[int]]) -> int:
    basis: dict[int, int] = {}
    for col in columns:
        v = sum(1 << d for d in col)
        while v:
            top = v.bit_length() - 1
            if top not in basis:
                basis[top] = v
                break
            v ^= basis[top]
    return len(basis)


@pytest.mark.parametrize(("experiment", "detectors", "observable"), PROBLEMS)
def test_pauli_dem_spans_every_syndrome(experiment, detectors, observable) -> None:
    """Full GF(2) rank: Pauli noise alone explains any syndrome, so the MILP is feasible."""
    dem = problem(experiment, detectors, observable).loss_free_dem()
    assert gf2_rank(dem.column_lists()) == dem.num_detectors


def test_prepare_registry_cache_and_pickle(tmp_path) -> None:
    cfg = AverageMLEConfig(time_limit=7.0, mip_gap=0.02, gurobi_params={"Seed": 1})
    store = PrepCache(tmp_path)
    first = prepare_decoder(LossProblem.build(bundle(), (), ""), cfg, cache=store)
    assert isinstance(first, PreparedAverageMLE) and first.kind == "milp"
    assert first.params == SolverParams(7.0, 0.02, 0.0, 120.0, (("Seed", 1),))
    assert len(store.entries("event_rows")) == 1

    def refuse(*_: object) -> list[object]:
        raise AssertionError("rows must come from the cache")

    again = average_mle.prepare(
        LossProblem.build(bundle(), (), ""), cfg, map_fn=refuse, cache=store
    )
    clone = pickle.loads(pickle.dumps(again))
    for other in (again, clone):
        assert other.dems.num_pauli == first.dems.num_pauli
        np.testing.assert_array_equal(other.dems.edge, first.dems.edge)
        np.testing.assert_array_equal(other.dems.p, first.dems.p)
        np.testing.assert_array_equal(other.dems.union.H.toarray(), first.dems.union.H.toarray())
    assert len(pickle.dumps(first)) < 2_000_000


# --- toy instances (Gurobi) ---------------------------------------------------------------------


class ConstantFallback:
    def __init__(self, value: bool) -> None:
        self.value = value
        self.calls: list[int] = []

    def predict(self, det: np.ndarray) -> np.ndarray:
        self.calls.append(len(det))
        return np.full(len(det), self.value)


def toy_prepared(params: SolverParams = EXACT, fallback=None) -> PreparedAverageMLE:
    """4 detectors; Pauli mechanisms incl. a p = 0.5 and a p > 0.5 one; 3 measurements."""
    pauli = SparseDEM.from_columns(
        [[0], [0, 1], [1, 2], [2, 3], [3], [1, 3]],
        [True, False, False, False, False, True],
        [0.1, 0.05, 0.5, 0.2, 0.7, 0.01],
        4,
    )
    # event rows: e0 -> {D1 D2 (Pauli), D0 D2}, e1 -> {D0 D2, D3}, e2 -> {D1}
    rows = EventRows(
        envelope=Envelope.REMOVE_GATES,
        event_ptr=np.array([0, 2, 4, 5]),
        dem=SparseDEM.from_columns(
            [[1, 2], [0, 2], [0, 2], [3], [1]], [False, True, True, False, False], [0.5] * 5, 4
        ),
        reachable=np.ones(3, dtype=bool),
    )
    m2l = Csr.from_lists([[0, 1], [2], []])
    dems = AveragedDems.build(pauli, rows, m2l, np.array([0.02, 0.06, 0.01]))
    view = ProblemView(np.arange(4), 0, 4, 3, np.array([True, True, False]))
    return PreparedAverageMLE(view, params, fallback or ConstantFallback(True), dems)


def toy_batch(det: np.ndarray, her: np.ndarray) -> ShotBatch:
    pack = lambda a: np.packbits(a.T.astype(np.uint8), axis=1, bitorder="little")  # noqa: E731
    obs = np.zeros((len(det), 1), dtype=np.uint8)
    return ShotBatch(det=pack(det), obs=pack(obs), herald=pack(her), n_patterns=len(det), m=1)


def all_toy_shots() -> ShotBatch:
    dets = list(itertools.product((0, 1), repeat=4))
    hers = list(itertools.product((0, 1), repeat=3))
    det = np.array([d for d in dets for _ in hers])
    her = np.array([h for _ in dets for h in hers])
    return toy_batch(det, her)


def brute_force(milp: ParityMilp) -> tuple[float, set[bool]]:
    a = milp.a_x.toarray().astype(np.int64)
    s = milp.syndrome.astype(np.int64)
    best, preds = math.inf, set()
    for bits in itertools.product((0, 1), repeat=milp.num_x):
        x = np.array(bits, dtype=np.int64)
        if not np.array_equal(a @ x % 2, s):
            continue
        cost, obs = float(milp.c @ x), bool(int(milp.o_x @ x) % 2)
        if cost < best - 1e-9:
            best, preds = cost, {obs}
        elif abs(cost - best) <= 1e-9:
            preds.add(obs)
    return best, preds


def test_toy_weights() -> None:
    dems = toy_prepared().dems
    # measurement 0 averages e0 (weight 1/4) and e1 (3/4): D1 D2 and D3 are Pauli mechanisms,
    # D0 D2 L0 is new; measurement 1 has e2 only (weight 1): D1 is new, p = 0.5
    assert dems.num_pauli == 6 and dems.num_union == 8
    np.testing.assert_array_equal(dems.ptr, [0, 3, 4, 4])
    np.testing.assert_array_equal(dems.edge, [2, 6, 4, 7])
    p02 = 0.125 + 0.375 - 2 * 0.125 * 0.375
    np.testing.assert_array_equal(dems.p, [0.125, p02, 0.375, 0.5])
    assert dems.union.column_keys()[6:] == [((0, 2), True), ((1,), False)]
    cols, p = dems.combine(np.array([0, 1, 2]))
    np.testing.assert_array_equal(cols, np.arange(8))
    pauli = np.array([0.1, 0.05, 0.5, 0.2, 0.7, 0.01, 0.0, 0.0])
    factor = np.ones(8)
    factor[[2, 6, 4, 7]] = 1 - 2 * dems.p
    touched = factor != 1
    want = np.where(touched, (1 - (1 - 2 * pauli) * factor) * 0.5, pauli)
    np.testing.assert_array_equal(p, want)
    assert p[2] == p[7] == 0.5 and 0.5 < p[4] < 0.7
    c = logit_weights(p)
    assert c[2] == 0.0 and c[7] == 0.0 and c[4] < 0  # p = 0.5 is free, p > 0.5 attractive
    np.testing.assert_allclose(c, np.log((1 - p) / p), rtol=1e-12, atol=1e-15)
    cols, p = dems.combine(np.array([2]))  # a herald without candidates adds nothing
    assert dems.num_entries(np.array([2])) == 0 and dems.num_entries(np.array([0, 1])) == 4
    np.testing.assert_array_equal(cols, np.arange(6))
    np.testing.assert_array_equal(p, pauli[:6])


@pytest.mark.gurobi
def test_toy_milps_match_brute_force(gurobi_env) -> None:
    del gurobi_env
    prepared_toy = toy_prepared()
    session = prepared_toy.open()
    shots = all_toy_shots()
    seen: list[int] = []
    result = session.decode(shots, on_shot=seen.append)
    inputs = shot_inputs(prepared_toy.view, shots)
    assert seen == np.flatnonzero(~inputs.trivial).tolist()
    assert result.objective is not None
    for k in range(shots.num_shots):
        milp = session.build(inputs, k)
        best, preds = brute_force(milp)
        assert math.isfinite(best)
        assert result.objective[k] == pytest.approx(best, abs=1e-9)
        assert bool(result.pred[k]) in preds
        expected = Status.FLAG_NO_CANDIDATE if inputs.no_candidate[k] else Status.OK
        assert result.status[k] == (Status.OK if inputs.trivial[k] else expected)
    assert (result.objective < 0).any()  # the p = 0.7 mechanism is used


@pytest.mark.gurobi
def test_toy_no_incumbent_falls_back(gurobi_env) -> None:
    del gurobi_env
    params = SolverParams().with_params(IterationLimit=0, Heuristics=0, Presolve=0)
    fallback = ConstantFallback(True)
    shots = toy_batch(np.array([[1, 1, 0, 1], [0, 0, 0, 0]]), np.zeros((2, 3), dtype=np.uint8))
    result = toy_prepared(params, fallback).open().decode(shots)
    assert result.objective is not None
    assert result.status.tolist() == [Status.TIMEOUT_NO_INCUMBENT, Status.OK]
    assert result.pred.tolist() == [True, False] and fallback.calls == [1]
    assert math.isnan(result.objective[0]) and result.objective[1] == 0.0


# --- real circuits (Gurobi) ---------------------------------------------------------------------


@pytest.mark.gurobi
@pytest.mark.parametrize(("experiment", "detectors", "observable"), PROBLEMS)
def test_session_contract(gurobi_env, experiment, detectors, observable) -> None:
    del gurobi_env
    prep = prepared(experiment, detectors, observable)
    session = pickle.loads(pickle.dumps(prep)).open()  # what a worker gets
    shots = batch(experiment)
    inputs = shot_inputs(prep.view, shots)
    killed = [3, 4, 50]
    seen: list[int] = []
    result = session.decode(shots, hard_timeout=killed, on_shot=seen.append)
    n = shots.num_shots
    assert result.pred.shape == (n,) and result.status.dtype == np.uint8
    assert result.objective is not None and result.objective.shape == (n,)
    solved = ~inputs.trivial
    solved[killed] = False
    assert seen == np.flatnonzero(solved).tolist()
    naive = prep.fallback.predict(inputs.det)
    np.testing.assert_array_equal(result.status[killed], Status.HARD_TIMEOUT)
    np.testing.assert_array_equal(result.pred[killed], naive[killed])
    assert np.isnan(result.objective[killed]).all()
    assert not result.pred[inputs.trivial].any() and not result.objective[inputs.trivial].any()
    assert set(result.status[solved].tolist()) <= {Status.OK, Status.FLAG_NO_CANDIDATE}
    assert (result.objective[solved] >= 0).all()  # every p <= 0.5: non-negative weights
    if experiment is Experiment.MEMORY:
        assert np.sum(result.pred != inputs.obs) < n // 4
    # a selection decodes the same shots in its own order (3 is a killed shot above)
    sel = np.array([7, 0, 3, 99])
    part = session.decode(shots, sel)
    np.testing.assert_array_equal(part.pred[[0, 1, 3]], result.pred[[7, 0, 99]])
    assert part.status[2] != Status.HARD_TIMEOUT
    np.testing.assert_allclose(part.objective[[0, 1, 3]], result.objective[[7, 0, 99]], rtol=1e-9)
    session.close()


@pytest.mark.gurobi
def test_flag_without_candidate_drops_nothing(gurobi_env) -> None:
    """Ancillas never lose atoms: their heralds are false positives with no candidate event; the
    shot is decoded on the DEM of its other heralds and flagged FLAG_NO_CANDIDATE."""
    del gurobi_env
    spec = CircuitSpec(variant=Variant.MIDSWAP, loss_on_ancilla=False)
    data_loss = build_circuit(spec, 3, NOISE)
    p = LossProblem.build(data_loss, (), "")
    prep = average_mle.prepare(p, AverageMLEConfig(mip_gap=0.0))
    shots = LossSampler(data_loss.circuit, 0.02).sample(40, 1, seed=9)
    inputs = shot_inputs(prep.view, shots)
    assert inputs.no_candidate.sum() > 5
    session = prep.open()
    result = session.decode(shots)
    assert result.objective is not None
    flagged = inputs.no_candidate
    np.testing.assert_array_equal(result.status[flagged], Status.FLAG_NO_CANDIDATE)
    for k in np.flatnonzero(flagged)[:5]:
        heralds = inputs.heralds(int(k))
        candidates = inputs.heralds(int(k), candidates_only=True)
        assert len(candidates) < len(heralds)
        # the no-candidate heralds have empty averaged DEMs: same columns either way
        np.testing.assert_array_equal(
            prep.dems.combine(heralds)[0], prep.dems.combine(candidates)[0]
        )
        sol = solve_parity_milp(session.build(inputs, int(k)), EXACT)
        assert sol.objective == pytest.approx(result.objective[k], rel=1e-9)


PAULI_ONLY = NoiseRates(
    reset=0.01,
    gate1=0.004,
    gate2=0.012,
    measure=0.01,
    idle_pauli=0.005,
    loss=0.0,
    idle_loss=0.0,
    herald_flip=0.01,
)


@cache
def pauli_only_setup() -> tuple[LossProblem, PreparedAverageMLE, ShotBatch]:
    circuit = bundle(Experiment.MEMORY, PAULI_ONLY)
    p = LossProblem.build(circuit, (), "")
    assert p.num_loss == 0
    prep = average_mle.prepare(p, AverageMLEConfig(mip_gap=0.0))
    shots = LossSampler(circuit.circuit, PAULI_ONLY.herald_flip).sample(80, 1, seed=21)
    return p, prep, shots


@pytest.mark.gurobi
def test_pure_pauli_is_the_pauli_dem_milp(gurobi_env) -> None:
    """loss = idle_loss = 0: every shot's MILP is the min-weight MILP of the loss-free DEM with
    weights ln((1 - p) / p), i.e. the Envelope-MLE MILP without loss patterns."""
    del gurobi_env
    p, prep, shots = pauli_only_setup()
    pauli = p.loss_free_dem()
    assert prep.dems.num_union == pauli.num_errors
    session = prep.open()
    result = session.decode(shots)
    assert result.objective is not None
    inputs = shot_inputs(prep.view, shots)
    assert inputs.no_candidate.any()  # herald flips without any loss event
    for k in np.flatnonzero(~inputs.trivial):
        milp = session.build(inputs, int(k))
        np.testing.assert_array_equal(milp.a_x.toarray(), pauli.H.toarray())
        np.testing.assert_array_equal(milp.c, pauli.weights())
        np.testing.assert_array_equal(milp.o_x, pauli.obs)
        direct = ParityMilp(inputs.det[k], pauli.H, pauli.weights(), pauli.obs)
        direct = solve_parity_milp(direct, EXACT)
        assert direct.prediction == bool(result.pred[k])
        assert direct.objective == pytest.approx(result.objective[k], rel=1e-12)
    want = np.where(inputs.no_candidate, Status.FLAG_NO_CANDIDATE, Status.OK)
    np.testing.assert_array_equal(result.status[~inputs.trivial], want[~inputs.trivial])


@pytest.mark.gurobi
def test_pure_pauli_matches_envelope_mle(gurobi_env) -> None:
    del gurobi_env
    pytest.importorskip("atomloss.decoders.envelope_mle")
    from atomloss.config.decoders import EnvelopeMLEConfig

    p, prep, shots = pauli_only_setup()
    ours = prep.open().decode(shots)
    for envelope in Envelope:
        cfg = EnvelopeMLEConfig(envelope=envelope, mip_gap=0.0)
        theirs = prepare_decoder(p, cfg).open().decode(shots)
        np.testing.assert_array_equal(ours.pred, theirs.pred)
        np.testing.assert_array_equal(ours.status, theirs.status)
        assert theirs.objective is not None and ours.objective is not None
        np.testing.assert_allclose(ours.objective, theirs.objective, rtol=1e-9, atol=1e-12)


def test_combine_drops_columns_that_cannot_fire() -> None:
    pauli = SparseDEM.from_columns([[0]], [False], [0.1], 2)
    rows = EventRows(
        envelope=Envelope.REMOVE_GATES,
        event_ptr=np.array([0, 2]),
        dem=SparseDEM.from_columns([[1], [0, 1]], [False, False], [0.5, 1e-300], 2),
        reachable=np.ones(1, dtype=bool),
    )
    dems = AveragedDems.build(pauli, rows, Csr.from_lists([[0]]), np.array([0.01]))
    assert dems.num_union == 3
    cols, p = dems.combine(np.array([0]))
    np.testing.assert_array_equal(cols, [0, 1])  # 1 - 2e-300 == 1: probability 0, left out
    np.testing.assert_array_equal(p, [0.1, 0.5])
