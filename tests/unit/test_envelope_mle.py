"""atomloss.decoders.envelope_mle: prepared state, MILP vs brute force, status contract.

Tests that solve need a Gurobi license (marker ``gurobi``); the others only build and pickle.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import pickle
from typing import Any

import numpy as np
import pytest

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import EnvelopeMLEConfig
from atomloss.config.enums import Envelope, Order, Variant
from atomloss.decoders.base import DecodeResult, ProblemView, Status, shot_inputs
from atomloss.decoders.dem import SparseDEM, csc_from_columns, logit_weights
from atomloss.decoders.naive_matching import NaiveFallback
from atomloss.decoders.patterns import MeasurementPatterns, PatternLimitError
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss.batch import ShotBatch
from atomloss.loss.model import Csr
from atomloss.loss.sampler import LossSampler

pytest.importorskip("gurobipy")

from atomloss.decoders import gurobi
from atomloss.decoders.envelope_mle import PreparedEnvelopeMLE, prepare

P = 0.024  # production noise: Pauli 0.5 p, loss 0.25 p, herald flips 0.25 p
NOISE = NoiseRates(
    reset=P / 2,
    gate1=P / 2,
    gate2=P / 2,
    measure=P / 2,
    idle_pauli=P / 2,
    loss=P / 4,
    idle_loss=P / 4,
    herald_flip=P / 4,
)
MIDSWAP = CircuitSpec(
    variant=Variant.MIDSWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
)
_PROBLEMS: dict[CircuitSpec, LossProblem] = {}


def problem_of(spec: CircuitSpec = MIDSWAP) -> LossProblem:
    if spec not in _PROBLEMS:
        _PROBLEMS[spec] = LossProblem.build(build_circuit(spec, 3, NOISE), (), "")
    return _PROBLEMS[spec]


def sample(problem: LossProblem, n: int, seed: int) -> ShotBatch:
    return LossSampler(problem.bundle.circuit, NOISE.herald_flip).sample(n, 1, seed)


def naive(prepared: PreparedEnvelopeMLE, batch: ShotBatch) -> np.ndarray:
    return prepared.fallback.predict(shot_inputs(prepared.view, batch).det)


# --- prepare (no solver) -----------------------------------------------------------------------


@pytest.mark.parametrize("envelope", list(Envelope))
def test_prepare(envelope: Envelope) -> None:
    problem = problem_of()
    cfg = EnvelopeMLEConfig(
        envelope=envelope, time_limit=5.0, mip_gap=0.02, gurobi_params={"Seed": 1}
    )
    via_registry = prepare_decoder(problem, cfg)
    assert isinstance(via_registry, PreparedEnvelopeMLE) and via_registry.kind == "milp"
    prepared = prepare(problem, cfg)
    assert prepared.envelope is envelope
    dem = problem.loss_free_dem()
    assert prepared.pauli_columns.dtype == np.int8
    np.testing.assert_array_equal(prepared.pauli_columns.toarray(), dem.H.toarray())
    np.testing.assert_array_equal(prepared.pauli_obs, dem.obs)
    np.testing.assert_array_equal(prepared.pauli_weights, logit_weights(dem.p))
    assert prepared.patterns is MeasurementPatterns.build(problem, envelope)
    assert prepared.params == gurobi.SolverParams(5.0, 0.02, 0.0, 120.0, (("Seed", 1),))
    clone = pickle.loads(pickle.dumps(prepared))
    for name in ("pauli_obs", "pauli_weights"):
        np.testing.assert_array_equal(getattr(clone, name), getattr(prepared, name))
    np.testing.assert_array_equal(clone.pauli_columns.toarray(), prepared.pauli_columns.toarray())
    np.testing.assert_array_equal(clone.patterns.weight, prepared.patterns.weight)
    assert isinstance(prepared.fallback, NaiveFallback)
    assert isinstance(clone.fallback, NaiveFallback)
    assert clone.fallback.dem_text == prepared.fallback.dem_text


def test_prepared_validation() -> None:
    prepared = prepare(problem_of(), EnvelopeMLEConfig())
    with pytest.raises(ValueError, match="pauli_obs and pauli_weights"):
        dataclasses.replace(prepared, pauli_weights=prepared.pauli_weights[:-1])
    with pytest.raises(ValueError, match="detector counts"):
        dataclasses.replace(prepared, pauli_columns=prepared.pauli_columns[:-1])
    has = prepared.view.has_candidate.copy()
    has[np.flatnonzero(has)[0]] = False
    with pytest.raises(ValueError, match="candidate events"):
        dataclasses.replace(prepared, view=dataclasses.replace(prepared.view, has_candidate=has))


def test_pattern_limit_error() -> None:
    swap = CircuitSpec(variant=Variant.SWAP, x_order=(Order.N0,), z_order=(Order.Z0,))
    with pytest.raises(PatternLimitError):
        prepare_decoder(problem_of(swap), EnvelopeMLEConfig())


# --- tiny instance vs brute force ---------------------------------------------------------------

# Repetition-code chain of 4 detectors; detectors 0..3, observable on mechanism 0.
PAULI = [([0], True, 0.1), ([0, 1], False, 0.08), ([1, 2], False, 0.12), ([2, 3], False, 0.05)]
PAULI += [([3], False, 0.07)]
EVENT_ROWS: list[list[tuple[list[int], bool]]] = [
    [([0, 1], False), ([1], True)],  # event 0 -> measurement 0
    [([1, 2], False)],  # event 1 -> measurement 0
    [([2, 3], True), ([3], False)],  # event 2 -> measurement 1
    [],  # event 3 -> measurement 1 (no rows: only the empty pattern)
]
M2L = [[0, 1], [2, 3], []]  # measurement 2 has no candidate event
LOSS_P = np.array([0.02, 0.05, 0.03, 0.01])


def tiny_prepared(params: gurobi.SolverParams) -> PreparedEnvelopeMLE:
    num_dets = 4
    flat = [row for rows in EVENT_ROWS for row in rows]
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in EVENT_ROWS])]).astype(np.int64)
    rows = EventRows(
        envelope=Envelope.PAULI,
        event_ptr=ptr,
        dem=SparseDEM.from_columns(
            [d for d, _ in flat], [o for _, o in flat], [0.5] * len(flat), num_dets
        ),
        reachable=np.ones(len(EVENT_ROWS), dtype=np.bool_),
    )
    patterns = MeasurementPatterns.from_rows(rows, Csr.from_lists(M2L), LOSS_P)
    p = np.array([q for _, _, q in PAULI])
    view = ProblemView(
        det_columns=np.arange(num_dets),
        obs_index=0,
        num_batch_detectors=num_dets,
        num_measurements=len(M2L),
        has_candidate=np.array([bool(e) for e in M2L]),
    )
    dem_text = "\n".join(
        f"error({q}) " + " ".join(f"D{d}" for d in dets) + (" L0" if o else "")
        for dets, o, q in PAULI
    )
    from atomloss.decoders.naive_matching import NaiveFallback

    return PreparedEnvelopeMLE(
        view=view,
        envelope=Envelope.PAULI,
        pauli_columns=csc_from_columns([d for d, _, _ in PAULI], num_dets).astype(np.int8),
        pauli_obs=np.array([o for _, o, _ in PAULI]),
        pauli_weights=logit_weights(p),
        patterns=patterns,
        params=params,
        fallback=NaiveFallback(dem_text, 0),
    )


def brute_force(
    prepared: PreparedEnvelopeMLE, syndrome: np.ndarray, heralded: list[int]
) -> tuple[float, set[bool]]:
    """Minimum objective and the optimal predictions, by enumeration."""
    cols = [set(d) for d, _, _ in PAULI]
    choices = []
    for m in heralded:
        if not M2L[m]:
            continue  # no candidate event: no constraint
        sl = prepared.patterns.patterns(m)
        weights = prepared.patterns.weight[sl].tolist()
        choices.append(list(zip(prepared.patterns.keys(m), weights, strict=True)))
    best, preds = math.inf, set()
    target = set(np.flatnonzero(syndrome).tolist())
    for bits in itertools.product((0, 1), repeat=len(PAULI)):
        flipped: set[int] = set()
        cost, obs = 0.0, False
        for j, b in enumerate(bits):
            if b:
                flipped ^= cols[j]
                cost += float(prepared.pauli_weights[j])
                obs ^= PAULI[j][1]
        for pick in itertools.product(*choices):
            dets, c, o = set(flipped), cost, obs
            for (pd, po), w in pick:
                dets ^= set(pd)
                c += w
                o ^= po
            if dets == target:
                if c < best - 1e-9:
                    best, preds = c, {o}
                elif abs(c - best) <= 1e-9:
                    preds.add(o)
    return best, preds


def all_inputs_batch() -> tuple[ShotBatch, list[tuple[np.ndarray, list[int]]]]:
    """Every syndrome of 4 detectors with every herald subset of the 3 measurements."""
    shots = [
        (np.array(s, dtype=np.uint8), [m for m in range(3) if h >> m & 1])
        for s in itertools.product((0, 1), repeat=4)
        for h in range(8)
    ]
    det = np.array([s for s, _ in shots]).T
    her = np.zeros((3, len(shots)), dtype=np.uint8)
    for i, (_, hs) in enumerate(shots):
        her[hs, i] = 1

    def pack(a: np.ndarray) -> np.ndarray:
        return np.packbits(a, axis=1, bitorder="little")

    obs = np.zeros((1, len(shots)), dtype=np.uint8)
    return ShotBatch(pack(det), pack(obs), pack(her), n_patterns=len(shots), m=1), shots


@pytest.mark.gurobi
def test_tiny_instance_matches_brute_force(gurobi_env) -> None:
    del gurobi_env
    prepared = tiny_prepared(gurobi.SolverParams(mip_gap=0.0))
    batch, shots = all_inputs_batch()
    result = prepared.open().decode(batch)
    assert result.objective is not None
    for k, (syndrome, heralded) in enumerate(shots):
        best, preds = brute_force(prepared, syndrome, heralded)
        assert math.isfinite(best)
        assert result.objective[k] == pytest.approx(best, abs=1e-7), k
        assert bool(result.pred[k]) in preds, k
        want = Status.FLAG_NO_CANDIDATE if 2 in heralded else Status.OK
        assert result.status[k] == want, k
    trivial = [k for k, (s, h) in enumerate(shots) if not s.any() and not h]
    assert result.objective[trivial].tolist() == [0.0] * len(trivial)


# --- status contract on a d=3 circuit -----------------------------------------------------------


def decode_with(
    problem: LossProblem, batch: ShotBatch, **kw: Any
) -> tuple[PreparedEnvelopeMLE, DecodeResult]:
    prepared = prepare(problem, EnvelopeMLEConfig(**kw))
    return prepared, prepared.open().decode(batch)


@pytest.mark.gurobi
def test_status_contract(gurobi_env) -> None:
    del gurobi_env
    problem = problem_of()
    batch = sample(problem, 24, 3)
    prepared, exact = decode_with(problem, batch, mip_gap=0.0)
    fallback = naive(prepared, batch)
    assert exact.objective is not None
    assert np.all(exact.status == Status.OK) and np.isfinite(exact.objective).all()
    assert len(exact.pred) == len(exact.status) == len(exact.objective) == 24

    # TimeLimit 1e-3 (no heuristics): no incumbent -> naive prediction, never an exception
    _, quick = decode_with(problem, batch, time_limit=1e-3, gurobi_params={"Heuristics": 0})
    assert quick.objective is not None
    assert set(quick.status.tolist()) <= {Status.OK, Status.TIMEOUT_NO_INCUMBENT}
    no_inc = quick.status == Status.TIMEOUT_NO_INCUMBENT
    assert no_inc.sum() >= 12
    np.testing.assert_array_equal(quick.pred[no_inc], fallback[no_inc])
    assert np.isnan(quick.objective[no_inc]).all()

    # WorkLimit: deterministic; the incumbent if any, else the naive prediction
    _, work = decode_with(problem, batch, work_limit=1e-4)
    assert work.objective is not None and np.all(work.status == Status.WORK_LIMIT)
    none = np.isnan(work.objective)
    np.testing.assert_array_equal(work.pred[none], fallback[none])
    _, again = decode_with(problem, batch, work_limit=1e-4)
    np.testing.assert_array_equal(again.pred, work.pred)

    # in-process deadline -> terminate() -> HARD_TIMEOUT, naive prediction
    _, hard = decode_with(problem, batch, hard_timeout=1e-4)
    assert np.all(hard.status == Status.HARD_TIMEOUT)
    np.testing.assert_array_equal(hard.pred, fallback)


@pytest.mark.gurobi
def test_selection_hard_timeout_positions_and_heartbeat(gurobi_env) -> None:
    del gurobi_env
    problem = problem_of()
    batch = sample(problem, 64, 9)
    cleared = np.ones(64, dtype=np.uint8)
    cleared[[7, 50]] = 0  # make shots 7 and 50 trivial: no herald, no detection event
    mask = np.packbits(cleared, bitorder="little")
    batch = dataclasses.replace(batch, det=batch.det & mask, herald=batch.herald & mask)
    prepared = prepare(problem, EnvelopeMLEConfig(mip_gap=0.0))
    session = prepared.open()
    full = session.decode(batch)
    trivial = np.flatnonzero(shot_inputs(prepared.view, batch).trivial)
    assert trivial.tolist() == [7, 50]
    assert not full.pred[trivial].any() and not full.status[trivial].any()
    assert full.objective is not None and np.all(full.objective[trivial] == 0.0)

    sel = np.array([40, 3, 7, 17, 3, 60])
    seen: list[int] = []
    sub = session.decode(batch, sel, hard_timeout=[1, 5], on_shot=seen.append)
    assert sub.objective is not None
    assert len(sub.pred) == len(sub.status) == len(sub.objective) == len(sel)
    assert seen == [0, 3, 4]  # not the killed positions 1 and 5, not the trivial position 2
    assert sub.status.tolist() == [
        full.status[40],
        Status.HARD_TIMEOUT,
        Status.OK,
        full.status[17],
        full.status[3],
        Status.HARD_TIMEOUT,
    ]
    np.testing.assert_array_equal(sub.pred[[1, 5]], naive(prepared, batch)[[3, 60]])
    assert np.isnan(sub.objective[[1, 5]]).all()
    keep = [0, 2, 3, 4]
    np.testing.assert_array_equal(sub.pred[keep], full.pred[sel[keep]])
    np.testing.assert_array_equal(sub.objective[keep], full.objective[sel[keep]])

    clone = pickle.loads(pickle.dumps(prepared)).open()  # what a worker process receives
    again = clone.decode(batch, slice(10, 30))
    np.testing.assert_array_equal(again.pred, full.pred[10:30])
    np.testing.assert_array_equal(again.objective, full.objective[10:30])


@pytest.mark.gurobi
def test_flag_without_candidate(gurobi_env) -> None:
    """A herald on a measurement no loss event reaches: constraint dropped, shot still solved."""
    del gurobi_env
    spec = dataclasses.replace(MIDSWAP, loss_on_ancilla=False)
    problem = problem_of(spec)
    orphans = np.flatnonzero(~problem.view.has_candidate)
    assert len(orphans)
    batch = sample(problem, 16, 5)
    herald = np.unpackbits(batch.herald, axis=1, count=16, bitorder="little")
    herald[orphans[0], 0::2] = 1  # synthetic false herald on every other shot
    flagged = dataclasses.replace(batch, herald=np.packbits(herald, axis=1, bitorder="little"))
    session = prepare(problem, EnvelopeMLEConfig(mip_gap=0.0)).open()
    plain, flag = session.decode(batch), session.decode(flagged)
    assert plain.objective is not None and flag.objective is not None
    assert np.all(flag.status[0::2] == Status.FLAG_NO_CANDIDATE)
    np.testing.assert_array_equal(flag.status[1::2], plain.status[1::2])
    np.testing.assert_array_equal(flag.pred, plain.pred)  # the same MILP
    np.testing.assert_allclose(flag.objective, plain.objective, rtol=1e-9, atol=1e-9)
