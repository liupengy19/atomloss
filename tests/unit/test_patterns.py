"""atomloss.decoders.patterns: Envelope-MLE loss patterns vs a pure-Python enumeration oracle."""

from __future__ import annotations

import math

import numpy as np
import pytest

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config.enums import Envelope, Order, Variant
from atomloss.decoders.dem import SparseDEM
from atomloss.decoders.patterns import (
    MeasurementPatterns,
    PatternLimitError,
    subset_counts,
)
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.rows import EventRows
from atomloss.loss.model import Csr

Row = tuple[tuple[int, ...], bool, float]
Key = tuple[tuple[int, ...], bool]


def make_rows(per_event: list[list[Row] | None], num_dets: int) -> EventRows:
    """EventRows from explicit rows (None: unreachable event)."""
    counts = [0 if r is None else len(r) for r in per_event]
    ptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    flat = [row for r in per_event if r is not None for row in r]
    dem = SparseDEM.from_columns(
        [d for d, _, _ in flat], [o for _, o, _ in flat], [q for _, _, q in flat], num_dets
    )
    reachable = np.array([r is not None for r in per_event], dtype=np.bool_)
    return EventRows(envelope=Envelope.PAULI, event_ptr=ptr, dem=dem, reachable=reachable)


def oracle(
    per_event: list[list[Row] | None], m2l: list[list[int]], p: np.ndarray
) -> list[list[tuple[Key, float, float]]]:
    """Patterns of every measurement by explicit subset enumeration, one event at a time:
    (key, probability, weight ``-ln(P / sum P)``) in first-appearance order."""
    out = []
    for events in m2l:
        pats: dict[Key, float] = {}
        for e in events:
            rows = per_event[e]
            assert rows is not None
            for combo in range(1 << len(rows)):
                dets: set[int] = set()
                obs = False
                prob = float(p[e])
                for j, (d, o, q) in enumerate(rows):
                    if combo >> j & 1:
                        dets ^= set(d)
                        obs ^= o
                        prob *= q
                    else:
                        prob *= 1.0 - q
                key = (tuple(sorted(dets)), obs)
                pats[key] = pats.get(key, 0.0) + prob
        total = sum(pats.values())
        out.append([(key, prob, -math.log(prob / total)) for key, prob in pats.items()])
    return out


def random_instance(
    rng: np.random.Generator, *, half: bool = True
) -> tuple[list[list[Row] | None], list[list[int]], np.ndarray, int]:
    num_dets, num_events, num_meas = 150, 60, 9
    owner = rng.integers(-1, num_meas, size=num_events)  # -1: no measurement
    owner[:10] = 0  # measurement 0 collects many wide events: > 64 support detectors
    per_event: list[list[Row] | None] = []
    for e in range(num_events):
        if owner[e] < 0:
            per_event.append(None if rng.random() < 0.5 else [])
            continue
        rows: list[Row] = []
        lo = 0 if e < 10 else int(rng.integers(0, num_dets - 8))
        hi = num_dets if e < 10 else lo + 8
        for _ in range(int(rng.integers(0, 6))):
            if rows and rng.random() < 0.15:  # a repeated row (dependent rows)
                d, o, _ = rows[int(rng.integers(0, len(rows)))]
            else:
                size = int(rng.integers(3, 9)) if e < 10 else int(rng.integers(0, 4))
                d = tuple(sorted(rng.choice(np.arange(lo, hi), size=size, replace=False).tolist()))
                o = bool(rng.random() < 0.3)
            q = 0.5 if half else float(rng.uniform(0.05, 0.95))
            rows.append((d, o, q))
        per_event.append(rows)
    m2l = [[e for e in range(num_events) if owner[e] == m] for m in range(num_meas)]
    m2l[num_meas - 1] = []  # a measurement without candidate events
    p = rng.uniform(1e-3, 0.2, size=num_events)
    return per_event, m2l, p, num_dets


@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("seed", range(6))
def test_matches_oracle(seed: int, half: bool) -> None:
    per_event, m2l, p, num_dets = random_instance(np.random.default_rng(seed), half=half)
    pats = MeasurementPatterns.from_rows(make_rows(per_event, num_dets), Csr.from_lists(m2l), p)
    want = oracle(per_event, m2l, p)
    assert pats.num_measurements == len(m2l) and pats.num_detectors == num_dets
    assert sum(len(w) for w in want) == pats.num_patterns
    support = {d for e in m2l[0] for row in per_event[e] or [] for d in row[0]}
    assert len(support) > 64  # the masks of measurement 0 need several words
    for m, ref in enumerate(want):
        assert pats.keys(m) == [key for key, _, _ in ref]  # same patterns, same order
        sl = pats.patterns(m)
        np.testing.assert_array_equal(pats.prob[sl], [prob for _, prob, _ in ref])
        np.testing.assert_allclose(pats.weight[sl], [w for _, _, w in ref], rtol=0, atol=1e-12)
        if m2l[m]:
            assert ((), False) in pats.keys(m)  # the empty pattern
            np.testing.assert_allclose(np.exp(-pats.weight[sl]).sum(), 1.0, rtol=1e-12)
            np.testing.assert_allclose(pats.prob[sl].sum(), p[m2l[m]].sum(), rtol=1e-12)
    assert pats.counts()[-1] == 0
    np.testing.assert_array_equal(
        subset_counts(make_rows(per_event, num_dets), Csr.from_lists(m2l)),
        [sum(2.0 ** len(per_event[e] or []) for e in events) for events in m2l],
    )


def test_dets_sorted_and_dtypes() -> None:
    per_event, m2l, p, num_dets = random_instance(np.random.default_rng(11))
    pats = MeasurementPatterns.from_rows(make_rows(per_event, num_dets), Csr.from_lists(m2l), p)
    assert pats.dets.dtype == np.int32 and pats.obs.dtype == np.bool_
    assert pats.meas_ptr.dtype == pats.det_ptr.dtype == np.int64
    for j in range(pats.num_patterns):
        d = pats.dets[pats.det_ptr[j] : pats.det_ptr[j + 1]]
        assert np.all(np.diff(d) > 0) and (len(d) == 0 or 0 <= d[0] <= d[-1] < num_dets)


def test_no_candidates_at_all() -> None:
    rows = make_rows([None, None], 4)
    pats = MeasurementPatterns.from_rows(rows, Csr.from_lists([[], [], []]), np.full(2, 0.1))
    assert pats.num_patterns == 0 and pats.counts().tolist() == [0, 0, 0]
    assert pats.det_ptr.tolist() == [0] and len(pats.dets) == 0


def test_block() -> None:
    per_event, m2l, p, num_dets = random_instance(np.random.default_rng(5))
    pats = MeasurementPatterns.from_rows(make_rows(per_event, num_dets), Csr.from_lists(m2l), p)
    meas = np.array([3, 0, 5])
    block = pats.block(meas)
    sizes = [pats.counts()[m] for m in meas]
    assert block.group_ptr.tolist() == np.concatenate([[0], np.cumsum(sizes)]).tolist()
    assert block.a_y.shape == (num_dets, sum(sizes)) and block.a_y.dtype == np.int8
    cols = np.concatenate([np.arange(*pats.meas_ptr[[m, m + 1]].tolist()) for m in meas])
    np.testing.assert_array_equal(block.w, pats.weight[cols])
    np.testing.assert_array_equal(block.o_y, pats.obs[cols])
    dense = block.a_y.toarray()
    for i, j in enumerate(cols.tolist()):
        assert (
            np.flatnonzero(dense[:, i]).tolist()
            == pats.dets[pats.det_ptr[j] : pats.det_ptr[j + 1]].tolist()
        )
    with pytest.raises(ValueError, match="no loss patterns"):
        pats.block(np.array([0, len(m2l) - 1]))


def test_limits() -> None:
    wide: list[Row] = [((i,), False, 0.5) for i in range(10)]
    rows = make_rows([wide, wide[:3]], 10)
    m2l = Csr.from_lists([[0, 1]])
    p = np.array([0.1, 0.2])
    assert subset_counts(rows, m2l).tolist() == [1024 + 8]
    MeasurementPatterns.from_rows(rows, m2l, p, max_subsets=1032)
    with pytest.raises(PatternLimitError, match=r"measurement 0 has 2 candidate loss events"):
        MeasurementPatterns.from_rows(rows, m2l, p, max_subsets=1031)
    with pytest.raises(ValueError, match="max_subsets"):
        MeasurementPatterns.from_rows(rows, m2l, p, max_subsets=0)


def test_validation() -> None:
    rows = make_rows([[((0,), False, 0.5)], None], 2)
    with pytest.raises(ValueError, match="rows missing for candidate loss events"):
        MeasurementPatterns.from_rows(rows, Csr.from_lists([[0, 1]]), np.full(2, 0.1))
    with pytest.raises(ValueError, match="probabilities in"):
        MeasurementPatterns.from_rows(rows, Csr.from_lists([[0]]), np.array([0.0, 0.1]))


P = 0.024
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


def test_build_on_circuit_is_memoised() -> None:
    spec = CircuitSpec(
        variant=Variant.MIDSWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
    )
    problem = LossProblem.build(build_circuit(spec, 3, NOISE), (), "")
    pats = MeasurementPatterns.build(problem, Envelope.PAULI)
    assert MeasurementPatterns.build(problem, Envelope.PAULI) is pats
    rows = EventRows.build(problem, Envelope.PAULI)
    m2l = problem.model.measurement_to_loss
    np.testing.assert_array_equal(pats.counts() > 0, m2l.lengths() > 0)
    assert subset_counts(rows, m2l).max() <= 1 << 16
    for m in (0, problem.num_measurements // 2, problem.num_measurements - 1):  # spot checks
        per_event: list[list[Row] | None] = [None] * problem.num_loss
        for e in m2l.row(m).tolist():
            per_event[e] = [(d, o, 0.5) for d, o in rows.event_keys(e)]
        ref = oracle(per_event, [m2l.row(m).tolist()], problem.model.loss_prob)[0]
        assert pats.keys(m) == [key for key, _, _ in ref]
        np.testing.assert_allclose(
            pats.weight[pats.patterns(m)], [w for _, _, w in ref], rtol=0, atol=1e-12
        )


def test_fixed_order_swap_exceeds_the_limit() -> None:
    """SWAP memory with a fixed CNOT order keeps atoms lost for many rounds: ~4e6 subsets."""
    spec = CircuitSpec(variant=Variant.SWAP, x_order=(Order.N0,), z_order=(Order.Z0,))
    problem = LossProblem.build(build_circuit(spec, 3, NOISE), (), "")
    with pytest.raises(PatternLimitError, match="fixed CNOT order"):
        MeasurementPatterns.build(problem, Envelope.PAULI)
