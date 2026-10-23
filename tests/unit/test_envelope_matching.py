"""atomloss.decoders.envelope_matching: envelope edges (classes, multiplicities, hyperedge
splitting), weights, predictions vs a per-shot pymatching procedure, and the remove-gates
envelope (no independent oracle: hyperedge partitions and sanity against the Pauli envelope)."""

from __future__ import annotations

import math
import pickle
from functools import cache

import numpy as np
import pytest
from test_marginal_matching import (
    Contribution,
    bundle,
    memory_problem,
    per_shot_decode,
    shots,
    transversal_problem,
)

from atomloss.config.decoders import EnvelopeMatchingConfig
from atomloss.config.enums import Envelope, Experiment
from atomloss.decoders.envelope_matching import (
    MAX_COVER_DETECTORS,
    PreparedEnvelopeMatching,
    check_single_basis,
    envelope_edges,
    graphlike_parts,
    prepare,
)
from atomloss.decoders.marginal_matching import BaseGraph
from atomloss.decoders.naive_matching import NaiveFallback
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows


def config(
    problem: LossProblem,
    *,
    envelope: Envelope = Envelope.PAULI,
    scale: float = 1.0,
    weights: dict[int, tuple[float, float]] | None = None,
) -> EnvelopeMatchingConfig:
    return EnvelopeMatchingConfig(
        detectors=problem.detectors,
        observable=problem.observable,
        envelope=envelope,
        scale=scale,
        weights=weights or {},
    )


@cache
def prepared(
    which: str = "memory", envelope: Envelope = Envelope.PAULI
) -> PreparedEnvelopeMatching:
    problem = memory_problem() if which == "memory" else transversal_problem()
    return prepare(problem, config(problem, envelope=envelope, weights={3: (0.23, 0.61)}))


def contributions(prep: PreparedEnvelopeMatching) -> list[list[Contribution]]:
    edges = prep.edges
    table = edges.table
    w_time, w_space = prep.weights
    avg = table.base.avg_weight
    out: list[list[Contribution]] = []
    for m in range(table.num_measurements):
        lo = int(table.meas_ptr[m])
        out.append(
            [
                (
                    dets,
                    obs,
                    (w_time if edges.time_like[lo + i] else w_space) * prep.scale * avg,
                    int(edges.mult[lo + i]),
                )
                for i, (dets, obs) in enumerate(table.measurement_edges(m))
            ]
        )
    return out


# --------------------------------------------------------------------------------------------
# Edges
# --------------------------------------------------------------------------------------------

PATCH = np.array([[0, 0], [0, 0], [0, 0], [2, 0], [2, 0], [0, 0]], dtype=np.int64)


def test_graphlike_rows_are_kept_and_empty_rows_dropped() -> None:
    assert graphlike_parts((1,), True, PATCH, {}) == [((1,), True)]
    assert graphlike_parts((1, 4), False, PATCH, {}) == [((1, 4), False)]
    assert graphlike_parts((), True, PATCH, {}) == []


def test_multi_patch_hyperedge_is_split_by_patch() -> None:
    """A hyperedge spanning two patches without the observable: one part per patch."""
    parts = graphlike_parts((1, 2, 3, 4), False, PATCH, {})
    assert sorted(parts) == [((1, 2), False), ((3, 4), False)]


def test_hyperedge_cover_by_base_edges() -> None:
    faults = {(0, 1): False, (2, 5): True, (0, 2): False, (1, 5): False}
    assert graphlike_parts((0, 1, 2, 5), True, PATCH, faults) == [((0, 1), False), ((2, 5), True)]
    # parity False: the other base cover
    assert graphlike_parts((0, 1, 2, 5), False, PATCH, faults) == [((0, 2), False), ((1, 5), False)]
    # no base cover at all: the fewest parts outside the graph, which carry the parity
    parts = graphlike_parts((0, 1, 2, 5), True, PATCH, {(0, 1): False})
    assert parts == [((0, 1), False), ((2, 5), True)]


def test_hyperedge_cover_with_remnants() -> None:
    """A three-detector time chain with one base pair: one remnant boundary part."""
    faults = {(0, 1): False}
    parts = graphlike_parts((0, 1, 2), True, PATCH, faults)
    assert parts == [((0, 1), False), ((2,), True)]
    big = tuple(range(MAX_COVER_DETECTORS + 2))
    parts = graphlike_parts(big, True, np.zeros((len(big), 2), dtype=np.int64), {})
    assert [p for p, _ in parts] == [big[i : i + 2] for i in range(0, len(big), 2)]
    assert [o for _, o in parts] == [True] + [False] * (len(parts) - 1)


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_pauli_envelope_edges(which: str) -> None:
    prep = prepared(which)
    problem = memory_problem() if which == "memory" else transversal_problem()
    edges = prep.edges
    table = edges.table
    rows = EventRows.build(problem, Envelope.PAULI)
    coords = np.trunc(problem.detector_coords()).astype(np.int64)
    m2l = problem.model.measurement_to_loss
    assert int(edges.mult.max()) > 1  # repeated edges merge several times
    for m in range(problem.num_measurements):
        got = table.measurement_edges(m)
        assert len(set(got)) == len(got)
        lo = int(table.meas_ptr[m])
        occurrences = {}
        for e in m2l.row(m).tolist():
            for dets, obs in rows.event_keys(e):
                if len(dets) <= 2:
                    occurrences[(dets, obs)] = occurrences.get((dets, obs), 0) + 1
        for i, (dets, obs) in enumerate(got):
            time_like = len(dets) == 2 and bool(np.all(coords[dets[0], :2] == coords[dets[1], :2]))
            assert bool(edges.time_like[lo + i]) == time_like
            if (dets, obs) in occurrences:  # (hyperedge parts can add to a row's count)
                assert edges.mult[lo + i] >= occurrences[(dets, obs)]
        assert sum(occurrences.values()) <= int(edges.mult[lo : int(table.meas_ptr[m + 1])].sum())
    if which == "transversal":
        assert any(len(d) > 2 for d in rows.dem.column_lists())  # split by patch


def test_remove_gates_hyperedges_are_partitioned() -> None:
    problem = memory_problem()
    rows = EventRows.build(problem, Envelope.REMOVE_GATES)
    faults = BaseGraph.from_problem(problem).faults()
    patch = np.trunc(problem.detector_coords()[:, 3:5]).astype(np.int64)
    hyper = 0
    for dets, obs in rows.dem.column_keys():
        parts = graphlike_parts(dets, obs, patch, faults)
        flat = sorted(d for p, _ in parts for d in p)
        assert flat == list(dets) and all(1 <= len(p) <= 2 for p, _ in parts)
        if any(p not in faults for p, _ in parts):  # a remnant part carries the parity
            assert sum(o for _, o in parts) % 2 == int(obs)
        hyper += len(dets) > 2
    assert hyper > 0


# --------------------------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------------------------


def test_prepare_needs_a_single_basis_filter() -> None:
    for detectors in ((), ("X_0", "Z_0")):
        problem = LossProblem.build(bundle(), detectors, "")
        with pytest.raises(ValueError, match="single basis"):
            prepare(problem, EnvelopeMatchingConfig(detectors=detectors))
    check_single_basis(("Z_0", "Z_1"))
    with pytest.raises(ValueError, match="single basis"):
        check_single_basis(())


def test_weights_and_factors(caplog: pytest.LogCaptureFixture) -> None:
    problem = memory_problem()
    with caplog.at_level("WARNING", logger="atomloss.decoders.envelope_matching"):
        prep = prepare(problem, config(problem, scale=1.5, weights={3: (0.2, 0.4), 5: (0.3, 0.3)}))
        assert not caplog.records
        default = prepare(problem, config(problem, weights={5: (0.3, 0.3)}))
    assert prep.weights == (0.2, 0.4) and prep.kind == "matching"
    assert default.weights == (0.1, 0.5)
    assert "no weights for d=3" in caplog.text
    avg = prep.edges.table.base.avg_weight
    w = np.where(prep.edges.time_like, 0.2, 0.4) * 1.5 * avg
    want = prep.edges.mult * np.log(np.tanh(w / 2))
    np.testing.assert_allclose(prep.log_factors(), want, rtol=1e-13)
    other = prep.with_weights(0.7, 0.1)
    assert other.weights == (0.7, 0.1) and other.edges is prep.edges
    w = np.where(prep.edges.time_like, 0.7, 0.1) * 1.5 * avg
    want = prep.edges.mult * np.log(np.tanh(w / 2))
    np.testing.assert_allclose(other.log_factors(), want, rtol=1e-13)


@pytest.mark.parametrize(
    ("which", "envelope"),
    [
        ("memory", Envelope.PAULI),
        ("memory", Envelope.REMOVE_GATES),
        ("transversal", Envelope.PAULI),
    ],
)
def test_predictions_equal_per_shot_procedure(which: str, envelope: Envelope) -> None:
    prep = prepared(which, envelope)
    problem = memory_problem() if which == "memory" else transversal_problem()
    batch = shots(Experiment.MEMORY if which == "memory" else Experiment.TRANSVERSAL_CNOT)
    result = prep.open().decode(batch)
    assert not result.status.any()
    np.testing.assert_array_equal(result.pred, per_shot_decode(problem, batch, contributions(prep)))


def test_registry_and_pickle() -> None:
    problem = memory_problem()
    prep = prepare_decoder(problem, config(problem, weights={3: (0.23, 0.61)}))
    assert isinstance(prep, PreparedEnvelopeMatching)
    clone = pickle.loads(pickle.dumps(prep))
    batch = shots()
    np.testing.assert_array_equal(clone.open().decode(batch).pred, prep.open().decode(batch).pred)


def test_remove_gates_sanity() -> None:
    """Remove-gates Envelope-Matching: decodes, helps, reduces to the base graph without
    reweighting."""
    problem = memory_problem()
    prep = prepared("memory", Envelope.REMOVE_GATES)
    pauli = prepared("memory", Envelope.PAULI)
    batch = shots()
    obs = batch.obs_bool()[:, problem.obs_index]
    det = batch.det_bool(problem.det_columns)
    naive = NaiveFallback.from_problem(problem).predict(det)
    errors = {
        name: int(np.sum(p.open().decode(batch).pred != obs))
        for name, p in (("remove_gates", prep), ("pauli", pauli))
    }
    assert errors["remove_gates"] < int(np.sum(naive != obs))
    assert abs(errors["remove_gates"] - errors["pauli"]) <= 0.2 * errors["pauli"]
    assert prep.edges.table.num_contributions > pauli.edges.table.num_contributions
    big = prep.with_weights(10.0, 10.0)  # w = 10 * avg: factors ~ 1, (almost) no reweighting
    assert float(np.exp(big.log_factors()).min()) > 0.99
    loose = prep.with_weights(0.0, 0.0)  # weight 0: every envelope edge becomes free
    assert float(loose.log_factors().max()) == -np.inf
    loose.open().decode(batch)
    assert math.isclose(prep.edges.table.base.avg_weight, pauli.edges.table.base.avg_weight)


def test_envelope_edges_cover_every_reachable_measurement() -> None:
    problem = memory_problem()
    edges = envelope_edges(problem, EventRows.build(problem, Envelope.PAULI))
    counts = np.diff(edges.table.meas_ptr)
    has_events = problem.model.measurement_to_loss.lengths() > 0
    assert not counts[~has_events].any() and counts.sum() > 0


def test_unmatchable_syndrome_is_flagged() -> None:
    """Pure loss: the base graph is empty; a detection event without a herald has no perfect
    matching and predicts 0 with Status.UNMATCHED (the engine's hard timeout still wins)."""
    from test_marginal_matching import PAULI_FREE

    from atomloss.circuits import CircuitSpec, build_circuit
    from atomloss.config.enums import Variant
    from atomloss.decoders.base import Status
    from atomloss.loss import LossSampler, ShotBatch

    problem = LossProblem.build(
        build_circuit(CircuitSpec(variant=Variant.MIDSWAP), 3, PAULI_FREE), ["Z_0"], ""
    )
    session = prepare(problem, config(problem, weights={3: (0.1, 0.5)})).open()
    batch = LossSampler(problem.bundle.circuit, 0.0).sample(16, 1, seed=2)
    assert session.decode(batch).status.tolist() == [Status.OK] * 16  # heralds explain the events
    det = np.zeros_like(batch.det)
    det[problem.det_columns[0], 0] = 1  # shot 0: one detection event and no herald
    broken = ShotBatch(
        det=det, obs=batch.obs, herald=np.zeros_like(batch.herald), n_patterns=16, m=1
    )
    result = session.decode(broken)
    assert not result.pred.any() and session.unmatched == 1
    assert result.status.tolist() == [Status.UNMATCHED] + [Status.OK] * 15
    assert session.decode(broken, hard_timeout=[0]).status[0] == Status.HARD_TIMEOUT
