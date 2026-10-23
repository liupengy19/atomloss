"""atomloss.decoders.rows: envelope rows of loss events against per-event constructions."""

from __future__ import annotations

import dataclasses
import multiprocessing
from functools import cache

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.enums import Envelope, Order, Variant
from atomloss.decoders.cache import PrepCache
from atomloss.decoders.dem import parse_errors
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.rows import EventRows, pauli_envelope_rows
from atomloss.loss import LossModel, circuit_from_loss_events, gauge_tolerant_dem

MIX = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.0025,
    idle_loss=0.0015,
    herald_flip=0.002,
)
SAMPLED_EVENTS = 25


def vars_of(rates: NoiseRates) -> dict[str, float]:
    return {f.name: getattr(rates, f.name) for f in dataclasses.fields(rates)}


@cache
def bundle(variant: Variant, d: int = 3) -> CircuitBundle:
    if variant in (Variant.MIDSWAP, Variant.SWAP, Variant.TORIC_MIDSWAP):  # alternating orders
        spec = CircuitSpec(
            variant=variant, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
        )
    else:
        spec = CircuitSpec(variant=variant)
    return build_circuit(spec, d, MIX)


def pauli_envelope_reference(circuit: stim.Circuit, event: int) -> stim.Circuit:
    """Pauli envelope of one loss event, built directly on the circuit (independent of
    ``atomloss.decoders.rows``): X_ERROR(0.5) + Z_ERROR(0.5) on the lost atom at the loss, before
    every CX in which its role changes and before its measurement."""
    out = stim.Circuit()
    lost: int | None = None
    role: str | None = None
    index = 0

    def noise(q: int) -> None:
        out.append("X_ERROR", [q], 0.5)
        out.append("Z_ERROR", [q], 0.5)

    for op in circuit:
        assert isinstance(op, stim.CircuitInstruction)
        qubits = [t.value for t in op.targets_copy()]
        if op.tag == "loss":
            for q in qubits:
                if index == event:
                    lost = q
                    noise(q)
                index += 1
        elif op.name == "SWAP":
            for a, b in zip(qubits[::2], qubits[1::2], strict=True):
                out.append("SWAP", [a, b])
                if op.tag == "SHUTTLING_SWAP":
                    lost = b if lost == a else a if lost == b else lost
        elif op.name == "CX":
            for a, b in zip(qubits[::2], qubits[1::2], strict=True):
                for q, r in ((a, "control"), (b, "target")):
                    if lost == q and role != r:
                        noise(q)
                        role = r
                out.append("CX", [a, b])
        elif op.name in ("R", "RX") and op.tag == "REFILL":
            if lost in qubits:
                lost, role = None, None
        elif op.name in ("M", "MX", "MR"):
            if lost in qubits:
                noise(lost)
            out.append(op)
            if lost in qubits:
                lost, role = None, None
        else:
            out.append(op)
    return out


def keyset(dets: list[list[int]], obs: list[bool]) -> set[tuple[tuple[int, ...], bool]]:
    return {(tuple(d), o) for d, o in zip(dets, obs, strict=True)}


def sample_events(problem: LossProblem, n: int, seed: int) -> list[int]:
    reachable = np.unique(problem.model.measurement_to_loss.indices)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(reachable), size=min(n, len(reachable)), replace=False)
    return sorted({0, int(reachable[-1]), *reachable[pick].tolist()})


CASES = [
    (Variant.MIDSWAP, (), ""),
    (Variant.MIDSWAP, ("Z_0",), ""),
    (Variant.SWAP, (), ""),
    (Variant.METEOR, ("X_0",), ""),
    (Variant.ROTATED, (), ""),
]


@pytest.mark.parametrize(("variant", "detectors", "observable"), CASES)
def test_pauli_rows_match_per_event_envelope(variant, detectors, observable) -> None:
    problem = LossProblem.build(bundle(variant), detectors, observable)
    rows = EventRows.build(problem, Envelope.PAULI)
    assert rows.envelope is Envelope.PAULI and rows.num_loss == problem.num_loss
    assert rows.reachable.all() and np.all(rows.dem.p == 0.5)
    assert rows.counts().sum() == rows.num_rows == rows.dem.num_errors
    assert rows.num_detectors == problem.num_detectors
    for e in sample_events(problem, SAMPLED_EVENTS, seed=len(detectors)):
        ref = parse_errors(
            gauge_tolerant_dem(pauli_envelope_reference(problem.pauli_free_circuit, e)),
            obs_index=problem.obs_index,
        )
        assert set(rows.event_keys(e)) == keyset(ref.dets, ref.obs), e
        assert all(p == 0.5 for p in ref.p)


@pytest.mark.parametrize(("variant", "detectors", "observable"), CASES)
def test_remove_gates_rows_match_per_event_dems(variant, detectors, observable) -> None:
    problem = LossProblem.build(bundle(variant), detectors, observable)
    events = sample_events(problem, SAMPLED_EVENTS, seed=7)
    rows = EventRows.build(problem, Envelope.REMOVE_GATES, events=events)
    regen = LossModel.from_circuit(problem.pauli_free_circuit)
    assert rows.reachable.sum() == len(events)
    for e in events:
        ref = parse_errors(
            gauge_tolerant_dem(circuit_from_loss_events(regen, [e])), obs_index=problem.obs_index
        )
        got = rows.event_dem(e)
        assert got.column_keys() == [(tuple(d), o) for d, o in zip(ref.dets, ref.obs, strict=True)]
        assert got.p.tolist() == ref.p  # same DEM order and probabilities


def test_unreachable_events_have_no_rows() -> None:
    circuit = stim.Circuit(
        """
        R 0 1 2
        TICK
        I_ERROR[loss](0.1) 0 2
        CX 0 1
        TICK
        R[REFILL] 2
        I_ERROR[loss](0.2) 1
        CX 1 2
        M 0 1 2
        DETECTOR(0, 0, 0) rec[-3]
        DETECTOR(1, 0, 0) rec[-2]
        DETECTOR(2, 0, 0) rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """
    )
    from atomloss.circuits.bundle import CircuitBundle as Bundle

    tiny = Bundle(circuit, bundle(Variant.MIDSWAP).spec, 1, MIX, 1, 1, (("Z_0",),) * 3, ("Z_0",))
    problem = LossProblem.build(tiny, (), "")
    for envelope in Envelope:
        rows = EventRows.build(problem, envelope)
        np.testing.assert_array_equal(rows.reachable, [True, False, True])
        assert rows.counts()[1] == 0 and rows.counts()[0] > 0 and rows.counts()[2] > 0
        assert rows.event_keys(1) == []
    pauli = EventRows.build(problem, Envelope.PAULI)
    # event 0 on qubit 0: X at the loss (= before its CX as control) spreads to qubits 1 and 2,
    # X before the measurement flips D0 only; Z errors flip nothing
    assert set(pauli.event_keys(0)) == {((0,), False), ((0, 1, 2), True)}


def test_envelope_rejects_unsupported_gates() -> None:
    base = "R 0 1\nI_ERROR[loss](0.1) 0\n{}\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    for gate in ("SWAP 0 1", "CZ 0 1", "DEPOLARIZE1(0.1) 0"):
        with pytest.raises(ValueError, match="Pauli envelope"):
            pauli_envelope_rows(stim.Circuit(base.format(gate)), 0, 1)
    ok = pauli_envelope_rows(stim.Circuit(base.format("SWAP[SHUTTLING_SWAP] 0 1")), 0, 1)
    assert keyset(ok[0][0], ok[0][1]) == {((0,), False)}  # the atom moved to qubit 1


def test_rows_layout_and_round_trip() -> None:
    problem = LossProblem.build(bundle(Variant.MIDSWAP), (), "")
    rows = EventRows.build(problem, Envelope.PAULI)
    assert EventRows.build(problem, Envelope.PAULI) is rows  # memoised per problem
    again = EventRows.from_arrays(rows.to_arrays())
    assert again.envelope is rows.envelope
    np.testing.assert_array_equal(again.event_ptr, rows.event_ptr)
    np.testing.assert_array_equal(again.reachable, rows.reachable)
    assert again.dem.column_keys() == rows.dem.column_keys()
    np.testing.assert_array_equal(again.dem.p, rows.dem.p)
    bits = rows.row_bitsets()
    flag = 1 << problem.num_detectors
    for r, (dets, obs) in enumerate(rows.dem.column_keys()[:50]):
        assert bits[r] == sum(1 << d for d in dets) + (flag if obs else 0)
    e = 5
    sub = rows.event_dem(e)
    assert sub.column_keys() == rows.event_keys(e) == rows.dem.column_keys()[rows.rows(e)]


def test_remove_gates_parallel_and_cached(tmp_path) -> None:
    problem = LossProblem.build(bundle(Variant.MIDSWAP), ("Z_0",), "")
    serial = EventRows.build(problem, Envelope.REMOVE_GATES)
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(2) as pool:
        fresh = LossProblem.build(problem.bundle, ("Z_0",), "")
        parallel = EventRows.build(fresh, Envelope.REMOVE_GATES, map_fn=pool.imap)
    assert parallel.dem.column_keys() == serial.dem.column_keys()
    np.testing.assert_array_equal(parallel.event_ptr, serial.event_ptr)
    cache = PrepCache(tmp_path)
    first = LossProblem.build(problem.bundle, ("Z_0",), "")
    built = EventRows.build(first, Envelope.REMOVE_GATES, cache=cache)
    assert len(cache.entries("event_rows")) == 1

    def refuse(*_: object) -> list[object]:
        raise AssertionError("rows should come from the cache")

    second = LossProblem.build(problem.bundle, ("Z_0",), "")
    loaded = EventRows.build(second, Envelope.REMOVE_GATES, cache=cache, map_fn=refuse)
    assert loaded.dem.column_keys() == built.dem.column_keys() == serial.dem.column_keys()
    np.testing.assert_array_equal(loaded.dem.p, serial.dem.p)
    np.testing.assert_array_equal(loaded.reachable, serial.reachable)
    # the Pauli envelope is cheap and never cached
    EventRows.build(second, Envelope.PAULI, cache=cache, map_fn=refuse)
    assert len(cache.entries()) == 1
    # rows depend on the structure only: other loss and Pauli rates (a p sweep, another noise
    # composition) reuse the entry, and the reused rows equal freshly computed ones
    for scale in (0.5, 2.0):
        rates = NoiseRates(**{k: v * scale for k, v in vars_of(MIX).items()})
        rates = dataclasses.replace(rates, idle_loss=rates.idle_loss * 1.7)
        other = LossProblem.build(build_circuit(problem.bundle.spec, 3, rates), ("Z_0",), "")
        assert not np.array_equal(other.model.loss_prob, problem.model.loss_prob)
        reused = EventRows.build(other, Envelope.REMOVE_GATES, cache=cache, map_fn=refuse)
        assert reused.dem.column_keys() == serial.dem.column_keys()
    fresh_rows = EventRows.build(  # the rows really are independent of the rates
        LossProblem.build(other.bundle, ("Z_0",), ""), Envelope.REMOVE_GATES
    )
    assert fresh_rows.dem.column_keys() == serial.dem.column_keys()
    np.testing.assert_array_equal(fresh_rows.dem.p, serial.dem.p)
    np.testing.assert_array_equal(fresh_rows.event_ptr, serial.event_ptr)
    assert len(cache.entries()) == 1
    # a structural change (no idle loss: fewer loss events) is a different entry
    no_idle = dataclasses.replace(MIX, idle_loss=0.0)
    changed = LossProblem.build(build_circuit(problem.bundle.spec, 3, no_idle), ("Z_0",), "")
    EventRows.build(changed, Envelope.REMOVE_GATES, cache=cache)
    assert len(cache.entries()) == 2
    with pytest.raises(ValueError):
        EventRows.build(second, Envelope.PAULI, events=[problem.num_loss])
