"""Exact regeneration of the circuit seen by one loss pattern (the reference path).

``circuit_from_loss_events`` starts from ``circuit_without_loss``, removes every gate touching a
lost atom, and inserts ``X_ERROR(0.5)`` + ``Z_ERROR(0.5)`` before each lost measurement target so
its outcome is random in either basis. Noise channels on lost atoms are kept. When removing a loss
instruction merges two measurement instructions, the randomization goes right before the input
instruction of the lost target, not before the merged one (where it would also hit an earlier,
unlost measurement of the same qubit); no circuit built by ``atomloss.circuits`` merges
measurements. Untouched instruction runs are copied as circuit slices, so a pattern costs time
proportional to the instructions it changes (plus one linear copy in C++).
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable

import numpy as np
import stim

from atomloss.loss.model import (
    PLAN_GATE1,
    PLAN_GATE2,
    PLAN_MEASURE,
    LossModel,
    RegenPlan,
    flat_instructions,
)

OBSERVABLE_TAG = "OBSERVABLE"
_TAG_UNSAFE = frozenset("]\\\r\n")  # tag characters that would need escaping in circuit text


def circuit_from_loss_events(
    circuit: stim.Circuit | LossModel, events: Iterable[int]
) -> stim.Circuit:
    """Circuit of ``circuit`` under the loss events ``events`` (loss ids, any order).

    Pass a ``LossModel`` when regenerating many patterns of one circuit; a ``stim.Circuit`` is
    analysed on every call.
    """
    model = circuit if isinstance(circuit, LossModel) else LossModel.from_circuit(circuit)
    ids = np.unique(np.fromiter((int(e) for e in events), dtype=np.int64))
    if len(ids) and (ids[0] < 0 or ids[-1] >= model.num_loss):
        raise ValueError(f"loss ids must lie in [0, {model.num_loss}), got {ids.tolist()}")
    source = model.circuit_without_loss
    if not len(ids):
        return source.copy()
    dropped = model.loss_to_gate.mask(ids, model.num_gates)
    lost = model.loss_to_measurement.mask(ids, model.num_measurements)

    plan = model.regen_plan
    hit = np.zeros(len(plan.kind), dtype=np.bool_)
    for kinds, flags in (((PLAN_GATE1, PLAN_GATE2), dropped), ((PLAN_MEASURE,), lost)):
        sel = np.isin(plan.kind, kinds)
        cum = np.concatenate([[0], np.cumsum(flags)])
        start = plan.start[sel]
        hit[sel] = cum[start + plan.count[sel]] > cum[start]
    affected = np.flatnonzero(hit)

    # Replacement instructions are written as text and parsed: stim's parser fuses equal
    # neighbours exactly like per-target append() calls, and is far faster than append().
    out = stim.Circuit()
    text: list[str] = []

    def flush() -> None:
        nonlocal out
        if text:
            out += stim.Circuit("\n".join(text))
            text.clear()

    prev = 0
    for i in affected.tolist():
        if i > prev:
            flush()
            out += source[prev:i]
        prev = i + 1
        start, stop = int(plan.start[i]), int(plan.start[i] + plan.count[i])
        if plan.kind[i] == PLAN_MEASURE:
            if plan.meas_first[start + 1 : stop].any():
                flush()
                _append_merged_measurement(out, source[i], plan, lost, start, stop)
                continue
            for q in plan.meas_qubits[start:stop][lost[start:stop]].tolist():
                text.append(f"X_ERROR(0.5) {q}\nZ_ERROR(0.5) {q}")
            flush()
            out += source[i : i + 1]
            continue
        assert plan.kind[i] in (PLAN_GATE1, PLAN_GATE2)
        qubits = plan.gate_qubits[start:stop][~dropped[start:stop]]
        if plan.kind[i] == PLAN_GATE1:
            qubits = qubits[:, 0]
        if not len(qubits):
            continue
        op = source[i]
        if _TAG_UNSAFE.isdisjoint(op.tag):
            header = f"{op.name}[{op.tag}]" if op.tag else op.name
            text.append(f"{header} {' '.join(map(str, qubits.ravel().tolist()))}")
        else:
            flush()
            out.append(op.name, qubits.ravel().tolist(), tag=op.tag)
    flush()
    if prev < len(source):
        out += source[prev:]
    return out


def _append_merged_measurement(
    out: stim.Circuit, op: object, plan: RegenPlan, lost: np.ndarray, start: int, stop: int
) -> None:
    """Append a measurement instruction that merged several input instructions, randomizing each
    lost target right before the input instruction it belongs to (an earlier measurement of the
    same qubit in the merged instruction must stay unaffected)."""
    assert isinstance(op, stim.CircuitInstruction)
    targets = op.targets_copy()
    args = op.gate_args_copy()
    qubits, flags = plan.meas_qubits[start:stop], lost[start:stop]
    bounds = [*np.flatnonzero(plan.meas_first[start:stop]).tolist(), stop - start]
    for lo, hi in itertools.pairwise(bounds):
        for q in qubits[lo:hi][flags[lo:hi]].tolist():
            out.append("X_ERROR", [q], 0.5)
            out.append("Z_ERROR", [q], 0.5)
        out.append(op.name, targets[lo:hi], args, tag=op.tag)


def gauge_tolerant_dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """Detector error model of a circuit whose observables may be non-deterministic.

    Every observable becomes a ``DETECTOR[OBSERVABLE]`` over the parity of all its
    ``OBSERVABLE_INCLUDE`` records, appended after the last instruction (so the circuit's detector
    ids are kept), the DEM is built with ``allow_gauge_detectors=True,
    approximate_disjoint_errors=True`` (no decomposition), and those detectors are mapped back to
    ``L{k}`` (``logical_observable L{k}`` declarations; instruction tags dropped). Gauge
    randomness from dropped gates shows up as ``error(0.5)`` mechanisms. Requires a flat circuit;
    observables may only include measurement records.
    """
    converted = stim.Circuit()
    records: dict[int, set[int]] = {}  # observable -> absolute measurement ids (parity)
    num_meas = num_dets = 0
    for op in flat_instructions(circuit):
        if op.name == "OBSERVABLE_INCLUDE":
            parity = records.setdefault(int(op.gate_args_copy()[0]), set())
            for t in op.targets_copy():
                if not t.is_measurement_record_target:
                    raise ValueError(f"only measurement-record targets are supported in {op}")
                parity ^= {num_meas + t.value}
            continue
        converted.append(op)
        num_meas += op.num_measurements
        num_dets += op.name == "DETECTOR"
    observable_of: dict[int, int] = {}  # converted detector id -> observable index
    for index in sorted(records):
        observable_of[num_dets + len(observable_of)] = index
        targets = [stim.target_rec(m - num_meas) for m in sorted(records[index])]
        converted.append("DETECTOR", targets, tag=OBSERVABLE_TAG)
    dem = converted.detector_error_model(
        allow_gauge_detectors=True, approximate_disjoint_errors=True
    )
    out = stim.DetectorErrorModel()
    for inst in dem:
        if not isinstance(inst, stim.DemInstruction):
            raise ValueError("unexpected DEM block")
        targets = [t for t in inst.targets_copy() if isinstance(t, stim.DemTarget)]
        if inst.type == "error":
            mapped: list[object] = [
                stim.target_logical_observable_id(observable_of[t.val])
                if t.val in observable_of
                else stim.target_relative_detector_id(t.val)
                for t in targets
            ]
            out.append("error", inst.args_copy(), mapped)
        elif inst.type == "detector":
            (t,) = targets
            if t.val in observable_of:
                lid = stim.target_logical_observable_id(observable_of[t.val])
                out.append("logical_observable", [], [lid])
            else:
                out.append("detector", inst.args_copy(), [stim.target_relative_detector_id(t.val)])
        else:
            raise ValueError(f"unexpected DEM instruction {inst.type}")
    return out
