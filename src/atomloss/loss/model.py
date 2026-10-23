"""Loss model of a stim loss circuit: which gates and measurements each loss event affects.

A loss circuit marks every place where an atom can be lost with ``I_ERROR[loss](p) q...``; each
target is one independent loss event, numbered in flat circuit order. A lost atom stays lost until
it is measured (every measurement acts as an implicit refill) or refilled by ``R[REFILL]``; while
it is lost every gate touching it is dropped and its measurement outcome is random.
``SWAP[SHUTTLING_SWAP]`` moves atoms, so it moves their loss state and is never dropped; a plain
``SWAP`` is a droppable gate that does not move loss state. Plain resets do not clear loss.

Counters: gates are numbered per target for one-qubit gates and per pair for two-qubit gates
(shuttling swaps included, although no loss is ever associated with them); measurements are
numbered per target of M / MX / MR.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import stim

from atomloss.circuits.tags import LOSS_TAG, REFILL_TAG, SHUTTLING_SWAP_TAG

GATES_1Q = frozenset({"H", "X", "Y", "Z", "S", "S_DAG", "SQRT_Y", "SQRT_Y_DAG"})
GATES_2Q = frozenset({"CX", "CZ", "SWAP"})
RESETS = frozenset({"R", "RX"})
MEASUREMENTS = frozenset({"M", "MX", "MR"})
ANNOTATIONS = frozenset({"QUBIT_COORDS", "TICK", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"})
PAULI_NOISE = frozenset(
    {
        "DEPOLARIZE1",
        "DEPOLARIZE2",
        "X_ERROR",
        "Y_ERROR",
        "Z_ERROR",
        "PAULI_CHANNEL_1",
        "PAULI_CHANNEL_2",
    }
)
NOOP_NOISE = frozenset({"I_ERROR", "II_ERROR"})  # untagged identity channels: kept, no effect

# Kinds of circuit_without_loss instructions in the regeneration plan.
PLAN_OTHER, PLAN_GATE1, PLAN_GATE2, PLAN_MEASURE = 0, 1, 2, 3


@dataclass(frozen=True, slots=True, eq=False)
class Csr:
    """Compressed sparse rows of int ids; every row is sorted ascending."""

    indptr: np.ndarray  # int64 [n_rows + 1]
    indices: np.ndarray  # int32 [nnz]

    @classmethod
    def from_pairs(cls, rows: np.ndarray, cols: np.ndarray, num_rows: int) -> Csr:
        """Rows ``num_rows`` holding ``cols[i]`` in row ``rows[i]`` (duplicates kept)."""
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        order = np.lexsort((cols, rows))
        indptr = np.zeros(num_rows + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=num_rows), out=indptr[1:])
        return cls(indptr=indptr, indices=cols[order].astype(np.int32))

    @classmethod
    def from_lists(cls, rows: list[list[int]]) -> Csr:
        lengths = np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows))
        indptr = np.zeros(len(rows) + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr[1:])
        flat = [v for r in rows for v in r]
        return cls(indptr=indptr, indices=np.asarray(flat, dtype=np.int32))

    @property
    def num_rows(self) -> int:
        return len(self.indptr) - 1

    @property
    def nnz(self) -> int:
        return len(self.indices)

    def row(self, i: int) -> np.ndarray:
        return self.indices[self.indptr[i] : self.indptr[i + 1]]

    def lengths(self) -> np.ndarray:
        """int64 [n_rows] entries per row."""
        return np.diff(self.indptr)

    def take(self, rows: np.ndarray) -> np.ndarray:
        """Concatenated entries (int64) of ``rows``, in the given row order."""
        rows = np.asarray(rows, dtype=np.int64)
        start = self.indptr[rows]
        lengths = self.indptr[rows + 1] - start
        offsets = np.arange(int(lengths.sum()), dtype=np.int64)
        offsets -= np.repeat(np.cumsum(lengths) - lengths, lengths)
        return self.indices[np.repeat(start, lengths) + offsets].astype(np.int64)

    def mask(self, rows: np.ndarray, num_cols: int) -> np.ndarray:
        """bool [num_cols]: union of the entries of ``rows``."""
        out = np.zeros(num_cols, dtype=np.bool_)
        out[self.take(rows)] = True
        return out

    def to_lists(self) -> list[list[int]]:
        return [self.row(i).tolist() for i in range(self.num_rows)]


@dataclass(frozen=True, slots=True, eq=False)
class RegenPlan:
    """Per instruction of ``circuit_without_loss``: its kind and the gate / measurement ids it
    covers (``start`` .. ``start + count``; ``count`` is 0 for other instructions), plus the
    qubits of every gate and measurement id. Removing loss and refill instructions can merge
    neighbouring input instructions into one; ``meas_first`` marks where each input measurement
    instruction begins, so lost measurements are randomized right before their own instruction."""

    kind: np.ndarray  # int8 [n_instructions]
    start: np.ndarray  # int64 [n_instructions]
    count: np.ndarray  # int64 [n_instructions]
    gate_qubits: np.ndarray  # int64 [num_gates, 2]; second column -1 for one-qubit gates
    meas_qubits: np.ndarray  # int64 [num_measurements]
    meas_first: np.ndarray  # bool [num_measurements]: first target of an input instruction


@dataclass(frozen=True, slots=True, eq=False)
class LossModel:
    """Loss-event tables of a loss circuit (see the module docstring for the semantics)."""

    circuit: stim.Circuit  # input loss circuit
    num_loss: int
    num_measurements: int
    num_gates: int
    loss_prob: np.ndarray  # float64 [L]: I_ERROR[loss] argument of each loss event
    loss_to_gate: Csr  # [L] -> gates dropped while the atom stays lost
    gate_to_loss: Csr  # [num_gates]
    loss_to_measurement: Csr  # [L] -> at most one measurement (the first after the loss)
    measurement_to_loss: Csr  # [num_measurements]
    circuit_without_loss: stim.Circuit  # noisy circuit, I_ERROR[loss] and R[REFILL] removed
    pauli_free_circuit: stim.Circuit  # loss circuit with Pauli noise removed (keeps loss/refill)
    regen_plan: RegenPlan  # instruction map of circuit_without_loss, used by regen

    @classmethod
    def from_circuit(cls, circuit: stim.Circuit) -> LossModel:
        """Build the tables in one pass over the (flat) circuit.

        Raises ValueError for instructions outside the supported vocabulary and for classically
        controlled gates. A circuit with REPEAT blocks is flattened first.
        """
        if any(isinstance(op, stim.CircuitRepeatBlock) for op in circuit):
            circuit = circuit.flattened()
        return _Builder(circuit).build()


def flat_instructions(circuit: stim.Circuit) -> Iterator[stim.CircuitInstruction]:
    """The instructions of a flat circuit (ValueError on REPEAT blocks)."""
    for op in circuit:
        if not isinstance(op, stim.CircuitInstruction):
            raise ValueError("a flat circuit (no REPEAT blocks) is required")
        yield op


def strip_pauli_noise(circuit: stim.Circuit) -> stim.Circuit:
    """Remove every Pauli noise channel; measurements lose their flip probability and tag.

    Loss and refill instructions are kept.
    """
    out = stim.Circuit()
    prev = 0
    for t, op in enumerate(flat_instructions(circuit)):
        if op.name in PAULI_NOISE or op.name in MEASUREMENTS:
            if t > prev:
                out += circuit[prev:t]
            if op.name in MEASUREMENTS:
                out.append(op.name, op.targets_copy())
            prev = t + 1
    if prev < len(circuit):
        out += circuit[prev:]
    return out


def splice(circuit: stim.Circuit, removed: list[int]) -> tuple[stim.Circuit, np.ndarray]:
    """``circuit`` without the instructions ``removed`` (ascending indices).

    Kept runs are copied as slices, so stim fuses equal neighbours at the seams exactly as
    appending the kept instructions one by one would. Also returns, per source instruction, its
    index in the output (-1 for removed ones; fused instructions share an index).
    """
    out = stim.Circuit()
    where = np.full(len(circuit), -1, dtype=np.int64)
    prev = 0
    for stop in [*removed, len(circuit)]:
        if stop > prev:
            out += circuit[prev:stop]
            first = len(out) - (stop - prev)  # one less if the seam fused
            where[prev:stop] = np.arange(first, len(out))
        prev = stop + 1
    return out, where


def qubit_targets(op: stim.CircuitInstruction) -> np.ndarray:
    """int64 qubit ids of an instruction whose targets must all be qubits."""
    targets = op.targets_copy()
    qubits = [t.value for t in targets if t.is_qubit_target]
    if len(qubits) != len(targets):
        raise ValueError(f"unsupported non-qubit target (classically controlled?) in {op}")
    return np.asarray(qubits, dtype=np.int64)


def disjoint_chunks(items: np.ndarray) -> list[np.ndarray]:
    """Split rows of ``items`` ([n] qubits or [n, 2] pairs) into consecutive runs whose qubits
    are pairwise distinct, so each run can be processed with vectorised numpy indexing."""
    flat = items.reshape(len(items), -1)
    if len(np.unique(flat)) == flat.size:
        return [items]
    chunks: list[np.ndarray] = []
    used: set[int] = set()
    begin = 0
    for i, row in enumerate(flat.tolist()):
        if used.intersection(row):
            chunks.append(items[begin:i])
            used = set()
            begin = i
        used.update(row)
    chunks.append(items[begin:])
    return chunks


class _Builder:
    """Single pass over a flat loss circuit.

    Each atom slot carries a "life" id; a measurement or refill starts a new life on that qubit,
    and a shuttling swap exchanges the lives of its two qubits. A loss event belongs to the life
    of its qubit, and a gate or measurement touching a life at instruction t is affected by the
    events of that life recorded before t.
    """

    def __init__(self, circuit: stim.Circuit) -> None:
        self.circuit = circuit
        self.life = np.arange(circuit.num_qubits, dtype=np.int64)
        self.next_life = circuit.num_qubits
        self.num_gates = 0
        self.num_meas = 0
        # Per loss event / gate touch / measurement touch: (id, life, instruction index).
        self.ev_life: list[np.ndarray] = []
        self.ev_time: list[np.ndarray] = []
        self.ev_prob: list[np.ndarray] = []
        self.gt_gate: list[np.ndarray] = []
        self.gt_life: list[np.ndarray] = []
        self.gt_time: list[np.ndarray] = []
        self.mt_meas: list[np.ndarray] = []
        self.mt_life: list[np.ndarray] = []
        self.mt_time: list[np.ndarray] = []
        n = len(circuit)
        self.removed: list[int] = []  # loss and refill instructions (not in circuit_without_loss)
        self.kind = np.full(n, PLAN_OTHER, dtype=np.int8)
        self.start = np.zeros(n, dtype=np.int64)
        self.count = np.zeros(n, dtype=np.int64)
        self.gate_qubits: list[np.ndarray] = []
        self.meas_qubits: list[np.ndarray] = []
        self.meas_first: list[np.ndarray] = []

    def build(self) -> LossModel:
        for t, op in enumerate(flat_instructions(self.circuit)):
            self._instruction(t, op)
        num_loss = sum(len(x) for x in self.ev_life)
        ev_life = _cat(self.ev_life)
        ev_time = _cat(self.ev_time)
        horizon = len(self.circuit) + 1
        touch, events = _affected(ev_life, ev_time, _cat(self.gt_life), _cat(self.gt_time), horizon)
        gates = _cat(self.gt_gate)[touch]
        mtouch, mevents = _affected(
            ev_life, ev_time, _cat(self.mt_life), _cat(self.mt_time), horizon
        )
        meas = _cat(self.mt_meas)[mtouch]
        without, where = splice(self.circuit, self.removed)
        kept = where >= 0
        idx = where[kept]
        plan_kind = np.zeros(len(without), dtype=np.int8)
        plan_start = np.zeros(len(without), dtype=np.int64)
        plan_kind[idx[::-1]] = self.kind[kept][::-1]  # first instruction of a fused run wins
        plan_start[idx[::-1]] = self.start[kept][::-1]
        plan_count = np.bincount(idx, weights=self.count[kept], minlength=len(without))
        return LossModel(
            circuit=self.circuit,
            num_loss=num_loss,
            num_measurements=self.num_meas,
            num_gates=self.num_gates,
            loss_prob=_cat(self.ev_prob, np.float64),
            loss_to_gate=Csr.from_pairs(events, gates, num_loss),
            gate_to_loss=Csr.from_pairs(gates, events, self.num_gates),
            loss_to_measurement=Csr.from_pairs(mevents, meas, num_loss),
            measurement_to_loss=Csr.from_pairs(meas, mevents, self.num_meas),
            circuit_without_loss=without,
            pauli_free_circuit=strip_pauli_noise(self.circuit),
            regen_plan=RegenPlan(
                kind=plan_kind,
                start=plan_start,
                count=plan_count.astype(np.int64),
                gate_qubits=_cat(self.gate_qubits).reshape(-1, 2),
                meas_qubits=_cat(self.meas_qubits),
                meas_first=_cat(self.meas_first, np.bool_),
            ),
        )

    def _plan(self, t: int, kind: int, start: int, count: int) -> None:
        self.kind[t], self.start[t], self.count[t] = kind, start, count

    def _new_lives(self, qubits: np.ndarray) -> None:
        n = len(qubits)
        self.life[qubits] = np.arange(self.next_life, self.next_life + n, dtype=np.int64)
        self.next_life += n

    def _instruction(self, t: int, op: stim.CircuitInstruction) -> None:
        name, tag = op.name, op.tag
        if tag == LOSS_TAG:
            if name != "I_ERROR":
                raise ValueError(f"the '{LOSS_TAG}' tag is only allowed on I_ERROR: {op}")
            qubits = qubit_targets(op)
            (p,) = op.gate_args_copy()
            self.ev_life.append(self.life[qubits])
            self.ev_time.append(np.full(len(qubits), t, dtype=np.int64))
            self.ev_prob.append(np.full(len(qubits), p, dtype=np.float64))
            self.removed.append(t)
        elif name in GATES_2Q:
            pairs = qubit_targets(op).reshape(-1, 2)
            n = len(pairs)
            self.gate_qubits.append(pairs.ravel())
            if tag == SHUTTLING_SWAP_TAG:
                if name != "SWAP":
                    raise ValueError(
                        f"the '{SHUTTLING_SWAP_TAG}' tag is only allowed on SWAP: {op}"
                    )
                for chunk in disjoint_chunks(pairs):
                    a, b = chunk[:, 0], chunk[:, 1]
                    life_a = self.life[a]
                    self.life[a] = self.life[b]
                    self.life[b] = life_a
            else:
                gates = np.arange(self.num_gates, self.num_gates + n, dtype=np.int64)
                self.gt_gate.append(np.concatenate([gates, gates]))
                self.gt_life.append(
                    np.concatenate([self.life[pairs[:, 0]], self.life[pairs[:, 1]]])
                )
                self.gt_time.append(np.full(2 * n, t, dtype=np.int64))
            self._plan(t, PLAN_GATE2, self.num_gates, n)
            self.num_gates += n
        elif name in GATES_1Q:
            qubits = qubit_targets(op)
            n = len(qubits)
            self.gate_qubits.append(np.stack([qubits, np.full(n, -1)], axis=1).ravel())
            self.gt_gate.append(np.arange(self.num_gates, self.num_gates + n, dtype=np.int64))
            self.gt_life.append(self.life[qubits])
            self.gt_time.append(np.full(n, t, dtype=np.int64))
            self._plan(t, PLAN_GATE1, self.num_gates, n)
            self.num_gates += n
        elif name in MEASUREMENTS:
            qubits = qubit_targets(op)
            self.meas_qubits.append(qubits)
            self.meas_first.append(np.arange(len(qubits)) == 0)
            k = self.num_meas
            for chunk in disjoint_chunks(qubits):
                n = len(chunk)
                self.mt_meas.append(np.arange(k, k + n, dtype=np.int64))
                self.mt_life.append(self.life[chunk])
                self.mt_time.append(np.full(n, t, dtype=np.int64))
                self._new_lives(chunk)  # implicit refill
                k += n
            self._plan(t, PLAN_MEASURE, self.num_meas, len(qubits))
            self.num_meas = k
        elif name in RESETS:
            if tag == REFILL_TAG:
                self._new_lives(np.unique(qubit_targets(op)))
                self.removed.append(t)
        elif name not in ANNOTATIONS and name not in PAULI_NOISE and name not in NOOP_NOISE:
            raise ValueError(f"unsupported instruction in a loss circuit: {op}")


def _cat(parts: list[np.ndarray], dtype: type = np.int64) -> np.ndarray:
    return np.concatenate(parts).astype(dtype, copy=False) if parts else np.zeros(0, dtype=dtype)


def _affected(
    ev_life: np.ndarray,
    ev_time: np.ndarray,
    touch_life: np.ndarray,
    touch_time: np.ndarray,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(touch index, loss id) for every loss event on a touch's life recorded before the touch."""
    order = np.lexsort((ev_time, ev_life))
    keys = ev_life[order] * horizon + ev_time[order]
    lo = np.searchsorted(keys, touch_life * horizon, side="left")
    hi = np.searchsorted(keys, touch_life * horizon + touch_time, side="left")
    lengths = hi - lo
    total = int(lengths.sum())
    touch = np.repeat(np.arange(len(touch_life), dtype=np.int64), lengths)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    return touch, order[np.repeat(lo, lengths) + offsets]
