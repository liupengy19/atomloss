"""Flat integer program of a loss circuit for the numba frame samplers.

``compile_program(model)`` walks ``model.circuit_without_loss`` once and emits one *op* per target
(per pair for two-qubit gates and two-qubit noise), in circuit order, so op order is time order.
Gate and measurement ids follow ``LossModel`` exactly (gates per target / pair, shuttling swaps
included; measurements per target of M / MX / MR), and the compiler checks its counts and the
qubits of every gate and measurement against the model. Loss and refill instructions are not part
of ``circuit_without_loss``: their whole effect lives in the model's tables, which the program
carries over as CSR arrays.

- **Slots.** A gate that some loss event can drop gets a slot; slots are numbered in time order.
  Gates no loss event touches, in particular every ``SWAP[SHUTTLING_SWAP]``, have slot -1 and
  always act. The model has already moved the loss state of shuttled atoms (a shuttle exchanges
  the lives of its qubits), so for the frames a shuttle is a plain SWAP that is never dropped.
- **Loss tables.** loss event -> slots it drops, loss event -> the measurement it makes lost (at
  most one: the first measurement of the atom after the loss, which also refills it), and the
  probability of every event.
- **Noise sites.** One per target (or pair) of a Pauli channel with non-zero total probability,
  and one per noisy measurement target (``M(p)``: a record flip). A site is a list of disjoint
  components (a Pauli on one or two qubits, or the record flip), sampled as "the site fires with
  its total probability, then one component by its conditional probability".
- **Outputs.** Detectors then observables, each a list of absolute measurement ids (XOR).

Vocabulary: what ``LossModel`` accepts, except the deterministic Pauli gates X, Y and Z
(ValueError). The frame samplers report detection events relative to each pattern's own noiseless
circuit, exactly as ``circuit_from_loss_events`` + a stim sampler does. Dropping a deterministic
Pauli gate changes the noiseless outcomes themselves, which that convention cannot show, so those
circuits are rejected. H / S / CZ-type gates are compiled (``FrameProgram.css`` is then False):
the samplers still equal the regenerated circuits in distribution, but dropping such a gate can
change the noiseless value of a detector of the pattern's circuit away from the loss-free one,
and that change goes unseen. For CSS circuits (R / RX / M / MX / MR / CX / SWAP plus Pauli
noise) the all-zero record is a noiseless run of every gate-deleted circuit, so both coincide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import stim

from atomloss.loss.frames.kernels import (
    OP_CX,
    OP_CZ,
    OP_FLIP,
    OP_H,
    OP_M,
    OP_MR,
    OP_MX,
    OP_NOISE1,
    OP_NOISE2,
    OP_R,
    OP_RX,
    OP_S,
    OP_SWAP,
)
from atomloss.loss.model import (
    ANNOTATIONS,
    GATES_1Q,
    GATES_2Q,
    MEASUREMENTS,
    NOOP_NOISE,
    PAULI_NOISE,
    RESETS,
    Csr,
    LossModel,
    flat_instructions,
    qubit_targets,
    strip_pauli_noise,
)

# Noise channel of a site (the DEM check needs the channel, not only its components).
CH_PAULI, CH_DEPOLARIZE1, CH_DEPOLARIZE2, CH_PAULI_CHANNEL, CH_FLIP = 0, 1, 2, 3, 4

GATE_CODES = {
    "CX": OP_CX,
    "CZ": OP_CZ,
    "SWAP": OP_SWAP,
    "H": OP_H,
    "SQRT_Y": OP_H,
    "SQRT_Y_DAG": OP_H,
    "S": OP_S,
    "S_DAG": OP_S,
}
PAULI_GATES = frozenset({"X", "Y", "Z"})
NON_CSS_GATES = frozenset({"CZ", "H", "SQRT_Y", "SQRT_Y_DAG", "S", "S_DAG"})
RESET_CODES = {"R": OP_R, "RX": OP_RX}
MEASURE_CODES = {"M": OP_M, "MX": OP_MX, "MR": OP_MR}
PAULI_BITS = ((0, 0), (1, 0), (1, 1), (0, 1))  # I, X, Y, Z -> (x, z) frame flips
SINGLE_PAULI = {"X_ERROR": 1, "Y_ERROR": 2, "Z_ERROR": 3}


@dataclass(frozen=True, slots=True, eq=False)
class FrameProgram:
    """Op arrays, noise sites, outputs and loss tables of one loss circuit (module docstring)."""

    num_qubits: int
    num_gates: int
    num_measurements: int
    num_detectors: int
    num_observables: int
    num_loss: int
    num_slots: int  # droppable gates
    op_code: np.ndarray  # int32 [n_ops]
    op_a: np.ndarray  # int32 [n_ops]: qubit (first qubit of a pair)
    op_b: np.ndarray  # int32 [n_ops]: second qubit of a pair; measurement id for OP_FLIP
    op_arg: np.ndarray  # int32 [n_ops]: slot | measurement id | site (op codes in ``kernels``)
    site_prob: np.ndarray  # float64 [n_sites]: total probability
    site_channel: np.ndarray  # int8 [n_sites]: CH_*
    site_ptr: np.ndarray  # int64 [n_sites + 1]: components of site s are site_ptr[s]:site_ptr[s+1]
    site_uniform: np.ndarray  # bool [n_sites]: all components equally likely (depolarizing)
    comp_prob: np.ndarray  # float64 [n_comp]: absolute probability of each component
    comp_cum: np.ndarray  # float64 [n_comp]: cumulative conditional probability within its site
    comp_pauli: np.ndarray  # uint8 [n_comp, 4]: (x_a, z_a, x_b, z_b) flips; zeros for OP_FLIP
    outputs: Csr  # [num_detectors + num_observables] -> measurement ids (XOR)
    slot_gate: np.ndarray  # int64 [num_slots]: gate id of each slot
    slot_bits: np.ndarray  # int8 [num_slots]: frame bits a dropped gate depends on (2 or 1)
    loss_prob: np.ndarray  # float64 [num_loss]
    loss_slot: Csr  # [num_loss] -> slots dropped
    loss_meas: Csr  # [num_loss] -> lost measurement (at most one)
    non_css: tuple[str, ...]  # H / S / CZ-type gate names present, sorted

    @property
    def num_ops(self) -> int:
        return len(self.op_code)

    @property
    def num_sites(self) -> int:
        return len(self.site_prob)

    @property
    def num_components(self) -> int:
        return len(self.comp_prob)

    @property
    def num_outputs(self) -> int:
        return self.num_detectors + self.num_observables

    @property
    def css(self) -> bool:
        """True when every gate is CX or SWAP (the conditions of exactness in the docstring)."""
        return not self.non_css


def compile_program(model: LossModel, *, pauli_free: bool = False) -> FrameProgram:
    """The frame program of ``model.circuit_without_loss`` (without Pauli noise and measurement
    flips when ``pauli_free``; the randomization of lost measurements stays).

    Raises ValueError for deterministic Pauli gates and for detector or observable targets that
    are not measurement records.
    """
    source = model.circuit_without_loss
    if pauli_free:
        source = strip_pauli_noise(source)
    return _Compiler(model, source).build()


class _Compiler:
    """One pass over the loss-free circuit; per instruction, its ops as numpy arrays."""

    def __init__(self, model: LossModel, source: stim.Circuit) -> None:
        self.model = model
        self.source = source
        droppable = model.gate_to_loss.lengths() > 0
        self.slot_of_gate = np.where(droppable, np.cumsum(droppable) - 1, -1).astype(np.int64)
        self.ops: list[tuple[np.ndarray, ...]] = []  # (code, a, b, arg) per instruction
        self.gate_qubits: list[np.ndarray] = []  # int64 [k, 2] per gate instruction
        self.gate_codes: list[np.ndarray] = []
        self.meas_qubits: list[np.ndarray] = []
        self.site_prob: list[np.ndarray] = []
        self.site_channel: list[np.ndarray] = []
        self.site_ncomp: list[np.ndarray] = []
        self.site_uniform: list[np.ndarray] = []
        self.comp_prob: list[np.ndarray] = []
        self.comp_cum: list[np.ndarray] = []
        self.comp_pauli: list[np.ndarray] = []
        self.detectors: list[list[int]] = []
        self.observables: dict[int, list[int]] = {}
        self.non_css: set[str] = set()
        self.num_gates = self.num_meas = self.num_sites = 0

    def build(self) -> FrameProgram:
        for op in flat_instructions(self.source):
            self._instruction(op)
        model = self.model
        if self.num_gates != model.num_gates or self.num_meas != model.num_measurements:
            raise AssertionError(
                f"op counters ({self.num_gates} gates, {self.num_meas} measurements) differ from "
                f"the loss model ({model.num_gates}, {model.num_measurements})"
            )
        gate_qubits = _cat(self.gate_qubits, (0, 2))
        if not np.array_equal(gate_qubits, model.regen_plan.gate_qubits):
            raise AssertionError("gate qubits differ from the loss model")
        if not np.array_equal(_cat(self.meas_qubits, (0,)), model.regen_plan.meas_qubits):
            raise AssertionError("measurement qubits differ from the loss model")

        if self.ops:
            code, a, b, arg = (
                np.concatenate(parts).astype(np.int32) for parts in zip(*self.ops, strict=True)
            )
        else:
            code = a = b = arg = np.zeros(0, dtype=np.int32)
        droppable = self.slot_of_gate >= 0
        slot_gate = np.flatnonzero(droppable).astype(np.int64)
        gate_code = _cat(self.gate_codes, (0,))
        slot_bits = np.where(gate_code[slot_gate] <= OP_SWAP, 2, 1).astype(np.int8)
        loss_slot = Csr(
            indptr=model.loss_to_gate.indptr,
            indices=self.slot_of_gate[model.loss_to_gate.indices].astype(np.int32),
        )
        site_ncomp = _cat(self.site_ncomp, (0,))
        site_ptr = np.zeros(len(site_ncomp) + 1, dtype=np.int64)
        np.cumsum(site_ncomp, out=site_ptr[1:])
        num_obs = self.source.num_observables
        rows = self.detectors + [self.observables.get(k, []) for k in range(num_obs)]
        return FrameProgram(
            num_qubits=max(model.circuit.num_qubits, self.source.num_qubits),
            num_gates=self.num_gates,
            num_measurements=self.num_meas,
            num_detectors=len(self.detectors),
            num_observables=num_obs,
            num_loss=model.num_loss,
            num_slots=len(slot_gate),
            op_code=code,
            op_a=a,
            op_b=b,
            op_arg=arg,
            site_prob=_cat(self.site_prob, (0,), np.float64),
            site_channel=_cat(self.site_channel, (0,), np.int8),
            site_ptr=site_ptr,
            site_uniform=_cat(self.site_uniform, (0,), np.bool_),
            comp_prob=_cat(self.comp_prob, (0,), np.float64),
            comp_cum=_cat(self.comp_cum, (0,), np.float64),
            comp_pauli=_cat(self.comp_pauli, (0, 4), np.uint8),
            outputs=Csr.from_lists(rows),
            slot_gate=slot_gate,
            slot_bits=slot_bits,
            loss_prob=np.asarray(model.loss_prob, dtype=np.float64),
            loss_slot=loss_slot,
            loss_meas=model.loss_to_measurement,
            non_css=tuple(sorted(self.non_css)),
        )

    # -- instructions -------------------------------------------------------------------------

    def _emit(self, code: np.ndarray, a: np.ndarray, b: np.ndarray, arg: np.ndarray) -> None:
        self.ops.append((code, a, b, arg))

    def _instruction(self, op: stim.CircuitInstruction) -> None:
        name = op.name
        if name in GATES_1Q:
            if name in PAULI_GATES:
                raise ValueError(
                    f"deterministic Pauli gate in {op} is not allowed: dropping it changes the "
                    "noiseless outcomes, which the frame samplers do not model"
                )
            self._gates(op, qubit_targets(op)[:, None])
        elif name in GATES_2Q:
            self._gates(op, qubit_targets(op).reshape(-1, 2))
        elif name in RESETS:
            qubits = qubit_targets(op)
            n = len(qubits)
            zeros = np.zeros(n, np.int64)
            self._emit(np.full(n, RESET_CODES[name]), qubits, zeros, zeros - 1)
        elif name in MEASUREMENTS:
            self._measurements(op)
        elif name in PAULI_NOISE:
            self._noise(op)
        elif name == "DETECTOR":
            self.detectors.append(self._records(op))
        elif name == "OBSERVABLE_INCLUDE":
            index = int(op.gate_args_copy()[0])
            self.observables.setdefault(index, []).extend(self._records(op))
        elif name in ANNOTATIONS or name in NOOP_NOISE:
            return
        else:
            raise ValueError(f"instruction not handled by the frame samplers: {op}")

    def _gates(self, op: stim.CircuitInstruction, qubits: np.ndarray) -> None:
        """Gates on ``qubits`` (int64 [k, 1] or [k, 2])."""
        k = len(qubits)
        code = GATE_CODES[op.name]
        if op.name in NON_CSS_GATES:
            self.non_css.add(op.name)
        gates = np.arange(self.num_gates, self.num_gates + k, dtype=np.int64)
        a = qubits[:, 0]
        b = qubits[:, 1] if qubits.shape[1] == 2 else np.zeros(k, np.int64)
        self._emit(np.full(k, code), a, b, self.slot_of_gate[gates])
        pairs = qubits if qubits.shape[1] == 2 else np.stack([a, np.full(k, -1)], axis=1)
        self.gate_qubits.append(pairs)
        self.gate_codes.append(np.full(k, code, dtype=np.int64))
        self.num_gates += k

    def _measurements(self, op: stim.CircuitInstruction) -> None:
        qubits = qubit_targets(op)
        k = len(qubits)
        meas = np.arange(self.num_meas, self.num_meas + k, dtype=np.int64)
        args = op.gate_args_copy()
        p = float(args[0]) if args else 0.0
        code = np.full(k, MEASURE_CODES[op.name])
        zeros = np.zeros(k, np.int64)
        if p > 0:  # each measurement is followed by its record flip site
            sites = self._sites(k, [(p, (0, 0, 0, 0))], CH_FLIP)
            self._emit(
                np.stack([code, np.full(k, OP_FLIP)], 1).ravel(),
                np.stack([qubits, qubits], 1).ravel(),
                np.stack([zeros, meas], 1).ravel(),
                np.stack([meas, sites], 1).ravel(),
            )
        else:
            self._emit(code, qubits, zeros, meas)
        self.meas_qubits.append(qubits)
        self.num_meas += k

    def _noise(self, op: stim.CircuitInstruction) -> None:
        name, args = op.name, op.gate_args_copy()
        two = name in ("DEPOLARIZE2", "PAULI_CHANNEL_2")
        qubits = qubit_targets(op).reshape(-1, 2) if two else qubit_targets(op)[:, None]
        if name in SINGLE_PAULI:
            comps = [(args[0], (*PAULI_BITS[SINGLE_PAULI[name]], 0, 0))]
            channel = CH_PAULI
        elif name == "DEPOLARIZE1":
            comps = [(args[0] / 3, (*PAULI_BITS[k], 0, 0)) for k in (1, 2, 3)]
            channel = CH_DEPOLARIZE1
        elif name == "PAULI_CHANNEL_1":
            comps = [(args[k - 1], (*PAULI_BITS[k], 0, 0)) for k in (1, 2, 3)]
            channel = CH_PAULI_CHANNEL
        else:  # two-qubit: component j = 4 * (Pauli on a) + (Pauli on b), j = 1 .. 15
            probs = [args[0] / 15] * 15 if name == "DEPOLARIZE2" else list(args)
            comps = [
                (probs[j - 1], (*PAULI_BITS[j // 4], *PAULI_BITS[j % 4])) for j in range(1, 16)
            ]
            channel = CH_DEPOLARIZE2 if name == "DEPOLARIZE2" else CH_PAULI_CHANNEL
        comps = [(float(p), bits) for p, bits in comps if p > 0]
        if not comps:
            return
        k = len(qubits)
        sites = self._sites(k, comps, channel)
        b = qubits[:, 1] if two else np.zeros(k, np.int64)
        self._emit(np.full(k, OP_NOISE2 if two else OP_NOISE1), qubits[:, 0], b, sites)

    def _sites(
        self, k: int, comps: list[tuple[float, tuple[int, ...]]], channel: int
    ) -> np.ndarray:
        """Register ``k`` sites with the same components; returns their ids (int64 [k])."""
        prob = np.array([p for p, _ in comps], dtype=np.float64)
        pauli = np.array([bits for _, bits in comps], dtype=np.uint8)
        cum = np.cumsum(prob) / prob.sum()
        cum[-1] = 1.0
        self.site_prob.append(np.full(k, prob.sum()))
        self.site_channel.append(np.full(k, channel, dtype=np.int8))
        self.site_ncomp.append(np.full(k, len(comps), dtype=np.int64))
        self.site_uniform.append(np.full(k, bool(np.all(prob == prob[0]))))
        self.comp_prob.append(np.tile(prob, k))
        self.comp_cum.append(np.tile(cum, k))
        self.comp_pauli.append(np.tile(pauli, (k, 1)))
        first = self.num_sites
        self.num_sites += k
        return np.arange(first, first + k, dtype=np.int64)

    def _records(self, op: stim.CircuitInstruction) -> list[int]:
        out = []
        for t in op.targets_copy():
            if not t.is_measurement_record_target:
                raise ValueError(
                    f"detectors and observables may only include measurement records: {op}"
                )
            out.append(self.num_meas + t.value)
        return out


def _cat(parts: list[np.ndarray], empty: tuple[int, ...], dtype: type = np.int64) -> np.ndarray:
    if not parts:
        return np.zeros(empty, dtype=dtype)
    return np.concatenate(parts).astype(dtype, copy=False)
