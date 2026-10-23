"""Fast loss sampler: one stim FlipSimulator for all shots, loss state as packed numpy bits.

The loss-free circuit runs once for the whole batch in a ``stim.FlipSimulator``; the loss state of
every qubit is a packed bit row over shots. A two-qubit gate is applied to every shot and then
undone in the shots where one of its atoms is lost: the post-gate frame bits that the gate moved
are appended to the measurement record (``append_measurement_flips``, packed) and fed back by
classically controlled ``CX/CZ rec[-k] q``. A lost measurement gets ``X_ERROR(0.5)`` and
``Z_ERROR(0.5)`` the same way, its herald bit is set, and the measurement clears the loss
(implicit refill). Detectors and observables are XORs of the real measurement rows.

stim grows the measurement record by reallocating (and page-faulting) the whole table, which makes
the injected rows the dominant cost at large distance. The record is therefore kept within a few
MiB: at checkpoints fixed per batch width, the real measurement rows are copied out and the Pauli
frames move to a fresh simulator (exactly, via the same injection mechanism).

This is exact in distribution for CSS circuits (R / RX / M / MX / MR / CX / SWAP plus Pauli noise),
for which the all-zero record is a valid noiseless run of every gate-deleted circuit; anything else
is rejected. Semantics equal ``circuit_from_loss_events`` + a stim sampler per pattern (see
``atomloss.loss.reference``) with the two-stage layout: ``n_patterns`` loss patterns, each
shared by ``m`` shots (replica-major, shot ``s = j * n_patterns + i``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import stim

from atomloss.loss.batch import ShotBatch
from atomloss.loss.model import (
    LOSS_TAG,
    NOOP_NOISE,
    PAULI_NOISE,
    REFILL_TAG,
    SHUTTLING_SWAP_TAG,
    disjoint_chunks,
    flat_instructions,
    strip_pauli_noise,
)

_GATES = frozenset({"CX", "SWAP"})
_RESETS = frozenset({"R", "RX"})
_MEASUREMENTS = frozenset({"M", "MX", "MR"})
_SKIPPED = frozenset({"TICK", "QUBIT_COORDS", "SHIFT_COORDS"})


# ------------------------------------------------------------------------------------------------
# Compiled program steps
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Seg:
    """Loss-independent instructions (noise, resets, shuttling swaps) run as one stim circuit."""

    circuit: stim.Circuit


@dataclass(frozen=True, slots=True)
class _Loss:
    """Loss events ``first .. first + len(qubits)`` on distinct qubits, probability ``p``."""

    qubits: np.ndarray
    first: int
    p: float


@dataclass(frozen=True, slots=True)
class _Refill:
    qubits: np.ndarray


@dataclass(frozen=True, slots=True)
class _Shuttle:
    """Loss state follows the atoms of a shuttling swap (the frames are swapped by stim)."""

    a: np.ndarray
    b: np.ndarray


@dataclass(frozen=True, slots=True)
class _Gate2:
    """Droppable two-qubit gates on distinct qubits; gate ids ``first .. first + len(a)``."""

    name: str  # "CX" (a controls b) or "SWAP"
    circuit: stim.Circuit
    a: np.ndarray
    b: np.ndarray
    undo: stim.Circuit  # controlled by the 2 * len(a) rows appended by the undo
    first: int


@dataclass(frozen=True, slots=True)
class _Measure:
    """Measurements ``first .. first + len(qubits)`` of distinct qubits."""

    circuit: stim.Circuit
    qubits: np.ndarray
    first: int
    randomize: stim.Circuit  # X then Z flips of each qubit controlled by 2 * len(qubits) rows


type _Step = _Seg | _Loss | _Refill | _Shuttle | _Gate2 | _Measure


def _record_growth(step: _Step) -> int:
    """Upper bound on the measurement-record rows that ``step`` appends."""
    if isinstance(step, _Gate2):
        return 2 * len(step.a)  # undo rows
    if isinstance(step, _Measure):
        return 3 * len(step.qubits)  # randomization rows and the measurements themselves
    return 0


def controlled_paulis(ops: list[tuple[str, int]]) -> stim.Circuit:
    """``C{P} rec q`` for each (P, q): row i of the last ``len(ops)`` appended rows controls op i."""
    n = len(ops)
    return stim.Circuit("\n".join(f"C{p} rec[{i - n}] {q}" for i, (p, q) in enumerate(ops)))


def cx_undo(a: np.ndarray, b: np.ndarray) -> stim.Circuit:
    """Undo of CX(a -> b) from rows [x_a & d, z_b & d]: x_b ^= x_a, z_a ^= z_b."""
    return controlled_paulis([("X", q) for q in b.tolist()] + [("Z", q) for q in a.tolist()])


def swap_undo(a: np.ndarray, b: np.ndarray) -> stim.Circuit:
    """Undo of SWAP(a, b) from rows [(x_a ^ x_b) & d, (z_a ^ z_b) & d] (each row flips both)."""
    k = len(a)
    pairs = list(zip(a.tolist(), b.tolist(), strict=True))
    lines = [f"CX rec[{i - 2 * k}] {p} rec[{i - 2 * k}] {q}" for i, (p, q) in enumerate(pairs)]
    lines += [f"CZ rec[{i - k}] {p} rec[{i - k}] {q}" for i, (p, q) in enumerate(pairs)]
    return stim.Circuit("\n".join(lines))


def _sub_circuit(op: stim.CircuitInstruction, targets: np.ndarray, whole: bool) -> stim.Circuit:
    """``op`` restricted to ``targets`` (all of them when ``whole``), keeping args and tag."""
    out = stim.Circuit()
    if whole:
        out.append(op)
    else:
        out.append(op.name, targets.ravel().tolist(), op.gate_args_copy(), tag=op.tag)
    return out


@dataclass(slots=True)
class _Program:
    steps: list[_Step] = field(default_factory=list)
    num_qubits: int = 0
    num_loss: int = 0
    num_gates: int = 0
    num_measurements: int = 0
    loss_prob: list[float] = field(default_factory=list)
    detectors: list[list[int]] = field(default_factory=list)  # absolute real measurement ids
    observables: dict[int, list[int]] = field(default_factory=dict)


def _qubits(op: stim.CircuitInstruction) -> np.ndarray:
    targets = op.targets_copy()
    qubits = [t.value for t in targets if t.is_qubit_target and not t.is_inverted_result_target]
    if len(qubits) != len(targets):
        raise ValueError(f"unsupported target (record, sweep or inverted) in {op}")
    return np.asarray(qubits, dtype=np.int64)


def _records(op: stim.CircuitInstruction, num_measurements: int) -> list[int]:
    out = []
    for t in op.targets_copy():
        if not t.is_measurement_record_target:
            raise ValueError(f"only measurement-record targets are supported in {op}")
        out.append(num_measurements + t.value)
    return out


def compile_program(circuit: stim.Circuit) -> _Program:
    """Compile a flat loss circuit into sampler steps (one pass)."""
    prog = _Program(num_qubits=circuit.num_qubits)
    seg = stim.Circuit()

    def flush() -> None:
        nonlocal seg
        if len(seg):
            prog.steps.append(_Seg(seg))
            seg = stim.Circuit()

    for op in flat_instructions(circuit.flattened()):
        name, tag = op.name, op.tag
        if name == "DETECTOR":
            prog.detectors.append(_records(op, prog.num_measurements))
        elif name == "OBSERVABLE_INCLUDE":
            index = int(op.gate_args_copy()[0])
            prog.observables.setdefault(index, []).extend(_records(op, prog.num_measurements))
        elif name in _SKIPPED:
            continue
        elif tag == LOSS_TAG:
            if name != "I_ERROR":
                raise ValueError(f"the '{LOSS_TAG}' tag is only allowed on I_ERROR: {op}")
            (p,) = op.gate_args_copy()
            for chunk in disjoint_chunks(_qubits(op)):
                prog.steps.append(_Loss(chunk, prog.num_loss, float(p)))
                prog.num_loss += len(chunk)
                prog.loss_prob.extend([float(p)] * len(chunk))
        elif name in _RESETS and tag == REFILL_TAG:
            prog.steps.append(_Refill(np.unique(_qubits(op))))
        elif name == "SWAP" and tag == SHUTTLING_SWAP_TAG:
            pairs = _qubits(op).reshape(-1, 2)
            seg.append(op)
            for chunk in disjoint_chunks(pairs):
                prog.steps.append(_Shuttle(chunk[:, 0].copy(), chunk[:, 1].copy()))
            prog.num_gates += len(pairs)
        elif name in _GATES:
            if tag == SHUTTLING_SWAP_TAG:
                raise ValueError(f"the '{SHUTTLING_SWAP_TAG}' tag is only allowed on SWAP: {op}")
            flush()
            chunks = disjoint_chunks(_qubits(op).reshape(-1, 2))
            for chunk in chunks:
                a, b = chunk[:, 0].copy(), chunk[:, 1].copy()
                gate = _sub_circuit(op, chunk, len(chunks) == 1)
                undo = cx_undo(a, b) if name == "CX" else swap_undo(a, b)
                prog.steps.append(_Gate2(name, gate, a, b, undo, prog.num_gates))
                prog.num_gates += len(a)
        elif name in _MEASUREMENTS:
            flush()
            chunks = disjoint_chunks(_qubits(op))
            for chunk in chunks:
                meas = _sub_circuit(op, chunk, len(chunks) == 1)
                qs = chunk.tolist()
                rand = controlled_paulis([("X", q) for q in qs] + [("Z", q) for q in qs])
                prog.steps.append(_Measure(meas, chunk, prog.num_measurements, rand))
                prog.num_measurements += len(chunk)
        elif name in _RESETS or name in PAULI_NOISE or name in NOOP_NOISE:
            _qubits(op)
            seg.append(op)
        else:
            raise ValueError(
                f"unsupported instruction for the loss sampler: {op} (CSS circuits of R, RX, M, "
                "MX, MR, CX and SWAP plus Pauli noise only)"
            )
    flush()
    return prog


# ------------------------------------------------------------------------------------------------
# Sampler
# ------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Run:
    """Mutable state of one ``sample`` call (bit rows are packed over the padded batch)."""

    sim: stim.FlipSimulator
    seed: int
    n_pad: int  # patterns, padded to a multiple of 8
    m: int
    lost: np.ndarray  # uint8 [num_qubits, W]
    herald: np.ndarray  # uint8 [M, W]
    real: np.ndarray  # uint8 [M, W]: real measurement rows, copied out of each simulator
    forced: np.ndarray | None  # uint8 [L, n_pad / 8]
    patterns: np.ndarray | None  # uint8 [L, n_pad / 8] when requested
    xs: np.ndarray  # uint8 [num_qubits, W] frame buffers
    zs: np.ndarray
    # (record index in sim, first measurement id, count) of rows not yet copied to ``real``.
    pending: list[tuple[int, int, int]] = field(default_factory=list)
    generation: int = 0  # simulators replaced so far


class LossSampler:
    """Stim masked-frame sampler of a loss circuit (see the module docstring).

    ``herald_flip`` is the probability that a measurement's loss flag is wrong (applied
    independently per shot and measurement). ``pauli_free`` removes every Pauli noise channel and
    measurement flip probability but keeps the randomization of lost measurements.
    """

    # Measurement-record budget per simulator: bytes over the packed batch, with a floor in rows.
    record_bytes: ClassVar[int] = 4 << 20
    min_record_rows: ClassVar[int] = 1024

    def __init__(self, circuit: stim.Circuit, herald_flip: float, *, pauli_free: bool = False):
        if not 0.0 <= herald_flip <= 1.0:
            raise ValueError(f"herald_flip must lie in [0, 1], got {herald_flip}")
        self.herald_flip = float(herald_flip)
        self.pauli_free = pauli_free
        circuit = circuit.flattened()
        self._prog = compile_program(strip_pauli_noise(circuit) if pauli_free else circuit)
        prog = self._prog
        self.num_qubits = prog.num_qubits
        self.num_loss = prog.num_loss
        self.num_gates = prog.num_gates
        self.num_measurements = prog.num_measurements
        self.num_detectors = len(prog.detectors)
        self.num_observables = max(prog.observables) + 1 if prog.observables else 0
        self.loss_prob = np.asarray(prog.loss_prob, dtype=np.float64)
        rows = prog.detectors + [prog.observables.get(k, []) for k in range(self.num_observables)]
        lengths = np.fromiter((len(r) for r in rows), dtype=np.int64, count=len(rows))
        # Output rows grouped by record count: rows int64 [r], their records int64 [r, k].
        flat = np.asarray([v for r in rows for v in r], dtype=np.int64)
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        self._groups: list[tuple[np.ndarray, np.ndarray]] = []
        for k in np.unique(lengths[lengths > 0]).tolist():
            members = np.flatnonzero(lengths == k)
            self._groups.append((members, flat[starts[members][:, None] + np.arange(k)]))
        # Worst-case record growth of each step and the frame-transfer circuit.
        self._growth = [_record_growth(step) for step in prog.steps]
        nq = self.num_qubits
        self._transfer = controlled_paulis(
            [("X", q) for q in range(nq)] + [("Z", q) for q in range(nq)]
        )
        # Floor: the transfer rows plus any single step must fit.
        self._min_record = max(self.min_record_rows, 2 * nq + max(self._growth, default=0))
        self._checkpoint_cache: dict[int, tuple[bool, ...]] = {}

    def sample(
        self,
        n_patterns: int,
        m: int,
        seed: int,
        *,
        forced: np.ndarray | None = None,
        return_patterns: bool = False,
    ) -> ShotBatch:
        """Sample ``n_patterns`` loss patterns with ``m`` shots each.

        ``seed`` (uint64) fixes the batch bit for bit. Patterns are independent Bernoulli draws per
        loss event unless ``forced`` (bool [n_patterns, num_loss]) gives them.
        """
        if n_patterns < 1 or m < 1:
            raise ValueError(f"need n_patterns >= 1 and m >= 1, got {n_patterns} and {m}")
        if not 0 <= seed < 2**64:
            raise ValueError(f"seed must be a uint64, got {seed}")
        n_pad = -(-n_patterns // 8) * 8
        wp = n_pad // 8
        width = wp * m
        packed_forced = None
        if forced is not None:
            forced = np.asarray(forced, dtype=np.bool_)
            if forced.shape != (n_patterns, self.num_loss):
                raise ValueError(
                    f"forced must have shape {(n_patterns, self.num_loss)}, got {forced.shape}"
                )
            packed_forced = np.packbits(forced.T, axis=1, bitorder="little").reshape(
                self.num_loss, wp
            )
        nq, nm = self.num_qubits, self.num_measurements
        run = _Run(
            sim=self._simulator(n_pad * m, seed),
            seed=seed,
            n_pad=n_pad,
            m=m,
            lost=np.zeros((nq, width), dtype=np.uint8),
            herald=np.zeros((nm, width), dtype=np.uint8),
            real=np.zeros((nm, width), dtype=np.uint8),
            forced=packed_forced,
            patterns=np.zeros((self.num_loss, wp), dtype=np.uint8) if return_patterns else None,
            xs=np.zeros((nq, width), dtype=np.uint8),
            zs=np.zeros((nq, width), dtype=np.uint8),
        )
        handlers: dict[type, Callable[[_Run, Any], None]] = {
            _Seg: self._segment,
            _Loss: self._loss,
            _Refill: self._refill,
            _Shuttle: self._shuttle,
            _Gate2: self._gate2,
            _Measure: self._measure,
        }
        for step, migrate in zip(self._prog.steps, self._checkpoints(width), strict=True):
            if migrate:
                self._migrate(run)
            handlers[type(step)](run, step)
        return self._finish(run, n_patterns)

    def _checkpoints(self, width: int) -> tuple[bool, ...]:
        """Per step: replace the simulator before it, so no record outgrows the budget."""
        if width not in self._checkpoint_cache:
            limit = max(self._min_record, self.record_bytes // width)
            out: list[bool] = []
            used = 0
            for grow in self._growth:
                migrate = grow > 0 and used + grow > limit
                if migrate:
                    used = 2 * self.num_qubits  # the transfer rows
                used += grow
                out.append(migrate)
            self._checkpoint_cache[width] = tuple(out)
        return self._checkpoint_cache[width]

    # -- step handlers (overridden by the negative-control tests) ---------------------------------

    def _simulator(self, batch_size: int, seed: int) -> stim.FlipSimulator:
        return stim.FlipSimulator(batch_size=batch_size, num_qubits=self.num_qubits, seed=seed)

    def _segment(self, run: _Run, step: _Seg) -> None:
        run.sim.do(step.circuit)

    def _loss(self, run: _Run, step: _Loss) -> None:
        n = len(step.qubits)
        wp = run.n_pad // 8
        if run.forced is not None:
            bits = run.forced[step.first : step.first + n]
        else:
            bits = run.sim.generate_bernoulli_samples(n * run.n_pad, p=step.p, bit_packed=True)
            bits = bits.reshape(n, wp)
        if run.patterns is not None:
            run.patterns[step.first : step.first + n] = bits
        run.lost[step.qubits] |= np.tile(bits, (1, run.m)) if run.m > 1 else bits

    def _refill(self, run: _Run, step: _Refill) -> None:
        run.lost[step.qubits] = 0

    def _shuttle(self, run: _Run, step: _Shuttle) -> None:
        lost_a = run.lost[step.a]
        run.lost[step.a] = run.lost[step.b]
        run.lost[step.b] = lost_a

    def _dropped(self, run: _Run, step: _Gate2) -> np.ndarray:
        """uint8 [len(a), W]: shots in which each gate of the step is dropped."""
        return run.lost[step.a] | run.lost[step.b]

    def _gate2(self, run: _Run, step: _Gate2) -> None:
        run.sim.do(step.circuit)
        dropped = self._dropped(run, step)
        if not dropped.any():
            return
        run.sim.to_numpy(bit_packed=True, output_xs=run.xs, output_zs=run.zs)
        a, b = step.a, step.b
        if step.name == "CX":
            rows = np.concatenate([run.xs[a] & dropped, run.zs[b] & dropped])
        else:
            rows = np.concatenate(
                [(run.xs[a] ^ run.xs[b]) & dropped, (run.zs[a] ^ run.zs[b]) & dropped]
            )
        run.sim.append_measurement_flips(rows)
        run.sim.do(step.undo)

    def _measure(self, run: _Run, step: _Measure) -> None:
        n = len(step.qubits)
        lost = run.lost[step.qubits]
        run.herald[step.first : step.first + n] = lost
        if lost.any():
            width = lost.shape[1]
            rows = run.sim.generate_bernoulli_samples(2 * n * width * 8, p=0.5, bit_packed=True)
            rows = rows.reshape(2 * n, width)
            rows &= np.concatenate([lost, lost])
            run.sim.append_measurement_flips(rows)
            run.sim.do(step.randomize)
        self._read_out(run, step)
        run.lost[step.qubits] = 0  # implicit refill

    def _read_out(self, run: _Run, step: _Measure) -> None:
        """Run the measurements of ``step``, remembering where their rows land in the record."""
        run.pending.append((run.sim.num_measurements, step.first, len(step.qubits)))
        run.sim.do(step.circuit)

    def _harvest(self, run: _Run) -> None:
        """Copy the pending real measurement rows of the current simulator to ``run.real``."""
        if run.pending:
            record = run.sim.get_measurement_flips(bit_packed=True)
            for pos, first, count in run.pending:
                run.real[first : first + count] = record[pos : pos + count]
            run.pending.clear()

    def _migrate(self, run: _Run) -> None:
        """Continue in a fresh simulator: same Pauli frames, empty record, derived seed."""
        self._harvest(run)
        old = run.sim
        old.to_numpy(bit_packed=True, output_xs=run.xs, output_zs=run.zs)
        run.generation += 1
        seq = np.random.SeedSequence(run.seed, spawn_key=(run.generation,))
        run.sim = self._simulator(old.batch_size, int(seq.generate_state(1, np.uint64)[0]))
        # A fresh simulator has x = 0 and random z (stabilizer randomization): inject the
        # difference to the old frames, X rows first, then Z rows.
        fresh_xs, fresh_zs = np.empty_like(run.xs), np.empty_like(run.zs)
        run.sim.to_numpy(bit_packed=True, output_xs=fresh_xs, output_zs=fresh_zs)
        np.bitwise_xor(run.xs, fresh_xs, out=fresh_xs)
        np.bitwise_xor(run.zs, fresh_zs, out=fresh_zs)
        run.sim.append_measurement_flips(np.concatenate([fresh_xs, fresh_zs]))
        run.sim.do(self._transfer)

    # -- output ------------------------------------------------------------------------------------

    def _finish(self, run: _Run, n_patterns: int) -> ShotBatch:
        self._harvest(run)
        real = run.real
        out = np.zeros((self.num_detectors + self.num_observables, real.shape[1]), dtype=np.uint8)
        for members, records in self._groups:
            acc = real[records[:, 0]]
            for j in range(1, records.shape[1]):
                acc ^= real[records[:, j]]
            out[members] = acc
        herald = run.herald
        if self.herald_flip > 0 and herald.size:
            flips = run.sim.generate_bernoulli_samples(
                herald.size * 8, p=self.herald_flip, bit_packed=True
            )
            herald ^= flips.reshape(herald.shape)
        trim = _Trim(n_patterns, run.n_pad, run.m)
        det, obs = out[: self.num_detectors], out[self.num_detectors :]
        patterns = None
        if run.patterns is not None:
            patterns = _Trim(n_patterns, run.n_pad, 1)(run.patterns)
        return ShotBatch(
            det=trim(det),
            obs=trim(obs),
            herald=trim(herald),
            n_patterns=n_patterns,
            m=run.m,
            loss_patterns=patterns,
        )


@dataclass(frozen=True, slots=True)
class _Trim:
    """Drop the padding patterns from packed rows over the replica-major padded batch."""

    n: int
    n_pad: int
    m: int

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        if self.n == self.n_pad:
            return rows
        if self.m == 1:
            rows = rows.copy()
            rows[:, -1] &= (1 << (self.n % 8)) - 1
            return rows
        bits = np.unpackbits(rows, axis=1, count=self.n_pad * self.m, bitorder="little")
        bits = bits.reshape(len(rows), self.m, self.n_pad)[:, :, : self.n]
        return np.packbits(bits.reshape(len(rows), self.m * self.n), axis=1, bitorder="little")
