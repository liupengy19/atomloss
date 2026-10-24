"""Shared driver of the frame samplers: arguments, loss-pattern blocks, output layout.

``sample(n_patterns, m, seed, *, forced=None, return_patterns=False)`` has the contract of
``LossSampler.sample``: ``n_patterns`` loss patterns, each shared by ``m`` shots in replica-major
order (shot ``s = j * n_patterns + i`` is replica ``j`` of pattern ``i``), the replicas having
independent Pauli noise, lost-measurement randomization and herald flips. A measurement's herald
is set when a loss event of the pattern makes it lost (``LossModel.loss_to_measurement``), XOR an
independent Bernoulli(``herald_flip``) flip per shot and measurement. ``forced`` (bool
[n_patterns, num_loss]) replaces the Bernoulli loss draws, and ``return_patterns`` returns the
patterns as uint8 [num_loss, ceil(n_patterns / 8)] rows.

Patterns are drawn in blocks of ``PATTERN_BLOCK`` patterns, block ``b`` from stream ``(0, b)`` of
``seed`` (geometric skipping per loss event), and handed to the samplers as a CSR loss event ->
patterns of the block. They depend only on ``seed`` and ``n_patterns``: the masked and the port
sampler draw the same patterns for the same seed (their noise streams differ). The samplers use their own
RNG, so for a given seed they agree with ``LossSampler`` in distribution, not bit for bit; the
same arguments always give the same batch.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import stim

from atomloss.loss.batch import ShotBatch
from atomloss.loss.frames.compile import FrameProgram, compile_program
from atomloss.loss.frames.kernels import draw_events, log_q, pack_events, rng_state, words
from atomloss.loss.model import Csr, LossModel

PATTERN_BLOCK = 1 << 14  # patterns per loss-pattern stream (a multiple of 64)


@dataclass(frozen=True, slots=True, eq=False)
class PackedShots:
    """A batch as uint64 bit rows (see ``kernels``); ``to_batch`` gives the ``ShotBatch``."""

    det: np.ndarray  # uint64 [D, words(S)]
    obs: np.ndarray  # uint64 [O, words(S)]
    herald: np.ndarray  # uint64 [M, words(S)]
    n_patterns: int
    m: int
    loss_patterns: np.ndarray | None = None  # uint64 [L, words(n_patterns)]
    removed_gates: int = 0  # dropped gates summed over all shots

    @property
    def num_shots(self) -> int:
        return self.n_patterns * self.m

    def to_batch(self) -> ShotBatch:
        shots = self.num_shots
        patterns = None
        if self.loss_patterns is not None:
            patterns = to_bytes(self.loss_patterns, self.n_patterns)
        return ShotBatch(
            det=to_bytes(self.det, shots),
            obs=to_bytes(self.obs, shots),
            herald=to_bytes(self.herald, shots),
            n_patterns=self.n_patterns,
            m=self.m,
            loss_patterns=patterns,
        )


def to_bytes(rows: np.ndarray, nbits: int) -> np.ndarray:
    """uint64 bit rows -> ``ShotBatch`` rows uint8 [R, ceil(nbits / 8)] (little-endian)."""
    data = rows.astype("<u8", copy=False).view(np.uint8)
    return np.ascontiguousarray(data[:, : -(-nbits // 8)])


def forced_events(block: np.ndarray) -> Csr:
    """bool [n, L] patterns -> CSR loss event -> patterns (ascending)."""
    events, patterns = np.nonzero(block.T)
    indptr = np.zeros(block.shape[1] + 1, dtype=np.int64)
    np.cumsum(np.bincount(events, minlength=block.shape[1]), out=indptr[1:])
    return Csr(indptr=indptr, indices=patterns.astype(np.int32))


class FrameSampler:
    """Common constructor and ``sample`` of ``MaskedFrameSampler`` and ``PortSampler``.

    ``herald_flip`` is the probability that a measurement's loss flag is wrong; ``pauli_free``
    removes every Pauli noise channel and measurement flip but keeps the randomization of lost
    measurements (as in ``LossSampler``).
    """

    def __init__(self, circuit: stim.Circuit, herald_flip: float, *, pauli_free: bool = False):
        if not 0.0 <= herald_flip <= 1.0:
            raise ValueError(f"herald_flip must lie in [0, 1], got {herald_flip}")
        self.herald_flip = float(herald_flip)
        self.pauli_free = pauli_free
        self.model = LossModel.from_circuit(circuit)
        self.program: FrameProgram = compile_program(self.model, pauli_free=pauli_free)
        program = self.program
        if not program.css:
            warnings.warn(
                f"circuit has {', '.join(program.non_css)} gates: the frame samplers equal "
                "circuit_from_loss_events + stim in distribution, but dropping such a gate can "
                "change a detector's noiseless value, which neither reports (exact only for CSS "
                "circuits of R, RX, M, MX, MR, CX and SWAP)",
                stacklevel=3,
            )
        self.num_qubits = program.num_qubits
        self.num_loss = program.num_loss
        self.num_gates = program.num_gates
        self.num_measurements = program.num_measurements
        self.num_detectors = program.num_detectors
        self.num_observables = program.num_observables
        self.loss_prob = program.loss_prob
        self.removed_gates_per_shot = float("nan")  # of the last sample call
        self._loss_logq = log_q(program.loss_prob)
        self._loss_count = float(program.loss_prob.sum())  # expected events per pattern
        self._herald_logq = float(log_q(self.herald_flip))

    def sample(
        self,
        n_patterns: int,
        m: int,
        seed: int,
        *,
        forced: np.ndarray | None = None,
        return_patterns: bool = False,
    ) -> ShotBatch:
        """Sample ``n_patterns`` loss patterns with ``m`` shots each (module docstring)."""
        return self.sample_packed(
            n_patterns, m, seed, forced=forced, return_patterns=return_patterns
        ).to_batch()

    def sample_packed(
        self,
        n_patterns: int,
        m: int,
        seed: int,
        *,
        forced: np.ndarray | None = None,
        return_patterns: bool = False,
    ) -> PackedShots:
        """``sample`` before the conversion to ``ShotBatch`` byte rows."""
        if n_patterns < 1 or m < 1:
            raise ValueError(f"need n_patterns >= 1 and m >= 1, got {n_patterns} and {m}")
        if not 0 <= seed < 2**64:
            raise ValueError(f"seed must be a uint64, got {seed}")
        if forced is not None:
            forced = np.asarray(forced, dtype=np.bool_)
            if forced.shape != (n_patterns, self.num_loss):
                raise ValueError(
                    f"forced must have shape {(n_patterns, self.num_loss)}, got {forced.shape}"
                )
        program = self.program
        width = words(n_patterns * m)
        out = np.zeros((program.num_outputs, width), dtype=np.uint64)
        herald = np.zeros((program.num_measurements, width), dtype=np.uint64)
        patterns = None
        if return_patterns:
            patterns = np.zeros((self.num_loss, words(n_patterns)), dtype=np.uint64)
        removed = 0
        for block, first in enumerate(range(0, n_patterns, PATTERN_BLOCK)):
            count = min(PATTERN_BLOCK, n_patterns - first)
            if forced is None:
                state = rng_state(seed, 0, block)
                expected = int(1.1 * count * self._loss_count) + 64
                events = Csr(*draw_events(self._loss_logq, count, expected, state))
            else:
                events = forced_events(forced[first : first + count])
            if patterns is not None:
                pack_events(events.indptr, events.indices, first, patterns)
            removed += self._sample_block(
                events, first, count, n_patterns, m, seed, block, out, herald
            )
        self.removed_gates_per_shot = removed / (n_patterns * m)
        num_det = program.num_detectors
        return PackedShots(
            det=out[:num_det],
            obs=out[num_det:],
            herald=herald,
            n_patterns=n_patterns,
            m=m,
            loss_patterns=patterns,
            removed_gates=removed,
        )

    def _sample_block(
        self,
        events: Csr,
        first: int,
        count: int,
        n_patterns: int,
        m: int,
        seed: int,
        block: int,
        out: np.ndarray,
        herald: np.ndarray,
    ) -> int:
        """Write all shots of patterns ``first .. first + count`` (``events``: loss event ->
        patterns, ids relative to ``first``) into ``out`` and ``herald``; return the dropped
        gates summed over them."""
        raise NotImplementedError
