"""Port loss sampler: ideal-circuit responses of every random source plus sparse corrections.

The masked frame evolution of one shot is linear in its random *sources*:

- noise components, ids [0, n_comp) (``FrameProgram`` component ids);
- lost-measurement flips: X and Z right before measurement k, ids ``base_lost + 2k + {0, 1}``;
- gauge bits (stabilizer randomization): the initial Z of every qubit, then one per reset /
  measurement target in time order, ids ``base_gauge + g``;
- virtual sources, two per slot s: ids ``base_virtual + 2s + {0, 1}``.

Dropping a gate equals applying it and then injecting the frame difference it made, a Pauli whose
amplitude is a linear function of the frame right before the gate: the gate's *port bits*
(CX a->b: x_a and z_b, inject X_b and Z_a; CZ: x_a and x_b, inject Z_b and Z_a; SWAP: x_a ^ x_b
and z_a ^ z_b, inject X and Z on both; H-type: x ^ z, inject Y; S-type: x, inject Z). The virtual
source ``base_virtual + 2s + k`` is that injection for port bit k of slot s.

``PortModel.build`` propagates every source once through the ideal (loss-free) circuit, 64 *
``chunk_words`` sources at a time, bit-parallel over sources, and keeps three sparse maps:
``response`` (source -> detectors / observables it flips), ``to_ports`` (non-gauge source ->
later port bits it flips) and ``port_gauge`` (port bit -> gauge bits that reach it). Gauge bits
that reach an output of the ideal circuit (a detector or observable that is random even without
loss; none in a QEC circuit) are listed in ``free_gauge`` and drawn in every shot.

Per shot, with the slots dropped by the shot's loss pattern (``active``, in time order):

1. every fired noise component and lost-measurement flip adds its response to the outputs and
   flips the port bits of active slots it reaches;
2. each active port bit adds its gauge bits, drawn lazily (one draw per gauge bit and shot,
   shared with the free gauge bits);
3. forward substitution in time order: an active slot whose port bit is 1 fires its virtual
   source, which adds its response and flips the port bits of later active slots.

Step 3 is exact because a virtual source only reaches ports after its own gate. A shot costs
time in proportion to its fired sources and dropped gates (times the lengths of their sparse
rows), not to the number of ops, so the method pays off when few gates are dropped and little
noise fires per shot. Noise sites with equal probability share one geometric-skipping stream per
shot. Shots run one at a time in tiles shaped as in ``masked``: a shot's outputs and heralds
accumulate in contiguous shot-major bit rows, transposed into the batch layout once per tile,
and each pattern's dropped set is built once per tile for its replicas. All tiles of block ``b``
use noise stream ``(2, b)`` of the seed. The numba kernels of the method (``propagate_sources``,
``port_tile``, ``port_eval``, ``port_signatures``) are in ``kernels``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import stim

from atomloss.loss.frames.base import FrameSampler
from atomloss.loss.frames.compile import FrameProgram
from atomloss.loss.frames.kernels import (
    OP_MR,
    OP_R,
    csr_from_pairs,
    events_by_pattern,
    log_q,
    port_tile,
    propagate_sources,
    rng_state,
    scatter,
    set_bits,
)
from atomloss.loss.frames.masked import TILE_SHOTS, tile_shape
from atomloss.loss.model import Csr

CHUNK_WORDS = 256  # sources per propagation pass / 64


# ------------------------------------------------------------------------------------------------
# Port model
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class ProbabilityGroups:
    """Items grouped by equal probability: group g holds ``items[indptr[g]:indptr[g + 1]]``."""

    indptr: np.ndarray  # int64 [G + 1]
    items: np.ndarray  # int32 [n]
    logq: np.ndarray  # float64 [G]: log(1 - p) of each group

    @classmethod
    def of(cls, prob: np.ndarray) -> ProbabilityGroups:
        values, inverse = np.unique(prob, return_inverse=True)
        indptr = np.zeros(len(values) + 1, dtype=np.int64)
        np.cumsum(np.bincount(inverse, minlength=len(values)), out=indptr[1:])
        items = np.argsort(inverse, kind="stable").astype(np.int32)
        return cls(indptr=indptr, items=items, logq=log_q(values))


@dataclass(frozen=True, slots=True, eq=False)
class PortModel:
    """Sparse ideal-circuit responses of a frame program (module docstring)."""

    program: FrameProgram
    num_sources: int
    base_lost: int  # 2 sources per measurement
    base_gauge: int
    num_gauge: int
    base_virtual: int  # 2 sources per slot
    op_gauge: np.ndarray  # int64 [n_ops]: gauge source of a reset / measurement op, else -1
    response: Csr  # [num_sources] -> outputs flipped
    to_ports: Csr  # [num_sources] -> port bits flipped (empty rows for gauge sources)
    port_gauge: Csr  # [2 num_slots] -> gauge bits (0 .. num_gauge) reaching the port bit
    free_gauge: np.ndarray  # int32 [k]: gauge bits reaching outputs of the ideal circuit
    site_groups: ProbabilityGroups

    @classmethod
    def build(cls, program: FrameProgram, *, chunk_words: int = CHUNK_WORDS) -> PortModel:
        """Propagate every source through the ideal circuit."""
        p = program
        base_lost = p.num_components
        base_gauge = base_lost + 2 * p.num_measurements
        op_gauge = np.full(p.num_ops, -1, dtype=np.int64)
        resets = np.flatnonzero((p.op_code >= OP_R) & (p.op_code <= OP_MR))
        op_gauge[resets] = base_gauge + p.num_qubits + np.arange(len(resets))
        num_gauge = p.num_qubits + len(resets)
        base_virtual = base_gauge + num_gauge
        num_sources = base_virtual + 2 * p.num_slots
        port_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        out_pairs: list[tuple[np.ndarray, np.ndarray]] = []
        for c0 in range(0, num_sources, 64 * chunk_words):
            port, out = propagate_sources(
                p.op_code,
                p.op_a,
                p.op_b,
                p.op_arg,
                p.site_ptr,
                p.comp_pauli,
                op_gauge,
                p.num_qubits,
                p.num_measurements,
                p.num_slots,
                base_lost,
                base_gauge,
                base_virtual,
                p.outputs.indptr,
                p.outputs.indices,
                c0,
                chunk_words,
            )
            port_pairs.append(set_bits(port, c0, num_sources))
            out_pairs.append(set_bits(out, c0, num_sources))
        none = (np.zeros(0, np.int32), np.zeros(0, np.int32))  # no sources (no qubits)
        port_row, port_src = (np.concatenate(x) for x in zip(*port_pairs, none, strict=True))
        out_row, out_src = (np.concatenate(x) for x in zip(*out_pairs, none, strict=True))
        free = (out_src >= base_gauge) & (out_src < base_virtual)
        gauge = (port_src >= base_gauge) & (port_src < base_virtual)
        return cls(
            program=program,
            num_sources=num_sources,
            base_lost=base_lost,
            base_gauge=base_gauge,
            num_gauge=num_gauge,
            base_virtual=base_virtual,
            op_gauge=op_gauge,
            response=_csr(out_src, out_row, num_sources),
            to_ports=_csr(port_src[~gauge], port_row[~gauge], num_sources),
            port_gauge=_csr(port_row[gauge], port_src[gauge] - base_gauge, 2 * p.num_slots),
            free_gauge=np.unique(out_src[free] - base_gauge).astype(np.int32),
            site_groups=ProbabilityGroups.of(p.site_prob),
        )

    @property
    def bases(self) -> tuple[int, int, int]:
        """(base_lost, base_gauge, base_virtual): first source id of each kind after the noise
        components."""
        return (self.base_lost, self.base_gauge, self.base_virtual)

    @property
    def maps(self) -> tuple[np.ndarray, ...]:
        """(response, to_ports, port_gauge) as (indptr, indices) pairs, flat: the kernels' maps."""
        r, t, g = self.response, self.to_ports, self.port_gauge
        return (r.indptr, r.indices, t.indptr, t.indices, g.indptr, g.indices)

    @property
    def nnz(self) -> dict[str, int]:
        return {
            "response": self.response.nnz,
            "to_ports": self.to_ports.nnz,
            "port_gauge": self.port_gauge.nnz,
        }


def _csr(keys: np.ndarray, vals: np.ndarray, num_keys: int) -> Csr:
    indptr, indices = csr_from_pairs(
        keys.astype(np.int64), vals.astype(np.int32, copy=False), num_keys
    )
    return Csr(indptr=indptr, indices=indices)


# ------------------------------------------------------------------------------------------------
# Sampler
# ------------------------------------------------------------------------------------------------


class PortSampler(FrameSampler):
    """Exact port sampler (module docstring); ``sample`` as in ``LossSampler``.

    Shots run in tiles of about ``tile_shots`` shots (as in ``MaskedFrameSampler``), all tiles of
    a block on noise stream ``(2, block)`` of the seed.

    ``precompute_seconds`` is the time of ``PortModel.build``; ``removed_gates_per_shot`` (the
    sparse cost driver) is set by every ``sample`` call.
    """

    tile_shots: int = TILE_SHOTS

    def __init__(
        self,
        circuit: stim.Circuit,
        herald_flip: float,
        *,
        pauli_free: bool = False,
        chunk_words: int = CHUNK_WORDS,
    ):
        super().__init__(circuit, herald_flip, pauli_free=pauli_free)
        start = time.perf_counter()
        self.port_model = PortModel.build(self.program, chunk_words=chunk_words)
        self.precompute_seconds = time.perf_counter() - start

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
        p, pm = self.program, self.port_model
        ev_ptr, ev_idx = events_by_pattern(events.indptr, events.indices, count)
        groups = pm.site_groups
        state = rng_state(seed, 2, block)
        removed = 0
        width, reps = tile_shape(count, m, self.tile_shots)
        for lo in range(0, count, width):
            n = min(width, count - lo)
            for rep0 in range(0, m, reps):
                r = min(reps, m - rep0)
                rows, rows_herald, tile_removed = port_tile(
                    lo,
                    n,
                    r,
                    ev_ptr,
                    ev_idx,
                    (
                        p.loss_slot.indptr,
                        p.loss_slot.indices,
                        p.loss_meas.indptr,
                        p.loss_meas.indices,
                    ),
                    p.slot_bits,
                    (groups.indptr, groups.items, groups.logq),
                    p.site_ptr,
                    p.site_uniform,
                    p.comp_cum,
                    pm.maps,
                    pm.bases,
                    pm.num_gauge,
                    pm.free_gauge,
                    p.num_outputs,
                    p.num_measurements,
                    self._herald_logq,
                    state,
                )
                removed += tile_removed
                scatter(out, rows, n_patterns, first + lo, n, rep0, r)
                scatter(herald, rows_herald, n_patterns, first + lo, n, rep0, r)
        return removed
