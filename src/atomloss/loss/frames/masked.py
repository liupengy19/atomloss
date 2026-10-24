"""Masked-frame loss sampler: bit-parallel Pauli frames with a per-shot dropped-gate mask (numba).

Each block of loss patterns (``base``) is cut into *tiles* of about ``tile_shots`` shots, a range
of patterns times a range of replicas (``tile_shape``). Per pattern range, the loss events are
expanded into packed per-pattern rows of dropped slots (``FrameProgram.loss_slot``) and lost
measurements (``loss_meas``). A tile of one replica uses these rows as its per-shot masks; a
tile of several replicas (few patterns, large m) replicates them, since its shot order is
replica-major too. ``masked_frames`` runs the whole op program once per tile with every gate
masked per shot, the detector and observable rows are XORs of the measurement rows, the heralds
are the lost-measurement masks XOR Bernoulli(``herald_flip``) flips, and the tile is scattered
into the replica-major batch rows.

Every tile has its own noise stream ``(1, block, tile)`` of the seed. Exact in distribution
against ``circuit_from_loss_events`` + stim for every circuit the compiler accepts (detection
events relative to each pattern's own noiseless circuit; see ``compile`` for when that equals the
loss-free reference). Memory per tile is about (slots + measurements + qubits) * tile_shots / 8
bytes.
"""

from __future__ import annotations

import numpy as np
import stim

from atomloss.loss.frames.base import FrameSampler
from atomloss.loss.frames.kernels import (
    LAST_GATE,
    expand_events,
    flip_bits,
    log_q,
    masked_frames,
    replicate,
    rng_state,
    scatter,
    xor_rows,
)
from atomloss.loss.model import Csr

TILE_SHOTS = 1 << 12  # target shots per tile (a multiple of 64 keeps bit copies word-aligned)


def tile_shape(count: int, m: int, target: int) -> tuple[int, int]:
    """(patterns, replicas) per tile for a block of ``count`` patterns with ``m`` replicas: all
    of them if they fit ``target`` shots; else one replica of ``target`` patterns; else (few
    patterns) all ``count`` patterns times as many replicas as fit."""
    if count * m <= target:
        return count, m
    if count >= target:
        return target, 1
    return count, max(1, target // count)


class MaskedFrameSampler(FrameSampler):
    """Exact masked-frame sampler (module docstring); ``sample`` as in ``LossSampler``."""

    tile_shots: int = TILE_SHOTS

    def __init__(self, circuit: stim.Circuit, herald_flip: float, *, pauli_free: bool = False):
        super().__init__(circuit, herald_flip, pauli_free=pauli_free)
        program = self.program
        # Gate slots -> rows of the dropped masks; never-dropped gates read the all-zero last row.
        self._op_row = program.op_arg.copy()
        never = (program.op_code <= LAST_GATE) & (program.op_arg < 0)
        self._op_row[never] = program.num_slots
        self._site_logq = log_q(program.site_prob)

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
        p = self.program
        width, reps = tile_shape(count, m, self.tile_shots)
        cursor = events.indptr[:-1].copy()
        removed = tile = 0
        for lo in range(0, count, width):
            n = min(width, count - lo)
            dropped_n, lost_n = expand_events(
                events.indptr,
                events.indices,
                cursor,
                lo,
                lo + n,
                p.loss_slot.indptr,
                p.loss_slot.indices,
                p.loss_meas.indptr,
                p.loss_meas.indices,
                p.num_slots,
                p.num_measurements,
            )
            removed += int(np.bitwise_count(dropped_n).sum()) * m
            for rep0 in range(0, m, reps):
                r = min(reps, m - rep0)
                shots = n * r
                state = rng_state(seed, 1, block, tile)
                tile += 1
                tile_dropped = dropped_n if r == 1 else replicate(dropped_n, n, r)
                tile_lost = lost_n.copy() if r == 1 else replicate(lost_n, n, r)
                rec = masked_frames(
                    p.op_code,
                    p.op_a,
                    p.op_b,
                    self._op_row,
                    self._site_logq,
                    p.site_ptr,
                    p.site_uniform,
                    p.comp_cum,
                    p.comp_pauli,
                    tile_dropped,
                    tile_lost,
                    p.num_qubits,
                    p.num_measurements,
                    shots,
                    state,
                )
                rows = xor_rows(rec, p.outputs.indptr, p.outputs.indices)
                if self._herald_logq < 0:
                    flip_bits(tile_lost, self._herald_logq, shots, state)
                scatter(out, rows, n_patterns, first + lo, n, rep0, r)
                scatter(herald, tile_lost, n_patterns, first + lo, n, rep0, r)
        return removed
