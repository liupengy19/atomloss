"""Envelope-MLE loss patterns: per measurement, the syndromes its loss can produce, with weights.

A loss event ``e`` whose envelope has rows ``r_1 .. r_k`` (``EventRows``: detector sets with an
observable bit and a probability ``q_j``, 0.5 for both envelopes) produces the XOR of a random
subset of its rows: subset ``S`` has probability ``p_e * prod_{j in S} q_j * prod_{j not in S}
(1 - q_j)`` (``p_e * 0.5**k`` for the envelopes), where ``p_e`` is the event's ``I_ERROR[loss]``
probability. The patterns of measurement ``m`` are the distinct (detector set, observable)
outcomes over all subsets of all its candidate events ``measurement_to_loss[m]``, with the
probabilities of equal outcomes added; the weight of pattern ``j`` is ``-ln(P_j / sum_m P)``. The
empty pattern is always present (the empty subset). Order: first appearance, enumerating
candidate events in ``measurement_to_loss`` order and the subsets of an event in binary counting
order (bit ``j`` of the subset index selects row ``j``); probabilities are added in that order.

Vectorised construction (``MeasurementPatterns.from_rows``): the detectors that occur in a
measurement's rows get local bit positions (bit 0 = the observable), so every row is a small
``uint64`` bit mask; all subsets of every event are built by doubling (``S -> S, S ^ r_j``) for
the events with the same row count at once, and equal (measurement, mask) outcomes are merged with
one stable sort.

Size guard: an event with ``k`` rows has ``2**k`` subsets. Circuits whose atoms stay lost for many
rounds (e.g. SWAP / MIDSWAP memory with a fixed CNOT order: up to 21 rows per event and ~9e6
subsets per measurement at d=3) cannot be enumerated, and a MILP group of millions of columns would
be useless anyway. Measurements needing more than ``max_subsets`` (default ``MAX_SUBSETS``)
subsets raise ``PatternLimitError``; nothing is ever truncated silently. Production circuits
need far fewer: MIDSWAP memory with alternating orders at most 142 (Pauli envelope) / 422 (remove
gates) subsets per measurement for every d = 3..9 (at most 41 / 52 rows over 13 candidate
events), the transversal-CNOT case 550 / 1910.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp

from atomloss.config.enums import Envelope
from atomloss.decoders.rows import EventRows

if TYPE_CHECKING:
    from atomloss.decoders.base import MapFn
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss.model import Csr

__all__ = [
    "MAX_SUBSETS",
    "MeasurementPatterns",
    "PatternBlock",
    "PatternLimitError",
    "subset_counts",
]

MAX_SUBSETS = 1 << 16  # default limit on sum_e 2**rows(e) over a measurement's candidate events
_MAX_LIMIT = 1 << 40


class PatternLimitError(ValueError):
    """A measurement's loss patterns would need more subset combinations than allowed."""


@dataclass(frozen=True, slots=True, eq=False)
class PatternBlock:
    """The y columns of the parity MILP for some heralded measurements (one group each)."""

    a_y: sp.csc_array  # int8 [D, n_y]: detectors flipped by each pattern
    w: np.ndarray  # float64 [n_y]: pattern weights
    o_y: np.ndarray  # bool [n_y]: pattern flips the observable
    group_ptr: np.ndarray  # int64 [G + 1]: the patterns of measurement g are a group


@dataclass(frozen=True, slots=True, eq=False)
class MeasurementPatterns:
    """Loss patterns of every measurement (CSR; see the module docstring)."""

    meas_ptr: np.ndarray  # int64 [M + 1]: patterns of measurement m are meas_ptr[m]:meas_ptr[m+1]
    det_ptr: np.ndarray  # int64 [P + 1]: detectors of pattern j are dets[det_ptr[j]:det_ptr[j+1]]
    dets: np.ndarray  # int32: ascending within each pattern
    obs: np.ndarray  # bool [P]: pattern flips the observable
    prob: np.ndarray  # float64 [P]: summed subset probability (not normalised)
    weight: np.ndarray  # float64 [P]: -ln(prob / sum of the measurement's prob)
    num_detectors: int

    @property
    def num_measurements(self) -> int:
        return len(self.meas_ptr) - 1

    @property
    def num_patterns(self) -> int:
        return len(self.obs)

    def counts(self) -> np.ndarray:
        """int64 [M] patterns per measurement (0 for measurements without candidate events)."""
        return np.diff(self.meas_ptr)

    def patterns(self, m: int) -> slice:
        """Pattern range of measurement ``m``."""
        return slice(int(self.meas_ptr[m]), int(self.meas_ptr[m + 1]))

    def keys(self, m: int) -> list[tuple[tuple[int, ...], bool]]:
        """(detector tuple, observable) of the patterns of measurement ``m``, in order."""
        ptr, dets = self.det_ptr, self.dets
        return [
            (tuple(dets[ptr[j] : ptr[j + 1]].tolist()), bool(self.obs[j]))
            for j in range(int(self.meas_ptr[m]), int(self.meas_ptr[m + 1]))
        ]

    def block(self, meas: np.ndarray) -> PatternBlock:
        """MILP columns of the measurements ``meas`` (each must have patterns), in that order."""
        meas = np.asarray(meas, dtype=np.int64)
        lo = self.meas_ptr[meas]
        sizes = self.meas_ptr[meas + 1] - lo
        if np.any(sizes == 0):
            raise ValueError(f"measurements {meas[sizes == 0].tolist()} have no loss patterns")
        cols = _ranges(lo, sizes)
        start = self.det_ptr[cols]
        lengths = self.det_ptr[cols + 1] - start
        indptr = np.zeros(len(cols) + 1, dtype=np.int64)
        np.cumsum(lengths, out=indptr[1:])
        indices = self.dets[_ranges(start, lengths)]
        a_y = sp.csc_array(
            (np.ones(len(indices), dtype=np.int8), indices, indptr),
            shape=(self.num_detectors, len(cols)),
        )
        group_ptr = np.zeros(len(meas) + 1, dtype=np.int64)
        np.cumsum(sizes, out=group_ptr[1:])
        return PatternBlock(a_y=a_y, w=self.weight[cols], o_y=self.obs[cols], group_ptr=group_ptr)

    @classmethod
    def build(
        cls,
        problem: LossProblem,
        envelope: Envelope,
        *,
        map_fn: MapFn = map,
        cache: PrepCache | None = None,
        max_subsets: int = MAX_SUBSETS,
    ) -> MeasurementPatterns:
        """Patterns of ``problem`` under ``envelope`` (rows from ``EventRows.build``; memoised)."""
        envelope = Envelope(envelope)

        def build() -> MeasurementPatterns:
            rows = EventRows.build(problem, envelope, map_fn=map_fn, cache=cache)
            model = problem.model
            return cls.from_rows(
                rows, model.measurement_to_loss, model.loss_prob, max_subsets=max_subsets
            )

        return problem.memo(f"patterns:{envelope.value}:{max_subsets}", build)

    @classmethod
    def from_rows(
        cls,
        rows: EventRows,
        measurement_to_loss: Csr,
        loss_prob: np.ndarray,
        *,
        max_subsets: int = MAX_SUBSETS,
    ) -> MeasurementPatterns:
        """Patterns of every measurement from the envelope rows of its candidate events."""
        num_meas = measurement_to_loss.num_rows
        num_dets = rows.num_detectors
        # Candidate occurrences: (measurement, event) pairs in measurement_to_loss order.
        events = measurement_to_loss.indices.astype(np.int64)
        owner = np.repeat(np.arange(num_meas, dtype=np.int64), measurement_to_loss.lengths())
        if len(events) and not bool(rows.reachable[events].all()):
            missing = events[~rows.reachable[events]][:10].tolist()
            raise ValueError(f"envelope rows missing for candidate loss events {missing}")
        p_event = np.asarray(loss_prob, dtype=np.float64)[events]
        if not bool(np.all((p_event > 0.0) & (p_event <= 1.0))):
            raise ValueError("candidate loss events need probabilities in (0, 1]")
        k = rows.counts()[events]
        _check_limits(measurement_to_loss, k, max_subsets)

        # Rows of every occurrence (contiguous per occurrence) as local bit masks.
        occ_row = _ranges(rows.event_ptr[events], k)  # row ids, occurrence-major
        row_first = np.zeros(len(events) + 1, dtype=np.int64)
        np.cumsum(k, out=row_first[1:])
        h = rows.dem.H
        ent_len = (h.indptr[occ_row + 1] - h.indptr[occ_row]).astype(np.int64)
        ent_det = h.indices[_ranges(h.indptr[occ_row].astype(np.int64), ent_len)].astype(np.int64)
        ent_row = np.repeat(np.arange(len(occ_row), dtype=np.int64), ent_len)
        ent_meas = owner[np.repeat(np.repeat(np.arange(len(events)), k), ent_len)]
        span = max(num_dets, 1)
        support, local = np.unique(ent_meas * span + ent_det, return_inverse=True)
        sup_ptr = np.searchsorted(support // span, np.arange(num_meas + 1)).astype(np.int64)
        bit = local.astype(np.int64) - sup_ptr[ent_meas] + 1  # bit 0 is the observable
        words = max(1, -(-int(np.diff(sup_ptr).max(initial=0) + 1) // 64))
        row_mask = np.zeros((len(occ_row), words), dtype=np.uint64)
        np.bitwise_or.at(
            row_mask,
            (ent_row, bit >> 6),
            np.left_shift(np.uint64(1), (bit & 63).astype(np.uint64)),
        )
        row_mask[:, 0] |= rows.dem.obs[occ_row].astype(np.uint64)
        row_q = rows.dem.p[occ_row]

        # Every subset of every occurrence, occurrence-major, binary counting order.
        sizes = np.left_shift(np.int64(1), k)
        offset = np.zeros(len(events) + 1, dtype=np.int64)
        np.cumsum(sizes, out=offset[1:])
        total = int(offset[-1])
        sub_mask = np.zeros((total, words), dtype=np.uint64)
        sub_prob = np.empty(total, dtype=np.float64)
        for kk in np.unique(k).tolist():
            sel = np.flatnonzero(k == kk)
            masks = np.zeros((len(sel), 1, words), dtype=np.uint64)
            prob = p_event[sel][:, None]
            for j in range(kk):
                r = row_first[sel] + j
                q = row_q[r][:, None]
                masks = np.concatenate([masks, masks ^ row_mask[r][:, None, :]], axis=1)
                prob = np.concatenate([prob * (1.0 - q), prob * q], axis=1)
            pos = (offset[sel][:, None] + np.arange(1 << kk, dtype=np.int64)).ravel()
            sub_mask[pos] = masks.reshape(-1, words)
            sub_prob[pos] = prob.ravel()
        sub_meas = np.repeat(owner, sizes)

        # Merge equal (measurement, mask) outcomes: stable sort, first-appearance numbering.
        order = np.lexsort((*(sub_mask[:, w] for w in range(words)), sub_meas))
        sorted_mask, sorted_meas = sub_mask[order], sub_meas[order]
        head = np.ones(total, dtype=np.bool_)
        if total > 1:
            head[1:] = (sorted_meas[1:] != sorted_meas[:-1]) | np.any(
                sorted_mask[1:] != sorted_mask[:-1], axis=1
            )
        group = np.empty(total, dtype=np.int64)
        group[order] = np.cumsum(head) - 1
        first = order[head]  # first subset of each group (the sort is stable)
        rank = np.argsort(first, kind="stable")
        renumber = np.empty(len(first), dtype=np.int64)
        renumber[rank] = np.arange(len(first))
        pattern = renumber[group]  # pattern id of every subset (first-appearance order)
        num_pat = len(first)
        prob = np.bincount(pattern, weights=sub_prob, minlength=num_pat)  # added in subset order
        rep = first[rank]  # representative subset of each pattern
        pat_meas = sub_meas[rep]
        meas_ptr = np.searchsorted(pat_meas, np.arange(num_meas + 1)).astype(np.int64)
        # Normaliser: Python's float sum (compensated) of the measurement's probabilities.
        bounds = meas_ptr.tolist()
        norm = np.array([sum(prob[lo:hi].tolist()) for lo, hi in pairwise(bounds)], dtype=float)
        weight = -np.log(prob / norm[pat_meas])

        # Masks back to detector ids.
        raw = np.ascontiguousarray(sub_mask[rep].astype("<u8")).view(np.uint8)
        bits = np.unpackbits(raw.reshape(num_pat, 8 * words), axis=1, bitorder="little")
        pat_idx, pos_idx = np.nonzero(bits[:, 1:])
        dets = support[sup_ptr[pat_meas[pat_idx]] + pos_idx] - pat_meas[pat_idx] * span
        det_ptr = np.zeros(num_pat + 1, dtype=np.int64)
        np.cumsum(np.bincount(pat_idx, minlength=num_pat), out=det_ptr[1:])
        return cls(
            meas_ptr=meas_ptr,
            det_ptr=det_ptr,
            dets=dets.astype(np.int32),
            obs=bits[:, 0].astype(np.bool_),
            prob=prob,
            weight=weight,
            num_detectors=num_dets,
        )


def subset_counts(rows: EventRows, measurement_to_loss: Csr) -> np.ndarray:
    """float64 [M]: subsets to enumerate per measurement, ``sum_e 2**rows(e)``."""
    return _subset_counts(measurement_to_loss, rows.counts()[measurement_to_loss.indices])


def _subset_counts(measurement_to_loss: Csr, k: np.ndarray) -> np.ndarray:
    owner = np.repeat(np.arange(measurement_to_loss.num_rows), measurement_to_loss.lengths())
    sizes = np.ldexp(1.0, np.asarray(k, dtype=np.int64))
    return np.bincount(owner, weights=sizes, minlength=measurement_to_loss.num_rows)


def _check_limits(measurement_to_loss: Csr, k: np.ndarray, max_subsets: int) -> None:
    if not 1 <= max_subsets <= _MAX_LIMIT:
        raise ValueError(f"max_subsets must lie in [1, 2**40], got {max_subsets}")
    counts = _subset_counts(measurement_to_loss, k)
    over = np.flatnonzero(counts > max_subsets)
    if not len(over):
        return
    m = int(over[np.argmax(counts[over])])
    k_m = k[measurement_to_loss.indptr[m] : measurement_to_loss.indptr[m + 1]]
    raise PatternLimitError(
        f"{len(over)} measurement(s) exceed the Envelope-MLE pattern limit of {max_subsets} subset "
        f"combinations; e.g. measurement {m} has {len(k_m)} candidate loss events with "
        f"{int(k_m.sum())} envelope rows (up to {int(k_m.max())} per event), i.e. "
        f"{counts[m]:.4g} combinations. Such circuits keep atoms lost for many rounds (e.g. SWAP / "
        "MIDSWAP memory with a fixed CNOT order); use alternating orders or another decoder"
    )


def _ranges(start: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Concatenated ``arange(start[i], start[i] + length[i])`` (int64)."""
    start = np.asarray(start, dtype=np.int64)
    length = np.asarray(length, dtype=np.int64)
    total = int(length.sum())
    out = np.arange(total, dtype=np.int64)
    out += np.repeat(start - (np.cumsum(length) - length), length)
    return out
