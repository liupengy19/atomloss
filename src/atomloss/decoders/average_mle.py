"""Average-MLE: minimum-weight decoding on the loss-averaged DEM.

Precomputation (``prepare``, once per problem, in the parent process):

1. Per loss event, its DEM: the REMOVE_GATES ``EventRows`` (``atomloss.decoders.rows``), i.e. the
   Pauli-free circuit with the event's gates removed and ``X_ERROR(0.5)`` + ``Z_ERROR(0.5)`` before
   its measurement. The Pauli noise is stripped before the envelope is inserted, so the
   ``X_ERROR(0.5)`` stays and a lost Z-basis readout is randomised: every event whose measurement
   enters a detector or the observable has a non-empty DEM.
2. Per measurement ``m``, the loss-averaged DEM over its candidate events
   ``e in measurement_to_loss[m]``: every row of ``e`` scaled to ``p_row * (p_e / sum p)``
   (``p_e`` = the event's ``I_ERROR[loss]`` probability, the sum in Python ``sum`` order), rows
   with equal (detectors, observable) combined in event order with ``p1 + p2 - 2 p1 p2`` (XOR of
   independent mechanisms), first-appearance order. A measurement without candidates (or whose
   candidates all have probability 0) has an empty averaged DEM.
3. The union edge table: the loss-free Pauli DEM's mechanisms (``LossProblem.loss_free_dem``, in
   DEM order) followed by every other mechanism of the averaged DEMs (first appearance).

Per shot (the Pauli DEM XOR-combined with the averaged DEMs of the heralded measurements,
vectorised over the union table): every Pauli mechanism and every mechanism of a heralded
measurement is a column. A mechanism of a heralded measurement's averaged DEM gets
``p = (1 - prod_i (1 - 2 p_i)) / 2`` over its Pauli probability (if any) and the heralded entries
(in herald order); the other Pauli mechanisms keep their probability. The parity MILP
(``atomloss.decoders.gurobi``, no y variables) minimises ``c.x`` with ``c = ln((1 - p) / p)``
(computed as ``-log(p / (1 - p))`` in float64) and predicts ``o.x mod 2``.

Mechanisms with ``p >= 0.5``: ``c = ln((1 - p) / p)`` is used unclipped, which is the exact MLE
weight of an independent mechanism. ``p = 0.5`` (e.g. the mechanisms of a measurement with a single
candidate event, and any mechanism combined with one) costs 0, so the solver may use it for free;
``p > 0.5`` (only possible for a Pauli mechanism above 0.5) has a negative weight: firing it is
more likely than not. Loss entries have ``p <= 0.5``, so combining never moves a mechanism across
0.5. Columns whose combined probability rounds to 0 cannot fire and are left out
(their weight would be infinite).

Shot loop and statuses: ``atomloss.decoders.gurobi.MilpSession`` (engine hard timeouts, trivial
shots, ``on_shot``, solver limits, naive-matching fallback, FLAG_NO_CANDIDATE for heralded
measurements without a candidate event, whose averaged DEM is empty). An infeasible MILP raises
``MilpInfeasibleError``. That needs a syndrome outside the GF(2) span of the Pauli DEM and the
heralded measurements' mechanisms; in every tested circuit the Pauli DEM's span holds all event
rows (full rank; the toric code has one global parity, which loss preserves), so it only happens
without Pauli noise (e.g. pure loss noise, where an unheralded loss is unexplainable).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Literal

import numpy as np
import scipy.sparse as sp

from atomloss.config.enums import Envelope
from atomloss.decoders.dem import SparseDEM, logit_weights
from atomloss.decoders.gurobi import MilpSession, ParityMilp, SolverParams
from atomloss.decoders.naive_matching import observable_fallback
from atomloss.decoders.rows import EventRows

if TYPE_CHECKING:
    from atomloss.config.decoders import AverageMLEConfig
    from atomloss.decoders.base import Fallback, MapFn, ProblemView, ShotInputs
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss.model import Csr

__all__ = [
    "AverageMLESession",
    "AveragedDems",
    "PreparedAverageMLE",
    "average_measurement_dems",
    "prepare",
]

Key = tuple[tuple[int, ...], bool]


@dataclass(frozen=True, slots=True, eq=False)
class AveragedDems:
    """Loss-averaged DEM of every measurement, as entries of one union edge table.

    Union columns ``0 .. num_pauli - 1`` are the Pauli DEM's mechanisms (``union.p`` holds their
    probabilities; 0 for the other columns). The averaged DEM of measurement ``m`` is
    ``edge[ptr[m]:ptr[m + 1]]`` (union columns, first-appearance order) with probabilities ``p``
    alike.
    """

    union: SparseDEM  # H uint8 [D, U], obs bool [U], p float64 [U]
    num_pauli: int
    ptr: np.ndarray  # int64 [M + 1]
    edge: np.ndarray  # int64 [nnz]: union column of each entry
    p: np.ndarray  # float64 [nnz]: averaged probability of each entry

    @classmethod
    def build(
        cls, pauli: SparseDEM, rows: EventRows, m2l: Csr, loss_prob: np.ndarray
    ) -> AveragedDems:
        """Union table and averaged DEMs from the Pauli DEM and the per-event DEMs ``rows``.

        Only the events listed in ``m2l`` are read; ``rows`` may cover a subset of them (e.g. in
        tests), in which case the measurements with a missing event get a partial average.
        """
        keys: dict[Key, int] = {}
        for j, key in enumerate(pauli.column_keys()):
            if keys.setdefault(key, j) != j:
                raise ValueError(f"the Pauli DEM lists mechanism {key} twice")
        num_pauli = len(keys)
        row_keys = rows.dem.column_keys()
        row_key = np.fromiter(
            (keys.setdefault(k, len(keys)) for k in row_keys), dtype=np.int64, count=len(row_keys)
        )
        ptr, key, p = average_measurement_dems(
            rows.event_ptr, row_key, rows.dem.p, m2l, loss_prob, num_keys=len(keys)
        )
        # union = Pauli mechanisms + the row mechanisms some averaged DEM uses (first appearance)
        extra = np.unique(key[key >= num_pauli], return_index=True)
        order = extra[0][np.argsort(extra[1], kind="stable")]
        remap = np.full(len(keys), -1, dtype=np.int64)
        remap[:num_pauli] = np.arange(num_pauli)
        remap[order] = num_pauli + np.arange(len(order))
        first_row = np.full(len(keys), -1, dtype=np.int64)
        uniq, first = np.unique(row_key, return_index=True)
        first_row[uniq] = first
        extra_rows = rows.dem.select(first_row[order])
        union = SparseDEM(
            sp.csc_array(sp.hstack([pauli.H, extra_rows.H], format="csc", dtype=np.uint8)),
            np.concatenate([pauli.obs, extra_rows.obs]),
            np.concatenate([pauli.p, np.zeros(len(order))]),
        )
        return cls(union=union, num_pauli=num_pauli, ptr=ptr, edge=remap[key], p=p)

    @property
    def num_measurements(self) -> int:
        return len(self.ptr) - 1

    @property
    def num_union(self) -> int:
        return self.union.num_errors

    def entries(self, m: int) -> slice:
        return slice(int(self.ptr[m]), int(self.ptr[m + 1]))

    def measurement_dem(self, m: int) -> SparseDEM:
        """The averaged DEM of measurement ``m``."""
        sl = self.entries(m)
        cols = self.union.select(self.edge[sl])
        return SparseDEM(cols.H, cols.obs, self.p[sl].copy())

    def num_entries(self, heralds: np.ndarray) -> int:
        """Entries the averaged DEMs of ``heralds`` add (0: the shot's DEM is the Pauli DEM)."""
        heralds = np.asarray(heralds, dtype=np.int64)
        return int(np.sum(self.ptr[heralds + 1] - self.ptr[heralds]))

    def combine(self, heralds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(int64 union columns, ascending; float64 probabilities) of a shot's DEM.

        ``heralds``: the shot's heralded measurement ids (ascending). Every Pauli mechanism is a
        column. A mechanism of a heralded measurement's averaged DEM gets
        ``(1 - prod (1 - 2 p_i)) / 2`` over its Pauli probability (if any) and the entries, the
        product taken in herald order. The other Pauli mechanisms keep their probability exactly
        (the formula with a single factor can move it by an ulp).
        """
        heralds = np.asarray(heralds, dtype=np.int64)
        lo = self.ptr[heralds]
        n = self.ptr[heralds + 1] - lo
        total = int(n.sum())
        if not total:
            return np.arange(self.num_pauli, dtype=np.int64), self.union.p[: self.num_pauli].copy()
        pos = np.repeat(lo - (np.cumsum(n) - n), n) + np.arange(total, dtype=np.int64)
        idx = self.edge[pos]
        acc = 1.0 - 2.0 * self.union.p  # 1 for the non-Pauli columns
        np.multiply.at(acc, idx, 1.0 - 2.0 * self.p[pos])  # in herald order
        hit = np.zeros(self.num_union, dtype=np.bool_)
        hit[idx] = True
        p = np.where(hit, (1.0 - acc) * 0.5, self.union.p)
        hit[: self.num_pauli] = True
        cols = np.flatnonzero(hit)
        p = p[cols]
        keep = p > 0.0
        if not keep.all():
            cols, p = cols[keep], p[keep]
        return cols, p


def average_measurement_dems(
    event_ptr: np.ndarray,
    row_key: np.ndarray,
    row_p: np.ndarray,
    m2l: Csr,
    loss_prob: np.ndarray,
    *,
    num_keys: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loss-averaged DEM of every measurement from per-event rows, vectorised.

    Event ``e``'s rows are ``event_ptr[e]:event_ptr[e + 1]`` with mechanism ids ``row_key`` (in
    ``[0, num_keys)``) and probabilities ``row_p``. Returns ``(ptr [M + 1], key, p)``: the entries
    of measurement ``m`` (``ptr[m]:ptr[m + 1]``) in first-appearance order; entries of probability
    0 (from events of probability 0) are dropped.
    """
    num_m = m2l.num_rows
    events = m2l.indices.astype(np.int64)
    owner = np.repeat(np.arange(num_m, dtype=np.int64), m2l.lengths())
    prob = loss_prob[events]
    # total = sum(python floats) (compensated in Python >= 3.12), weight = p_e / total
    prob_list = prob.tolist()
    bounds = m2l.indptr.tolist()
    totals = np.array([sum(prob_list[a:b]) for a, b in pairwise(bounds)], dtype=np.float64)
    denom = totals[owner]
    weight = np.divide(prob, denom, out=np.zeros_like(prob), where=denom > 0)
    # items: the rows of every candidate event, events in m2l order, rows in DEM order
    start = event_ptr[events]
    count = event_ptr[events + 1] - start
    total = int(count.sum())
    item_row = np.repeat(start - (np.cumsum(count) - count), count) + np.arange(total)
    item_owner = np.repeat(owner, count)
    item_key = row_key[item_row]
    item_p = row_p[item_row] * np.repeat(weight, count)
    nonzero = item_p > 0.0
    item_owner, item_key, item_p = item_owner[nonzero], item_key[nonzero], item_p[nonzero]
    # one group per (measurement, mechanism), numbered in first-appearance order (items are
    # grouped by measurement, measurements ascending)
    combined = item_owner * max(num_keys, 1) + item_key
    _, first, inverse = np.unique(combined, return_index=True, return_inverse=True)
    rank_of = np.empty(len(first), dtype=np.int64)
    rank_of[np.argsort(first, kind="stable")] = np.arange(len(first))
    group = rank_of[inverse]
    heads = np.sort(first)
    p = item_p[heads].copy()
    # fold the later items of each group in item order: p1 + p2 - 2 p1 p2 (XOR combination)
    order = np.argsort(group, kind="stable")
    starts = np.searchsorted(group[order], np.arange(len(first)))
    rank = np.empty(len(group), dtype=np.int64)
    rank[order] = np.arange(len(group)) - np.repeat(
        starts, np.bincount(group, minlength=len(first))
    )
    for r in range(1, int(rank.max(initial=0)) + 1):
        sel = rank == r
        g = group[sel]
        q = item_p[sel]
        p[g] = p[g] + q - 2.0 * p[g] * q
    ptr = np.zeros(num_m + 1, dtype=np.int64)
    np.cumsum(np.bincount(item_owner[heads], minlength=num_m), out=ptr[1:])
    return ptr, item_key[heads], p


@dataclass(frozen=True, slots=True, eq=False)
class PreparedAverageMLE:
    view: ProblemView
    params: SolverParams
    fallback: Fallback  # naive matching (observable_fallback)
    dems: AveragedDems

    @property
    def kind(self) -> Literal["milp"]:
        return "milp"

    def open(self) -> AverageMLESession:
        return AverageMLESession(self)


class AverageMLESession(MilpSession):
    """``DecoderSession`` of Average-MLE: one union-table MILP per non-trivial shot."""

    def __init__(self, prepared: PreparedAverageMLE) -> None:
        super().__init__(prepared.view, prepared.params, prepared.fallback)
        self.dems = prepared.dems
        union, n = self.dems.union, self.dems.num_pauli
        # shots whose heralds add nothing decode on the Pauli DEM as is
        self._pauli = (
            sp.csc_array(union.H[:, :n]),
            logit_weights(union.p[:n]),
            union.obs[:n].copy(),
        )

    def build(self, inputs: ShotInputs, k: int) -> ParityMilp:
        heralds = inputs.heralds(k, candidates_only=True)  # the others have empty averaged DEMs
        if not self.dems.num_entries(heralds):
            a_x, c, o_x = self._pauli
            return ParityMilp(syndrome=inputs.det[k], a_x=a_x, c=c, o_x=o_x)
        cols, p = self.dems.combine(heralds)
        union = self.dems.union
        return ParityMilp(
            syndrome=inputs.det[k], a_x=union.H[:, cols], c=logit_weights(p), o_x=union.obs[cols]
        )


def prepare(
    problem: LossProblem,
    cfg: AverageMLEConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> PreparedAverageMLE:
    """Per-event DEMs (remove-gates rows, sharded over ``map_fn``, cached), averaged DEMs and the
    union edge table of ``problem``."""
    rows = EventRows.build(problem, Envelope.REMOVE_GATES, map_fn=map_fn, cache=cache)
    model = problem.model
    dems = AveragedDems.build(
        problem.loss_free_dem(), rows, model.measurement_to_loss, model.loss_prob
    )
    return PreparedAverageMLE(
        view=problem.view,
        params=SolverParams.from_config(cfg),
        fallback=observable_fallback(problem),
        dems=dems,
    )
