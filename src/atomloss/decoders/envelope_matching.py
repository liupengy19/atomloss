"""Envelope-Matching: matching reweighted with each heralded measurement's envelope edges, with a
two-class (time-like / space-like) weight model.

Every loss event of measurement ``m`` contributes the graphlike edges of its envelope rows
(``EventRows``, ``Envelope.PAULI`` or ``Envelope.REMOVE_GATES``); the distinct (detectors,
observable) edges of ``m`` in first-appearance order (events ascending, rows in DEM order) with
their multiplicities form the envelope edges of ``m`` (``EnvelopeEdges``). When ``m`` is heralded,
every edge is merged into the matching graph ``mult`` times with the independent rule
(``ReweightedMatchingSession``), with weight

    w = (w_time if time-like else w_space) * scale * avg_base_weight,

where an edge is time-like when it has exactly two detectors with the same (x, y) coordinates
(truncated to integers; whatever their t and patch), every other edge (boundary edges included)
is space-like, and ``avg_base_weight`` is the mean weight of the loss-free matching graph. Each
edge gets the value of its own class. ``(w_time, w_space)`` come from ``cfg.weights_for(d)``
(tuned with ``atomloss tune``; a distance without weights uses the defaults (0.1, 0.5), with a
warning).

With ``zero_own_flip`` (the published rule's third class), the envelope edge of ``m`` that is
``m``'s own measurement flip (the detectors whose definition contains ``m`` and the observable
if it contains ``m``, each by parity; ``own_flip_mask``) gets weight 0 instead: the bit of a lost
atom's measurement is random. Measurements without such an edge (e.g. X-type ancillas on the Z
graph) are unchanged.

Rows become graphlike edges as follows: rows with one or two detectors are kept (rows without
detectors cannot be matched and are dropped); a row with more than two detectors is split by
patch ``(px, py)`` when it does not flip the observable and every patch part has at most two
detectors (the only hyperedges of the Pauli envelope, in transversal-CNOT circuits). Other
hyperedges (from the remove-gates envelope) are split into the fewest graphlike parts that are
edges of the loss-free matching graph and whose observables add up to the row's, else into as few
unknown ("remnant") parts as possible, in the spirit of stim's ``decompose_errors``.

The decoder needs the detectors of a single basis (one matching graph): a non-empty, single-basis
detector filter, enforced by the config and checked in ``prepare``.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import stim

from atomloss.config.enums import Envelope
from atomloss.config.schema import parse_tag
from atomloss.decoders.marginal_matching import (
    BaseGraph,
    EdgeTable,
    ReweightedMatchingSession,
    log_factor_of_weight,
)
from atomloss.decoders.naive_matching import NaiveFallback
from atomloss.decoders.rows import EventRows
from atomloss.loss.model import flat_instructions

if TYPE_CHECKING:
    from atomloss.config.decoders import EnvelopeMatchingConfig
    from atomloss.decoders.base import MapFn, ProblemView
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem

__all__ = [
    "EnvelopeEdges",
    "PreparedEnvelopeMatching",
    "envelope_edges",
    "graphlike_parts",
    "measurement_flips",
    "own_flip_mask",
    "prepare",
]

log = logging.getLogger(__name__)

Dets = tuple[int, ...]
Edge = tuple[Dets, bool]
MAX_COVER_DETECTORS = 8  # exhaustive graphlike covers up to this hyperedge size


@dataclass(frozen=True, slots=True, eq=False)
class EnvelopeEdges:
    """The envelope edges of every measurement: an ``EdgeTable`` (one contribution per distinct
    edge) with each edge's multiplicity and class."""

    table: EdgeTable
    mult: np.ndarray  # int64 [K]: occurrences among the measurement's events' edges
    time_like: np.ndarray  # bool [K]

    def log_factors(self, w_time: float, w_space: float, scale: float) -> np.ndarray:
        """float64 [K]: log merge factor ``mult * log(tanh(w / 2))`` of every contribution."""
        value = np.where(self.time_like, w_time, w_space)
        weight = value * scale * self.table.base.avg_weight
        return self.mult * log_factor_of_weight(weight)


def graphlike_parts(
    dets: Dets, obs: bool, patch: np.ndarray, base_faults: Mapping[Dets, bool]
) -> list[Edge]:
    """Graphlike edges of one envelope row (see the module docstring).

    ``patch``: int64 [D, 2] patch coordinates of the detectors; ``base_faults``: observable flip of
    every detector set of the loss-free matching graph.
    """
    if len(dets) <= 2:
        return [(dets, obs)] if dets else []
    groups: dict[tuple[int, int], list[int]] = {}
    for d in dets:
        groups.setdefault((int(patch[d, 0]), int(patch[d, 1])), []).append(d)
    if not obs and all(len(g) <= 2 for g in groups.values()):
        return [(tuple(g), False) for g in groups.values()]
    return _cover(dets, obs, base_faults)


def _cover(dets: Dets, obs: bool, base_faults: Mapping[Dets, bool]) -> list[Edge]:
    """Partition of ``dets`` into one/two-detector parts: one whose observables can add up to
    ``obs`` first, then the fewest parts outside the base graph, then the fewest parts (first in
    enumeration order on ties). Base parts keep the base observable; the first other part takes
    the remaining parity."""
    if len(dets) > MAX_COVER_DETECTORS:
        best = [dets[i : i + 2] for i in range(0, len(dets), 2)]
    else:
        scored: list[tuple[tuple[int, int, int], list[Dets]]] = []

        def visit(rest: Dets, parts: list[Dets]) -> None:
            if not rest:
                unknown = sum(p not in base_faults for p in parts)
                parity = sum(base_faults.get(p, False) for p in parts) % 2 == 1
                invalid = int(not unknown and parity != obs)
                scored.append(((invalid, unknown, len(parts)), parts))
                return
            a = rest[0]
            for i in range(1, len(rest)):
                visit(rest[1:i] + rest[i + 1 :], [*parts, (a, rest[i])])
            visit(rest[1:], [*parts, (a,)])

        visit(dets, [])
        best = min(scored, key=lambda item: item[0])[1]
    parity = sum(base_faults.get(p, False) for p in best) % 2 == 1
    fix = next((i for i, p in enumerate(best) if p not in base_faults), -1)
    return [(p, base_faults.get(p, i == fix and obs != parity)) for i, p in enumerate(best)]


def envelope_edges(problem: LossProblem, rows: EventRows) -> EnvelopeEdges:
    """The envelope edges of every measurement of ``problem`` from its envelope ``rows``."""
    base = BaseGraph.from_problem(problem)
    coords = problem.detector_coords()
    if coords.shape[1] < 5:
        coords = np.pad(coords, ((0, 0), (0, 5 - coords.shape[1])))
    ints = np.trunc(coords).astype(np.int64)  # int() of every coordinate
    xy, patch = ints[:, :2], ints[:, 3:5]
    faults = base.faults()
    m2l = problem.model.measurement_to_loss
    ptr, ind = m2l.indptr.tolist(), m2l.indices.tolist()
    edges: list[list[Edge]] = []
    mult: list[int] = []
    for m in range(problem.num_measurements):
        counts: dict[Edge, int] = {}
        for e in ind[ptr[m] : ptr[m + 1]]:
            for dets, obs in rows.event_keys(e):
                for edge in graphlike_parts(dets, obs, patch, faults):
                    counts[edge] = counts.get(edge, 0) + 1
        edges.append(list(counts))
        mult.extend(counts.values())
    first = np.fromiter((d[0] for m in edges for d, _ in m), dtype=np.int64, count=len(mult))
    last = np.fromiter((d[-1] for m in edges for d, _ in m), dtype=np.int64, count=len(mult))
    time_like = (first != last) & np.all(xy[first] == xy[last], axis=1)
    return EnvelopeEdges(
        table=EdgeTable.build(base, edges),
        mult=np.asarray(mult, dtype=np.int64),
        time_like=time_like,
    )


def measurement_flips(problem: LossProblem) -> list[Edge]:
    """(detectors, observable) that a flip of each measurement of ``problem`` flips: the
    problem's detectors and observable ``obs_index`` whose definitions contain it an odd number
    of times."""
    num_meas = problem.num_measurements
    dets: list[set[int]] = [set() for _ in range(num_meas)]
    obs = [False] * num_meas
    nm = nd = 0
    for op in flat_instructions(problem.circuit.flattened()):
        name = op.name
        if name == "DETECTOR":
            for t in op.targets_copy():
                if t.is_measurement_record_target:
                    dets[nm + t.value] ^= {nd}
            nd += 1
        elif name == "OBSERVABLE_INCLUDE":
            if int(op.gate_args_copy()[0]) == problem.obs_index:
                for t in op.targets_copy():
                    if t.is_measurement_record_target:
                        obs[nm + t.value] ^= True
        elif stim.gate_data(name).produces_measurements:
            nm += op.num_measurements
    if nm != num_meas or nd != problem.num_detectors:
        raise AssertionError(f"counted {nm} measurements / {nd} detectors in the circuit")
    return [(tuple(sorted(d)), o) for d, o in zip(dets, obs, strict=True)]


def own_flip_mask(problem: LossProblem, edges: EnvelopeEdges) -> np.ndarray:
    """bool [K]: contribution k of measurement m is m's own measurement-flip edge
    (``measurement_flips``; every contribution of m is a distinct edge, so at most one)."""
    flips = measurement_flips(problem)
    table = edges.table
    sets = table.detector_sets()
    ptr = table.meas_ptr.tolist()
    mask = np.zeros(table.num_contributions, dtype=np.bool_)
    for m, (own, own_obs) in enumerate(flips):
        if not own:
            continue
        for k in range(ptr[m], ptr[m + 1]):
            if sets[table.pair[k]] == own and bool(table.obs[k]) == own_obs:
                mask[k] = True
    return mask


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEnvelopeMatching:
    view: ProblemView
    edges: EnvelopeEdges
    weights: tuple[float, float]  # (w_time, w_space) at the problem's distance
    scale: float
    fallback: NaiveFallback
    own_flip: np.ndarray | None = None  # zero_own_flip: bool [K] contributions with weight 0

    @property
    def kind(self) -> Literal["matching"]:
        return "matching"

    def with_weights(self, w_time: float, w_space: float) -> PreparedEnvelopeMatching:
        """The same decoder with other class values (cheap; used by ``atomloss tune``)."""
        return dataclasses.replace(self, weights=(float(w_time), float(w_space)))

    def log_factors(self) -> np.ndarray:
        factors = self.edges.log_factors(*self.weights, self.scale)
        if self.own_flip is not None:
            factors[self.own_flip] = -np.inf  # weight 0: a fair coin
        return factors

    def open(self) -> ReweightedMatchingSession:
        return ReweightedMatchingSession(
            self.view, self.edges.table, self.log_factors(), self.fallback
        )


def check_single_basis(detectors: Sequence[str]) -> None:
    """ValueError unless ``detectors`` is a non-empty filter of one basis (e.g. ['Z_0'])."""
    bases = {parsed[0] if (parsed := parse_tag(tag)) else tag for tag in detectors}
    if len(bases) != 1:
        raise ValueError(
            "Envelope-Matching needs detectors of a single basis, e.g. ['Z_0'] "
            f"(got {list(detectors) or 'all detectors'})"
        )


def prepare(
    problem: LossProblem,
    cfg: EnvelopeMatchingConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> PreparedEnvelopeMatching:
    check_single_basis(problem.detectors)
    d = problem.bundle.d
    if d not in cfg.weights:
        log.warning(
            "Envelope-Matching has no weights for d=%d; using the defaults %s (tune them with "
            "'atomloss tune')",
            d,
            cfg.weights_for(d),
        )
    rows = EventRows.build(problem, Envelope(cfg.envelope), map_fn=map_fn, cache=cache)
    edges = envelope_edges(problem, rows)
    return PreparedEnvelopeMatching(
        view=problem.view,
        edges=edges,
        weights=cfg.weights_for(d),
        scale=cfg.scale,
        fallback=NaiveFallback.from_problem(problem),
        own_flip=own_flip_mask(problem, edges) if cfg.zero_own_flip else None,
    )
