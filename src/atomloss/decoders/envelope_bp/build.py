"""Building the Envelope-BP instances of a problem: the BP instance over the decoder's detectors and
the graph-like instance over its matching detectors.

**BP instance** (``bp_instance``): over the detectors of the decoder's problem (all of them by
default), from

- the mechanisms of the loss-free noisy circuit: ``LossProblem.loss_free_dem`` (gauge-tolerant,
  not decomposed, so hyperedges such as the Y errors that touch X- and Z-type detectors stay one
  mechanism), merged per (detectors, observable) with the independent rule
  (``SparseDEM.merged``), probabilities clipped to [1e-12, 1/2];
- the envelope rows of every reachable loss event, ``EventRows.build(problem, envelope)`` (Pauli
  Envelope from one tagged DEM pass, or Remove Gates from one DEM per event through ``map_fn`` and
  the ``PrepCache``).

**Graph-like instance** (``graphlike_instance``): the same over the matching detectors only, from
a second ``LossProblem`` with that detector filter (same measurement and loss ids, see
``atomloss.decoders.problem``), with

- the mechanisms of its decomposed loss-free DEM (``LossProblem.matching_dem``, one column per
  graph-like component, merged and sorted as the reweighted-matching base graph is);
- its envelope rows made graph-like with ``envelope_matching.graphlike_parts`` (rows with one or
  two detectors are kept; the rare larger ones are split, each part then counting as a row of its
  own; rows without detectors are dropped).

Envelope rows of one event with equal keys are one row (the XOR of independent fair coins is a
fair coin). The model needs every row to be a fair coin: the Pauli Envelope rows always are, and
the Remove Gates rows of the circuits of ``atomloss.circuits`` are (``tools/envelope_bp_span.py``
checks that the span of each event's remove-gates DEM equals the span of its envelope rows);
other probabilities raise.

Both instances are memoised on the problem (``LossProblem.memo``), so the Envelope-BP decoders of
one point that share a detector filter share them; nothing here is expensive enough for the disk
cache (seconds at d = 9; the Remove Gates rows are cached by ``EventRows``).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from atomloss.config.enums import Envelope
from atomloss.decoders.dem import SparseDEM
from atomloss.decoders.envelope_bp.instance import EnvelopeInstance, RowTable, build_instance
from atomloss.decoders.envelope_matching import graphlike_parts
from atomloss.decoders.marginal_matching import BaseGraph
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.rows import EventRows

if TYPE_CHECKING:
    from atomloss.decoders.base import MapFn
    from atomloss.decoders.cache import PrepCache

__all__ = [
    "MIN_PROBABILITY",
    "bp_instance",
    "graphlike_instance",
    "matching_columns",
    "matching_patch",
    "matching_problem",
]

log = logging.getLogger(__name__)

MIN_PROBABILITY = 1e-12  # mechanisms below are clipped (finite prior LLRs)


def matching_problem(problem: LossProblem, detectors: Sequence[str]) -> LossProblem:
    """The problem of the matching detectors (``problem`` itself for the same filter)."""
    tags = tuple(sorted(set(detectors)))
    if tags == problem.detectors:
        return problem
    return problem.memo(
        "envelope_bp:matching_problem:" + ",".join(tags),
        lambda: LossProblem.build(problem.bundle, tags, problem.observable),
    )


def matching_columns(problem: LossProblem, mproblem: LossProblem) -> np.ndarray:
    """int64 [Dm]: position of every matching detector among the detectors of ``problem``."""
    pos = np.full(problem.bundle.num_detectors, -1, dtype=np.int64)
    pos[problem.det_columns] = np.arange(problem.num_detectors, dtype=np.int64)
    cols = pos[mproblem.det_columns]
    if np.any(cols < 0):
        raise ValueError(
            f"matching detectors {list(mproblem.detectors)} are not all among the decoder's "
            f"detectors {list(problem.detectors) or 'all'}"
        )
    return cols


def matching_patch(problem: LossProblem) -> np.ndarray:
    """int64 [D, 2] patch coordinates of the detectors (for ``graphlike_parts``)."""
    coords = problem.detector_coords()
    if coords.shape[1] < 5:
        coords = np.pad(coords, ((0, 0), (0, 5 - coords.shape[1])))
    return np.trunc(coords).astype(np.int64)[:, 3:5]


def _fair_rows(rows: EventRows) -> None:
    if rows.num_rows and not np.allclose(rows.dem.p, 0.5, rtol=0.0, atol=1e-9):
        bad = np.unique(rows.dem.p[~np.isclose(rows.dem.p, 0.5, rtol=0.0, atol=1e-9)])
        raise ValueError(
            "Envelope-BP models every envelope row as a fair coin, but the "
            f"{rows.envelope.value} envelope has rows with p = {bad[:5].tolist()}"
        )


def _mechanisms(dem: SparseDEM) -> list[tuple[tuple[tuple[int, ...], bool], float]]:
    p = np.clip(dem.p, MIN_PROBABILITY, 0.5).tolist()
    return list(zip(dem.column_keys(), p, strict=True))


def bp_instance(
    problem: LossProblem,
    envelope: Envelope,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> EnvelopeInstance:
    """The instance over the detectors of ``problem`` (memoised; see the module docstring)."""

    def build() -> EnvelopeInstance:
        mechanisms = _mechanisms(problem.loss_free_dem().merged())
        rows = EventRows.build(problem, envelope, map_fn=map_fn, cache=cache)
        _fair_rows(rows)
        table = RowTable.empty()
        event_rows: list[tuple[int, ...]] = [()] * problem.num_loss
        for e in np.flatnonzero(rows.reachable).tolist():
            event_rows[e] = tuple(sorted({table.add(key) for key in rows.event_keys(e)}))
        inst = build_instance(
            problem.num_detectors,
            mechanisms,
            table,
            event_rows,
            problem.model,
            problem.bundle.noise.herald_flip,
        )
        log.debug(
            "Envelope-BP instance: %d detectors, %d mechanisms, %d envelope rows, %d classes",
            inst.num_detectors,
            inst.num_pauli,
            inst.num_env,
            inst.num_classes,
        )
        return inst

    return problem.memo(f"envelope_bp:instance:{Envelope(envelope).value}", build)


def graphlike_instance(
    problem: LossProblem,
    envelope: Envelope,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> EnvelopeInstance:
    """The graph-like instance of a matching problem (single basis; memoised)."""

    def build() -> EnvelopeInstance:
        dem = SparseDEM.from_stim(
            problem.matching_dem(),
            problem.obs_index,
            decompose=True,
            num_detectors=problem.num_detectors,
        )
        mechanisms = _mechanisms(dem.merged().sorted())
        if any(not 1 <= len(dets) <= 2 for (dets, _), _ in mechanisms):
            raise AssertionError("a decomposed DEM component is not graph-like")
        rows = EventRows.build(problem, envelope, map_fn=map_fn, cache=cache)
        _fair_rows(rows)
        faults = BaseGraph.from_problem(problem).faults()
        patch = matching_patch(problem)
        table = RowTable.empty()
        event_rows: list[tuple[int, ...]] = [()] * problem.num_loss
        split = 0
        for e in np.flatnonzero(rows.reachable).tolist():
            ids: set[int] = set()
            for dets, obs in rows.event_keys(e):
                parts = graphlike_parts(dets, obs, patch, faults)
                split += len(parts) > 1
                ids.update(table.add(part) for part in parts)
            event_rows[e] = tuple(sorted(ids))
        if split:
            log.info("Envelope-BP: %d envelope rows split into graph-like parts", split)
        return build_instance(
            problem.num_detectors,
            mechanisms,
            table,
            event_rows,
            problem.model,
            problem.bundle.noise.herald_flip,
        )

    return problem.memo(f"envelope_bp:graphlike:{Envelope(envelope).value}", build)
