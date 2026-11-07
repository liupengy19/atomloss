"""Naive Matching: loss-unaware minimum-weight matching.

The decoder ignores heralds and matches on the decomposed DEM of the problem's loss-free noisy
circuit (``circuit_without_loss.detector_error_model(decompose_errors=True)``), with
``pymatching.Matching.from_detector_error_model`` and ``decode_batch``. It predicts observable
``obs_index`` (pymatching fault id = observable index; an observable no mechanism flips is never
predicted).

``NaiveFallback`` is the same predictor as a small picklable object (DEM text + observable; the
pymatching graph is built lazily and not pickled). MILP sessions use it for shots without a usable
solution (``TIMEOUT_NO_INCUMBENT``, ``HARD_TIMEOUT``, ``WORK_LIMIT`` without an incumbent).

A syndrome without any perfect matching (odd parity on a connected component of the graph that
has no boundary; e.g. every detection event of a pure-loss circuit, whose loss-free DEM has no
mechanism at all) predicts 0 for that shot, which gets ``Status.UNMATCHED`` (below HARD_TIMEOUT)
and is counted in ``unmatched``, with one warning; ``decode_or_zero`` implements this for every
matching decoder.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pymatching
import stim

from atomloss.decoders.base import (
    DecodeResult,
    ProblemView,
    Selection,
    Status,
    shot_inputs,
)

if TYPE_CHECKING:
    from atomloss.config.decoders import NaiveMatchingConfig
    from atomloss.decoders.base import MapFn
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss.batch import ShotBatch

__all__ = [
    "ColumnFallback",
    "NaiveFallback",
    "NaiveMatchingSession",
    "PreparedNaiveMatching",
    "decode_or_zero",
    "observable_fallback",
    "prepare",
]

log = logging.getLogger(__name__)


def _unmatchable(exc: ValueError) -> bool:
    """pymatching's error for a syndrome without any perfect matching (not e.g. a shape error)."""
    return "no perfect matching" in str(exc).lower()


def decode_or_zero(
    matching: pymatching.Matching, syndromes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(uint8 [S, O] predicted observables, bool [S] unmatchable shots) of uint8 [S, D]
    ``syndromes``: ``decode_batch``, and shot by shot when some syndrome has no perfect matching
    (those shots predict no flip). Other pymatching errors propagate."""
    unmatched = np.zeros(len(syndromes), dtype=np.bool_)
    try:
        return np.asarray(matching.decode_batch(syndromes), dtype=np.uint8), unmatched
    except ValueError as exc:
        if not _unmatchable(exc):
            raise
    out = np.zeros((len(syndromes), matching.num_fault_ids), dtype=np.uint8)
    for i, syndrome in enumerate(syndromes):
        try:
            out[i] = np.asarray(matching.decode(syndrome), dtype=np.uint8)
        except ValueError as exc:
            if not _unmatchable(exc):
                raise
            unmatched[i] = True
    return out, unmatched


def warn_unmatched(count: int, total: int) -> None:
    """The warning logged by matching decoders the first time a syndrome cannot be matched."""
    log.warning(
        "%d of %d syndromes have no perfect matching (odd parity on a component without a "
        "boundary, e.g. no Pauli noise); predicting no flip for such shots",
        count,
        total,
    )


class NaiveFallback:
    """Naive-matching predictions for detection events of one problem (picklable)."""

    __slots__ = ("_matching", "dem_text", "obs_index", "unmatched")

    def __init__(self, dem: stim.DetectorErrorModel | str, obs_index: int) -> None:
        self.dem_text = dem if isinstance(dem, str) else str(dem)  # DEM text is full precision
        self.obs_index = obs_index
        self.unmatched = 0  # shots without a perfect matching so far (predicted 0)
        self._matching: pymatching.Matching | None = None

    @classmethod
    def from_problem(cls, problem: LossProblem) -> NaiveFallback:
        return cls(problem.matching_dem(), problem.obs_index)

    def __getstate__(self) -> tuple[str, int]:
        return self.dem_text, self.obs_index

    def __setstate__(self, state: tuple[str, int]) -> None:
        self.dem_text, self.obs_index = state
        self.unmatched = 0
        self._matching = None

    @property
    def matching(self) -> pymatching.Matching:
        if self._matching is None:
            dem = stim.DetectorErrorModel(self.dem_text)
            self._matching = pymatching.Matching.from_detector_error_model(dem)
        return self._matching

    def predict(self, det: np.ndarray) -> np.ndarray:
        """bool [S] predicted flips of the observable from bool [S, D] detection events."""
        return self.predict_masked(det)[0]

    def predict_masked(self, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(bool [S] predictions, bool [S] shots without a perfect matching, predicted 0)."""
        det = np.asarray(det)
        if det.ndim != 2:
            raise ValueError(f"expected detection events of shape [S, D], got {det.shape}")
        if not len(det):
            return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.bool_)
        pred, unmatched = decode_or_zero(self.matching, det.astype(np.uint8, copy=False))
        count = int(np.count_nonzero(unmatched))
        if count:
            if not self.unmatched:
                warn_unmatched(count, len(det))
            self.unmatched += count
        if pred.ndim != 2 or pred.shape[1] <= self.obs_index:
            return np.zeros(len(det), dtype=np.bool_), unmatched
        return pred[:, self.obs_index].astype(np.bool_), unmatched


@dataclass(frozen=True, slots=True, eq=False)
class ColumnFallback:
    """``NaiveFallback`` of a sub-problem, fed with its ``columns`` of a larger problem's
    detection events (picklable)."""

    fallback: NaiveFallback
    columns: np.ndarray  # int64 [Dm]: the sub-problem's detectors among the problem's

    @property
    def unmatched(self) -> int:
        return self.fallback.unmatched

    def predict(self, det: np.ndarray) -> np.ndarray:
        """bool [S] predicted flips of the observable from bool [S, D] detection events."""
        det = np.asarray(det)
        if det.ndim != 2:
            raise ValueError(f"expected detection events of shape [S, D], got {det.shape}")
        return self.fallback.predict(det[:, self.columns])


def observable_fallback(problem: LossProblem) -> NaiveFallback | ColumnFallback:
    """The naive-matching fallback of a MILP decoder on ``problem``.

    The circuit's only observable (``observable = ""``, e.g. memory): ``NaiveFallback`` of the
    problem itself. A named observable (e.g. ``"Z_1"`` of the transversal CNOT, where stim cannot
    decompose the DEM of all detectors into graph-like errors): naive matching on the sub-problem
    of the observable's detectors, ``matching_problem(problem, [observable])`` (the Envelope-BP
    fallback with ``matching_detectors = [observable]``, and the ``naive_matching`` decoder with
    ``detectors = [observable]``), fed with only those columns.
    """
    if not problem.observable:
        return NaiveFallback.from_problem(problem)
    from atomloss.decoders.envelope_bp.build import matching_columns, matching_problem

    mproblem = matching_problem(problem, (problem.observable,))
    if not mproblem.num_detectors:
        raise ValueError(f"no detector is tagged {problem.observable!r} (the observable's tag)")
    fallback = NaiveFallback.from_problem(mproblem)
    if mproblem is problem:
        return fallback
    return ColumnFallback(fallback, matching_columns(problem, mproblem))


@dataclass(frozen=True, slots=True, eq=False)
class PreparedNaiveMatching:
    view: ProblemView
    fallback: NaiveFallback

    @property
    def kind(self) -> Literal["matching"]:
        return "matching"

    def open(self) -> NaiveMatchingSession:
        return NaiveMatchingSession(self)


class NaiveMatchingSession:
    """``DecoderSession`` of Naive Matching: OK, UNMATCHED for syndromes without a perfect
    matching (predicted 0) and HARD_TIMEOUT where the engine says so."""

    def __init__(self, prepared: PreparedNaiveMatching) -> None:
        self.view = prepared.view
        self.fallback = prepared.fallback

    @property
    def unmatched(self) -> int:
        """Shots decoded so far whose syndrome had no perfect matching (predicted 0)."""
        return self.fallback.unmatched

    def decode(
        self,
        batch: ShotBatch,
        shots: Selection = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> DecodeResult:
        del on_shot  # one batched call; no per-shot heartbeat needed
        start = time.perf_counter()
        inputs = shot_inputs(self.view, batch, shots, hard_timeout=hard_timeout)
        pred, unmatched = self.fallback.predict_masked(inputs.det)
        status = np.zeros(len(inputs), dtype=np.uint8)
        status[unmatched] = Status.UNMATCHED
        status[inputs.hard_timeout] = Status.HARD_TIMEOUT
        return DecodeResult(pred, status, time.perf_counter() - start)

    def close(self) -> None:
        pass


def prepare(
    problem: LossProblem,
    cfg: NaiveMatchingConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> PreparedNaiveMatching:
    del cfg, map_fn, cache  # nothing to configure, parallelise or cache
    return PreparedNaiveMatching(view=problem.view, fallback=NaiveFallback.from_problem(problem))
