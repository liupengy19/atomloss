"""Decoder protocols, per-shot status codes and the shared ShotBatch -> decoder-input helper.

Life cycle (see ``docs/architecture.md``): the engine builds a ``LossProblem`` per decoder
filter, calls ``registry.prepare_decoder`` in the parent process and forks workers; every worker
calls ``PreparedDecoder.open()`` once (a MILP session creates its Gurobi Env there) and then
``DecoderSession.decode(batch, shots, hard_timeout=..., on_shot=...)`` per task.

``PreparedDecoder`` objects hold numpy arrays and small python objects only (no stim circuits, no
Gurobi Env, no pymatching graph): they are pickled to or inherited by the workers.

What decoders read from a batch is described by ``ProblemView`` (the picklable part of a
``LossProblem``); ``shot_inputs(view, batch, shots)`` turns a batch and a shot selection into
``ShotInputs``: the problem's detection events, the heralded measurements per shot (CSR; the
measurement ids of the filtered and unfiltered circuit coincide, since filtering only removes
DETECTOR / OBSERVABLE_INCLUDE annotations), the true observable flip, and the masks of shots that
need no solve (``trivial``: no herald and an all-zero syndrome, whose prediction is 0), of shots
with a heralded measurement that no loss event can explain (``no_candidate``) and of the shots the
engine watchdog already killed (``hard_timeout``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from atomloss.loss.batch import ShotBatch

__all__ = [
    "DecodeResult",
    "DecoderSession",
    "Fallback",
    "MapFn",
    "PreparedDecoder",
    "ProblemView",
    "Selection",
    "ShotInputs",
    "Status",
    "selection_indices",
    "shot_inputs",
    "take_shot_bits",
]


class Status(IntEnum):
    """Per-shot decoder status (stored as uint8; mirrored by ``atomloss.results.schema``).

    One code per shot, by priority HARD_TIMEOUT > solver limits (TIMEOUT_*, WORK_LIMIT) >
    UNMATCHED > FLAG_NO_CANDIDATE > OK. TIMEOUT_INCUMBENT and WORK_LIMIT (with an incumbent) use
    the incumbent; TIMEOUT_NO_INCUMBENT, HARD_TIMEOUT and WORK_LIMIT without an incumbent use the
    naive-matching prediction. FLAG_NO_CANDIDATE: a heralded measurement had no candidate loss
    event, its constraint was dropped and the shot was solved. UNMATCHED (matching decoders): the
    syndrome has no perfect matching in the shot's graph (odd parity on a component without a
    boundary, e.g. a pure-loss circuit), so the prediction is 0. MILP fallbacks keep their
    timeout code even when the naive-matching fallback is unmatched. Matching decoders otherwise
    return OK.
    """

    OK = 0
    TIMEOUT_INCUMBENT = 1
    TIMEOUT_NO_INCUMBENT = 2
    WORK_LIMIT = 3
    FLAG_NO_CANDIDATE = 4
    HARD_TIMEOUT = 5
    UNMATCHED = 6


@dataclass(slots=True)
class DecodeResult:
    pred: np.ndarray  # bool [S] predicted flip of the problem's observable
    status: np.ndarray  # uint8 [S] Status
    seconds: float  # decoder wall time for the batch
    objective: np.ndarray | None = None  # f64 [S] MILP objective (nan: no solve, or fallback)


Selection = slice | np.ndarray | Sequence[int] | None
MapFn = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]  # e.g. Pool.imap; map


class DecoderSession(Protocol):
    def decode(
        self,
        batch: ShotBatch,
        shots: Selection = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> DecodeResult:
        """Decode the selected shots (result arrays follow the selection's length and order).

        ``hard_timeout``: positions into the selection that the engine watchdog already killed
        once (naive-matching fallback, Status.HARD_TIMEOUT, no solve). ``on_shot(k)``: called
        before the k-th selected shot's solve (MILP heartbeat; matching decoders with fast shots
        may ignore it).
        """
        ...

    def close(self) -> None: ...


class PreparedDecoder(Protocol):
    """Picklable prepared state, built once per (point, decoder) in the parent process.

    Implementations define ``kind`` as a read-only property returning a ``Literal`` (a plain
    ``ClassVar`` does not satisfy the protocol for pyright). A decoder that reads the true loss
    patterns of a batch (``ShotBatch.loss_patterns``) also defines ``needs_loss_patterns`` (True);
    the engine reads it with ``getattr(prepared, "needs_loss_patterns", False)`` and then samples
    with ``return_patterns=True``, which does not change the sampled bits.
    """

    @property
    def kind(self) -> Literal["milp", "matching"]:
        """Engine chunk-size policy: MILP tasks hold a few shots, matching tasks many."""
        ...

    def open(self) -> DecoderSession:
        """Called once inside a worker process."""
        ...


class Fallback(Protocol):
    """Prediction used for shots without a usable MILP solution (naive matching)."""

    def predict(self, det: np.ndarray) -> np.ndarray:
        """bool [S] predictions from bool [S, D] detection events of the problem."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class ProblemView:
    """What a decoder reads from a ``ShotBatch`` (picklable part of a ``LossProblem``)."""

    det_columns: np.ndarray  # int64 [D]: batch detector rows of the problem's detectors
    obs_index: int  # batch observable row this decoder predicts
    num_batch_detectors: int  # detectors of the unfiltered circuit (batch rows)
    num_measurements: int  # measurements (identical in the filtered and unfiltered circuit)
    has_candidate: np.ndarray  # bool [M]: measurement m has at least one candidate loss event

    @property
    def num_detectors(self) -> int:
        return len(self.det_columns)


@dataclass(frozen=True, slots=True, eq=False)
class ShotInputs:
    """Decoder inputs for a selection of shots of one batch (see ``shot_inputs``)."""

    shots: np.ndarray  # int64 [S']: batch shot indices of the selection
    det: np.ndarray  # bool [S', D]: detection events of the problem's detectors
    obs: np.ndarray  # bool [S']: true flip of the problem's observable
    herald_ptr: np.ndarray  # int64 [S' + 1]
    herald_ids: np.ndarray  # int32: heralded measurements of shot k (ascending)
    herald_candidate: np.ndarray  # bool, aligned with herald_ids: has a candidate loss event
    trivial: np.ndarray  # bool [S']: no herald and an all-zero syndrome -> predict 0, no solve
    no_candidate: np.ndarray  # bool [S']: some heralded measurement has no candidate event
    hard_timeout: np.ndarray  # bool [S']: killed by the engine watchdog before

    def __len__(self) -> int:
        return len(self.shots)

    def heralds(self, k: int, *, candidates_only: bool = False) -> np.ndarray:
        """int32 heralded measurement ids of the k-th selected shot (ascending)."""
        lo, hi = int(self.herald_ptr[k]), int(self.herald_ptr[k + 1])
        ids = self.herald_ids[lo:hi]
        return ids[self.herald_candidate[lo:hi]] if candidates_only else ids


def selection_indices(shots: Selection, num_shots: int) -> np.ndarray:
    """int64 batch indices of a selection: None (all), a slice, or integer indices."""
    if shots is None:
        return np.arange(num_shots, dtype=np.int64)
    if isinstance(shots, slice):
        return np.arange(num_shots, dtype=np.int64)[shots]
    idx = np.asarray(shots)
    if idx.size == 0:
        return np.zeros(0, dtype=np.int64)
    if idx.ndim != 1 or idx.dtype.kind not in "iu":
        raise TypeError(f"shot selection must be a slice or a 1-D integer array, got {idx.dtype}")
    idx = idx.astype(np.int64, copy=False)
    if int(idx.min()) < 0 or int(idx.max()) >= num_shots:
        raise IndexError(f"shot indices must lie in [0, {num_shots})")
    return idx


def take_shot_bits(packed: np.ndarray, shots: np.ndarray) -> np.ndarray:
    """bool [len(shots), rows] bits of the selected shots of a shot-packed uint8 [rows, bytes]."""
    n = len(shots)
    if n == 0:
        return np.zeros((0, packed.shape[0]), dtype=np.bool_)
    first, last = int(shots[0]), int(shots[-1])
    if last - first == n - 1 and (n == 1 or bool(np.all(np.diff(shots) == 1))):
        lo = first >> 3
        bits = np.unpackbits(
            packed[:, lo : (last >> 3) + 1], axis=1, count=last - 8 * lo + 1, bitorder="little"
        )
        return np.ascontiguousarray(bits[:, first - 8 * lo :].T, dtype=np.bool_)
    gathered = packed[:, shots >> 3] >> (shots & 7).astype(np.uint8)
    return np.ascontiguousarray((gathered & 1).T, dtype=np.bool_)


def shot_inputs(
    view: ProblemView,
    batch: ShotBatch,
    shots: Selection = None,
    *,
    hard_timeout: Sequence[int] = (),
) -> ShotInputs:
    """Decoder inputs for ``shots`` of ``batch`` (see the module docstring)."""
    if batch.num_detectors != view.num_batch_detectors:
        raise ValueError(
            f"batch has {batch.num_detectors} detectors, the problem's circuit "
            f"{view.num_batch_detectors}"
        )
    if batch.num_measurements != view.num_measurements:
        raise ValueError(
            f"batch has {batch.num_measurements} heralds, the circuit {view.num_measurements} "
            "measurements"
        )
    if not 0 <= view.obs_index < batch.num_observables:
        raise ValueError(f"observable {view.obs_index} not in a batch of {batch.num_observables}")
    idx = selection_indices(shots, batch.num_shots)
    n = len(idx)
    det = take_shot_bits(batch.det[view.det_columns], idx)
    obs = take_shot_bits(batch.obs[view.obs_index : view.obs_index + 1], idx)[:, 0]
    rows, ids = np.nonzero(take_shot_bits(batch.herald, idx))
    herald_ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=n), out=herald_ptr[1:])
    candidate = view.has_candidate[ids]
    no_candidate = np.bincount(rows[~candidate], minlength=n) > 0
    killed = np.zeros(n, dtype=np.bool_)
    if len(hard_timeout):
        pos = np.asarray(hard_timeout, dtype=np.int64)
        if int(pos.min()) < 0 or int(pos.max()) >= n:
            raise IndexError(f"hard_timeout positions must lie in [0, {n})")
        killed[pos] = True
    return ShotInputs(
        shots=idx,
        det=det,
        obs=obs,
        herald_ptr=herald_ptr,
        herald_ids=ids.astype(np.int32),
        herald_candidate=candidate,
        trivial=(np.diff(herald_ptr) == 0) & ~det.any(axis=1),
        no_candidate=no_candidate,
        hard_timeout=killed,
    )
