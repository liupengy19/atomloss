"""Messages between the scheduler and its workers, and the decoder protocol the engine relies on.

The protocol mirrors ``atomloss.decoders`` without importing it, so the engine can be driven by
any object with the same shape (tests use fake decoders).

A task is one RNG block of one loop of one point, or a pattern-aligned part of it: patterns
``[lo, hi)`` of the block with all ``m`` replicas each. Its shots, in *selection order*, are
``j * n_block + i`` for ``j in range(m)`` and ``i in range(lo, hi)`` (replica-major, like
``ShotBatch``); positions in that order are what ``hard_timeout`` and ``on_shot`` refer to.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from atomloss.circuits.bundle import CircuitBundle
    from atomloss.config import PatternSpec
    from atomloss.loss.batch import ShotBatch

__all__ = [
    "HARD_TIMEOUT",
    "DecodeResultLike",
    "DecoderKind",
    "LabelResult",
    "PointContext",
    "PreparedLike",
    "SessionLike",
    "Task",
    "TaskResult",
    "selection",
]

type DecoderKind = Literal["milp", "matching"]

# atomloss.decoders.base.Status.HARD_TIMEOUT (the engine must not import the decoders package).
HARD_TIMEOUT: Final = 5


class DecodeResultLike(Protocol):
    @property
    def pred(self) -> np.ndarray: ...
    @property
    def status(self) -> np.ndarray: ...
    @property
    def seconds(self) -> float: ...


class SessionLike(Protocol):
    """``atomloss.decoders.base.DecoderSession``."""

    def decode(
        self,
        batch: ShotBatch,
        shots: slice | np.ndarray | None = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> DecodeResultLike: ...

    def close(self) -> None: ...


class PreparedLike(Protocol):
    """``atomloss.decoders.base.PreparedDecoder``: built in the parent, opened in a worker.

    Optional: a ``needs_loss_patterns`` attribute (read with ``getattr(prepared,
    "needs_loss_patterns", False)``); when one decoder of a point sets it, the workers sample that
    point's blocks with the true loss patterns (``ShotBatch.loss_patterns``).
    """

    @property
    def kind(self) -> DecoderKind: ...

    def open(self) -> SessionLike: ...


@dataclass(frozen=True, slots=True)
class PointContext:
    """Everything a worker needs for one point; inherited by fork (never pickled for a run)."""

    pid: int
    d: int
    p: float
    p_index: int
    bundle: CircuitBundle
    seed: int  # sampling.seed
    m: int  # shots per pattern
    patterns: PatternSpec
    herald_flip: float
    pauli_free: bool
    decoders: Mapping[str, PreparedLike]
    obs_index: Mapping[str, int]  # row of ShotBatch.obs each decoder predicts
    kinds: Mapping[str, DecoderKind]
    syndromes: Path | None = None  # directory of the per-block syndrome files (save_syndromes)
    loss_patterns: bool = False  # sample with return_patterns=True (a decoder reads them)


@dataclass(frozen=True, slots=True)
class Task:
    """Decode patterns ``[lo, hi)`` of block ``block`` (``n_block`` patterns) with ``labels``."""

    seq: int  # unique per dispatch (a retried task gets a new one)
    pid: int
    loop: int
    block: int
    n_block: int
    lo: int
    hi: int
    labels: tuple[str, ...]
    hard_timeout: tuple[tuple[str, tuple[int, ...]], ...] = ()  # label -> positions to skip
    want_obs: bool = False  # return the observable bits (per-shot output)

    @property
    def patterns(self) -> int:
        return self.hi - self.lo

    def hard_timeouts(self, label: str) -> tuple[int, ...]:
        return dict(self.hard_timeout).get(label, ())


@dataclass(slots=True)
class LabelResult:
    """One decoder's output on a task, in selection order."""

    fail: bytes  # packed (little-endian bits) pred != obs
    status: np.ndarray  # uint8 [shots] decoder status
    seconds: float  # decoder wall time


@dataclass(slots=True)
class TaskResult:
    seq: int
    sample_seconds: float  # 0 when the block came from the worker's cache
    busy_seconds: float
    decoders: dict[str, LabelResult] = field(default_factory=dict)
    obs: bytes | None = None  # packed observable rows [O, ceil(shots/8)] when requested
    extra: dict[str, Any] = field(default_factory=dict)


def selection(n_block: int, m: int, lo: int, hi: int) -> slice | np.ndarray | None:
    """Shot selection of patterns ``[lo, hi)`` of a block: None (whole block), a slice (m == 1) or
    an int64 index array in selection order."""
    if not 0 <= lo < hi <= n_block:
        raise ValueError(f"invalid pattern range [{lo}, {hi}) of a block of {n_block}")
    if lo == 0 and hi == n_block:
        return None
    if m == 1:
        return slice(lo, hi)
    return (np.arange(m, dtype=np.int64)[:, None] * n_block + np.arange(lo, hi)).reshape(-1)
