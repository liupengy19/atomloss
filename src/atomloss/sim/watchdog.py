"""Worker heartbeats in shared memory and the watchdog's timeout rule.

Each worker owns one slot of an anonymous shared mapping (created before the first fork, so every
worker and every respawn inherits it). The worker writes the sequence number of its task, the index
of the decoder it runs and the position of the shot being solved (``on_shot``), each time with the
``time.monotonic()`` of the update; the scheduler reads the slots without locks. A field is one
aligned 8-byte store, and the worker stores the time before the position, so a racing read can only
see a shot paired with its own or a newer start time: the watchdog never kills early. When a task
ends the worker marks its slot ``FINISHED`` (keeping the sequence number) before it sends the
result, so a task whose result is on its way is never mistaken for one not yet picked up.

Watchdog rule: a MILP shot (position >= 0 of a ``milp`` decoder) may run for its decoder's limit
(``effective_hard_timeout`` plus a grace that lets the in-process Gurobi deadline fire first);
anything else (sampling, opening sessions, matching decoders) gets the generous task limit,
measured from the last heartbeat (a matching decoder with slow shots, such as Envelope-BP, reports
``on_shot`` too, so the limit applies per shot).
"""

from __future__ import annotations

import mmap
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np

__all__ = ["FINISHED", "Beat", "Heartbeats", "Overdue", "overdue"]

FINISHED: Final = -2  # label of a slot whose task has ended (result or error being sent)
_INTS = 3  # seq, label, pos
_SLOT_BYTES = 8 * (_INTS + 1)


@dataclass(frozen=True, slots=True)
class Beat:
    seq: int  # task sequence number (-1: idle)
    label: int  # index into the task's labels (-1: sampling / setup, FINISHED: task ended)
    pos: int  # selection position of the shot being solved (-1: none yet)
    t0: float  # time.monotonic() of the last update


class Heartbeats:
    """Fixed number of heartbeat slots in anonymous ``MAP_SHARED`` memory."""

    def __init__(self, slots: int) -> None:
        if slots < 1:
            raise ValueError(f"need at least one slot, got {slots}")
        self.slots = slots
        self._mm = mmap.mmap(-1, slots * _SLOT_BYTES)
        self._ints = np.frombuffer(self._mm, dtype=np.int64, count=slots * _INTS).reshape(
            slots, _INTS
        )
        self._t0 = np.frombuffer(self._mm, dtype=np.float64, count=slots, offset=slots * 8 * _INTS)
        for slot in range(slots):
            self.reset(slot)

    # -- worker side ---------------------------------------------------------------------------

    def start(self, slot: int, seq: int) -> None:
        """A new task begins (setup and sampling phase)."""
        ints = self._ints[slot]
        ints[1] = -1
        ints[2] = -1
        self._t0[slot] = time.monotonic()
        ints[0] = seq

    def phase(self, slot: int, label: int) -> None:
        """Decoder ``label`` (index into the task's labels) starts."""
        self._t0[slot] = time.monotonic()
        self._ints[slot, 2] = -1
        self._ints[slot, 1] = label

    def shot(self, slot: int, pos: int) -> None:
        """The decoder starts solving the shot at selection position ``pos``."""
        self._t0[slot] = time.monotonic()
        self._ints[slot, 2] = pos

    def finish(self, slot: int) -> None:
        """The task ended; its result (or error) is about to be sent."""
        self._t0[slot] = time.monotonic()
        self._ints[slot, 2] = -1
        self._ints[slot, 1] = FINISHED

    def reset(self, slot: int) -> None:
        self._ints[slot] = (-1, -1, -1)
        self._t0[slot] = time.monotonic()

    # -- scheduler side ------------------------------------------------------------------------

    def read(self, slot: int) -> Beat:
        seq, label, pos = (int(v) for v in self._ints[slot])
        return Beat(seq, label, pos, float(self._t0[slot]))


@dataclass(frozen=True, slots=True)
class Overdue:
    """A worker the watchdog must kill. ``label``/``pos`` are set for a MILP shot timeout."""

    elapsed: float
    limit: float
    label: str | None = None
    pos: int = -1

    @property
    def shot_timeout(self) -> bool:
        return self.label is not None


def overdue(
    beat: Beat,
    seq: int,
    labels: Sequence[str],
    shot_limits: Mapping[str, float],
    task_limit: float,
    since: float,
    now: float,
) -> Overdue | None:
    """Watchdog decision for a worker running task ``seq`` (dispatched at ``since``).

    ``shot_limits`` holds the per-shot limit of every MILP decoder label; other labels and phases
    use ``task_limit`` measured from the last heartbeat (or the dispatch while the worker has not
    picked the task up yet). A finished task is never overdue: its result is in the pipe, and a
    worker that dies before sending it is reported by its sentinel.
    """
    if beat.seq == seq and beat.label == FINISHED:
        return None
    if beat.seq != seq:
        elapsed = now - since
        return Overdue(elapsed, task_limit) if elapsed > task_limit else None
    label = labels[beat.label] if 0 <= beat.label < len(labels) else None
    if label is not None and beat.pos >= 0 and label in shot_limits:
        limit = shot_limits[label]
        elapsed = now - beat.t0
        return Overdue(elapsed, limit, label, beat.pos) if elapsed > limit else None
    elapsed = now - beat.t0
    return Overdue(elapsed, task_limit) if elapsed > task_limit else None
