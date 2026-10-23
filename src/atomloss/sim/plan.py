"""Loop plan and stopping rule of a point, and the ``--points`` selection.

Loop ``k`` of a point decodes ``P_k = ceil(loop_shots(k) / m)`` loss patterns (``m`` =
``shots_per_pattern``), truncated so that the point never exceeds ``max_shots``; the loop is split
into RNG blocks of ``block_patterns`` patterns. Loop sizes depend only on ``k`` and ``[stopping]``,
never on the data, so they are part of the sample layout.

Stopping is decided per decoder at loop boundaries only: a decoder stops once it has ``min_errors``
errors after at least ``min_loops`` loops, or when a guard (``max_shots``, ``max_seconds``) fires.
A stopped decoder is inactive from the next loop on; the point is finished when all are.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from atomloss.config import Point, StoppingSpec

__all__ = [
    "DecoderStatus",
    "LoopPlan",
    "LoopSchedule",
    "PointSelection",
    "combine_status",
    "decide",
    "loop_shots",
    "shots_until",
]

type DecoderStatus = Literal["done", "max_shots", "max_time"]

# Precedence when several statuses combine into one (worst first).
_PRECEDENCE: Final = ("running", "failed", "max_time", "max_shots", "done")


def loop_shots(k: int, stopping: StoppingSpec) -> int:
    """Requested shots of loop ``k``: ``first_loop_shots``, then ``min(int(prev * growth),
    max_loop_shots)`` (loop 0 is not capped). The caller truncates to ``max_shots``."""
    if k < 0:
        raise ValueError(f"loop index must be >= 0, got {k}")
    n = stopping.first_loop_shots
    for _ in range(k):
        n = min(int(n * stopping.growth), stopping.max_loop_shots)
    return n


def shots_until(target: float, stopping: StoppingSpec, m: int) -> int:
    """Total shots of the loops a decoder runs until it has at least ``target`` shots and
    ``min_loops`` loops, with the loop sizes of :class:`LoopSchedule` (whole patterns, truncated at
    ``max_shots``). Closed form for the constant loops after the growth phase, so cheap for any
    ``target`` (used by cost estimates: ``target = min_errors / LER``)."""
    if m < 1:
        raise ValueError(f"need m >= 1, got {m}")
    cap = stopping.max_shots // m * m
    target = min(target, cap)
    total, loops, n = 0, 0, stopping.first_loop_shots
    while True:
        size = -(-n // m) * m
        total += size
        loops += 1
        if total >= cap:
            return cap
        if total >= target and loops >= stopping.min_loops:
            return total
        following = min(int(n * stopping.growth), stopping.max_loop_shots)
        if following == n:  # constant loops from here on
            more = max(stopping.min_loops - loops, math.ceil((target - total) / size), 0)
            return min(total + more * size, cap)
        n = following


@dataclass(frozen=True, slots=True)
class LoopPlan:
    """Patterns of loop ``loop``: ``[0, patterns)`` in blocks of ``block_patterns``."""

    loop: int
    patterns: int
    m: int
    block_patterns: int
    shots_before: int  # shots of loops 0 .. loop-1

    @property
    def shots(self) -> int:
        return self.patterns * self.m

    @property
    def num_blocks(self) -> int:
        return -(-self.patterns // self.block_patterns)

    def block_start(self, block: int) -> int:
        """Loop-wide index of the first pattern of ``block``."""
        return block * self.block_patterns

    def block_size(self, block: int) -> int:
        if not 0 <= block < self.num_blocks:
            raise IndexError(f"loop {self.loop} has {self.num_blocks} blocks, not {block}")
        return min(self.block_patterns, self.patterns - block * self.block_patterns)

    def block_sizes(self) -> tuple[int, ...]:
        return tuple(self.block_size(b) for b in range(self.num_blocks))


class LoopSchedule:
    """Loop plans of one point (cached; plan ``k`` needs the sizes of loops ``0 .. k-1``)."""

    def __init__(self, stopping: StoppingSpec, m: int, block_patterns: int) -> None:
        if m < 1 or block_patterns < 1:
            raise ValueError(f"need m >= 1 and block_patterns >= 1, got {m}, {block_patterns}")
        if stopping.max_shots < m:
            raise ValueError(
                f"stopping.max_shots={stopping.max_shots} is smaller than one pattern "
                f"(shots_per_pattern={m})"
            )
        self.stopping = stopping
        self.m = m
        self.block_patterns = block_patterns
        self._plans: list[LoopPlan | None] = []

    def plan(self, k: int) -> LoopPlan | None:
        """Plan of loop ``k``; None when ``max_shots`` leaves no room for another pattern."""
        while len(self._plans) <= k:
            j = len(self._plans)
            prev = self._plans[-1] if self._plans else None
            if j and prev is None:
                self._plans.append(None)
                continue
            before = 0 if prev is None else prev.shots_before + prev.shots
            room = (self.stopping.max_shots - before) // self.m
            patterns = min(-(-loop_shots(j, self.stopping) // self.m), room)
            plan = None
            if patterns > 0:
                plan = LoopPlan(j, patterns, self.m, self.block_patterns, before)
            self._plans.append(plan)
        return self._plans[k]


def decide(
    errors: int,
    loops_done: int,
    shots_done: int,
    elapsed: float,
    stopping: StoppingSpec,
    m: int,
) -> DecoderStatus | None:
    """Stopping decision of one decoder at a loop boundary (None = continue).

    ``errors`` / ``shots_done`` are the decoder's totals after ``loops_done`` loops, ``elapsed`` the
    point's wall time. The guards win over ``min_loops``: when no further pattern fits into
    ``max_shots`` or ``max_seconds`` has passed, the decoder stops (as ``done`` if it already has
    ``min_errors`` errors).
    """
    enough = errors >= stopping.min_errors
    if enough and loops_done >= stopping.min_loops:
        return "done"
    if stopping.max_shots - shots_done < m:
        return "done" if enough else "max_shots"
    if stopping.max_seconds and elapsed >= stopping.max_seconds:
        return "done" if enough else "max_time"
    return None


def combine_status(statuses: Iterable[str]) -> str:
    """One status for a set of statuses: running > failed > max_time > max_shots > done.

    ``done`` for an empty set.
    """
    found = set(statuses)
    unknown = found.difference(_PRECEDENCE)
    if unknown:
        raise ValueError(f"unknown status {sorted(unknown)}")
    return next((s for s in _PRECEDENCE if s in found), "done")


@dataclass(frozen=True, slots=True)
class PointSelection:
    """A subset of a config's points (``atomloss run --points d=5,7 p=0:2``); None = all."""

    distances: frozenset[int] | None = None
    p_indices: frozenset[int] | None = None

    @classmethod
    def parse(cls, tokens: Sequence[str], ps: Sequence[float]) -> PointSelection:
        """Parse ``d=5``, ``d=5,7``, ``p=1``, ``p=0,3``, ``p=0:2`` (index slice, half-open like
        Python), ``p=2:`` and ``p=0.01`` (a value of ``[sweep].p``). Raises ``ValueError``.
        """
        distances: set[int] | None = None
        indices: set[int] | None = None
        for token in tokens:
            key, sep, value = token.partition("=")
            key = key.strip()
            if not sep or key not in ("d", "p") or not value.strip():
                raise ValueError(f"invalid point selector {token!r}: expected d=... or p=...")
            for item in value.split(","):
                item = item.strip()
                if key == "d":
                    distances = (distances or set()) | {_parse_int(item, token)}
                else:
                    indices = (indices or set()) | _parse_p(item, ps, token)
        return cls(
            None if distances is None else frozenset(distances),
            None if indices is None else frozenset(indices),
        )

    def select(self, points: Iterable[Point]) -> tuple[Point, ...]:
        return tuple(
            pt
            for pt in points
            if (self.distances is None or pt.d in self.distances)
            and (self.p_indices is None or pt.p_index in self.p_indices)
        )


def _parse_int(text: str, token: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ValueError(f"invalid point selector {token!r}: {text!r} is not an integer") from None


def _parse_p(item: str, ps: Sequence[float], token: str) -> set[int]:
    n = len(ps)
    if ":" in item:
        lo, _, hi = item.partition(":")
        start = _parse_int(lo, token) if lo.strip() else 0
        stop = _parse_int(hi, token) if hi.strip() else n
        return set(range(n)[start:stop])
    if any(c in item for c in ".eE"):
        try:
            value = float(item)
        except ValueError:
            raise ValueError(f"invalid point selector {token!r}: bad p value {item!r}") from None
        hits = {i for i, p in enumerate(ps) if math.isclose(p, value, rel_tol=1e-9, abs_tol=0.0)}
        if not hits:
            raise ValueError(f"p={item} is not in the sweep {list(ps)}")
        return hits
    index = _parse_int(item, token)
    if not -n <= index < n:
        raise ValueError(f"p index {index} out of range for {n} sweep values")
    return {index % n}
