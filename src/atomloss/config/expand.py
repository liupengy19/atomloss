"""Sweep expansion: a config's (d, p) grid as Points with absolute noise rates."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from atomloss.circuits.spec import NoiseRates


@dataclass(frozen=True, slots=True)
class Point:
    """One sweep point. ``p_index`` is the position of ``p`` in ``[sweep].p``."""

    d: int
    p: float
    p_index: int
    noise: NoiseRates  # absolute rates: [noise] multipliers * p


def expand_points(
    distances: Sequence[int], ps: Sequence[float], multipliers: NoiseRates
) -> tuple[Point, ...]:
    """distances x p in listed order (distance-major)."""
    return tuple(
        Point(d, p, i, NoiseRates.scaled(multipliers, p))
        for d in distances
        for i, p in enumerate(ps)
    )
