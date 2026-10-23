"""Per-round logical error rates.

A memory experiment of ``R`` rounds whose rounds fail independently with probability ``ε`` has
whole-circuit logical error rate ``P = (1 − (1 − 2ε)^R)/2``; inverting,

    ε = (1 − (1 − 2P')^(1/R)) / 2,    P' = min(P, 1 − P)  (fold).

Folding maps finite-sample rates above 1/2 back into the domain (``ε`` is defined only for
``P ≤ 1/2``); without it such rates give nan. ``R`` is the point's actual round count
(``rounds_per_distance · d``; ``d`` for TELEPORTATION).

Errors: the delta method ``σ_ε = (1/R)(1 − 2P')^(1/R − 1) σ_P``, which diverges as ``P' → 1/2``
(``R > 1``), and a confidence interval obtained by mapping the endpoints of the Wilson interval of
``P`` through the (monotone) transformation, which stays valid there. All functions are vectorised.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from atomloss.analysis.dataset import Record

__all__ = [
    "PerRound",
    "fold",
    "ler_from_per_round",
    "per_round",
    "per_round_ci",
    "per_round_derivative",
    "per_round_rate",
    "per_round_se",
]


def fold(ler: ArrayLike) -> np.ndarray:
    """``P' = min(P, 1 − P)``."""
    p = np.asarray(ler, dtype=np.float64)
    return np.minimum(p, 1.0 - p)


def per_round_rate(ler: ArrayLike, rounds: ArrayLike, *, folded: bool = True) -> np.ndarray:
    """``ε = (1 − (1 − 2P')^(1/R))/2`` (``folded=False``: ``P`` as given, nan above 1/2)."""
    p = fold(ler) if folded else np.asarray(ler, dtype=np.float64)
    r = np.asarray(rounds, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # -expm1(log1p(-2P)/R)/2 is exact for small P (no cancellation in 1 - (...)).
        return -0.5 * np.expm1(np.log1p(-2.0 * p) / r)


def ler_from_per_round(eps: ArrayLike, rounds: ArrayLike) -> np.ndarray:
    """Inverse of :func:`per_round_rate`: ``P = (1 − (1 − 2ε)^R)/2``."""
    e = np.asarray(eps, dtype=np.float64)
    r = np.asarray(rounds, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -0.5 * np.expm1(r * np.log1p(-2.0 * e))


def per_round_derivative(ler: ArrayLike, rounds: ArrayLike, *, folded: bool = True) -> np.ndarray:
    """``|dε/dP| = (1/R)(1 − 2P')^(1/R − 1)``; inf at ``P' = 1/2`` for ``R > 1``, 1 for ``R = 1``."""
    p = fold(ler) if folded else np.asarray(ler, dtype=np.float64)
    r = np.asarray(rounds, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        deriv = np.exp((1.0 / r - 1.0) * np.log1p(-2.0 * p)) / r
    return np.where(r == 1.0, np.where(p <= 0.5, 1.0, np.nan), deriv)


def per_round_se(
    ler: ArrayLike, se: ArrayLike, rounds: ArrayLike, *, folded: bool = True
) -> np.ndarray:
    """Delta-method standard error ``|dε/dP| σ_P`` (0 where ``σ_P = 0``)."""
    s = np.asarray(se, dtype=np.float64)
    deriv = per_round_derivative(ler, rounds, folded=folded)
    with np.errstate(invalid="ignore"):
        return np.where(s == 0.0, 0.0, deriv * s)


def per_round_ci(
    lo: ArrayLike, hi: ArrayLike, rounds: ArrayLike, *, folded: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Interval of ``ε`` from an interval ``[lo, hi]`` of ``P``.

    Folded, ``P' = min(P, 1 − P)`` maps the interval to ``[lo, hi]`` (below 1/2), ``[1 − hi,
    1 − lo]`` (above) or ``[min(lo, 1 − hi), 1/2]`` (straddling 1/2); ``ε`` is increasing on
    ``[0, 1/2]``.
    """
    a = np.asarray(lo, dtype=np.float64)
    b = np.asarray(hi, dtype=np.float64)
    if folded:
        below, above = b <= 0.5, a >= 0.5
        a, b = (
            np.where(below, a, np.where(above, 1.0 - b, np.minimum(a, 1.0 - b))),
            np.where(below, b, np.where(above, 1.0 - a, 0.5)),
        )
    return (
        per_round_rate(a, rounds, folded=False),
        per_round_rate(b, rounds, folded=False),
    )


@dataclass(frozen=True, slots=True, eq=False)
class PerRound:
    """Per-round rates of a sequence of points (arrays aligned with the input)."""

    eps: np.ndarray  # ε
    se: np.ndarray  # delta-method σ_ε
    lo: np.ndarray  # ε at the Wilson interval endpoints
    hi: np.ndarray

    @classmethod
    def from_arrays(
        cls,
        ler: ArrayLike,
        se: ArrayLike,
        lo: ArrayLike,
        hi: ArrayLike,
        rounds: ArrayLike,
        *,
        folded: bool = True,
    ) -> PerRound:
        ci_lo, ci_hi = per_round_ci(lo, hi, rounds, folded=folded)
        return cls(
            eps=per_round_rate(ler, rounds, folded=folded),
            se=per_round_se(ler, se, rounds, folded=folded),
            lo=ci_lo,
            hi=ci_hi,
        )


def per_round(records: Record | Sequence[Record], *, folded: bool = True) -> PerRound:
    """:class:`PerRound` of records (a :class:`~atomloss.analysis.dataset.Dataset`, a list or one
    record), each with its own ``rounds``."""
    from atomloss.analysis.dataset import Record

    if isinstance(records, Record):
        records = [records]
    ler = np.array([r.ler for r in records], dtype=np.float64)
    se = np.array([r.se for r in records], dtype=np.float64)
    lo = np.array([r.ci_lo for r in records], dtype=np.float64)
    hi = np.array([r.ci_hi for r in records], dtype=np.float64)
    rounds = np.array([r.rounds for r in records], dtype=np.float64)
    return PerRound.from_arrays(ler, se, lo, hi, rounds, folded=folded)
