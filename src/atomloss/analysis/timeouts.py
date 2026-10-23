"""Bounds on the logical error rate from shots whose decoding timed out.

A shot that hit a solver time / work limit or the hard timeout was decoded with the incumbent or
the naive-matching fallback, not a proven optimum. If each of those ``T`` shots could have gone
either way, the error count lies in ``[max(0, E − T), min(N, E + T)]``
(:func:`atomloss.results.stats.timeout_bounds`); the per-round bounds follow by the monotone
per-round transformation. Shots without a perfect matching (``unmatched``, predicted 0) are
reported but not counted as timeouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from atomloss.analysis.per_round import per_round_ci, per_round_rate

if TYPE_CHECKING:
    from atomloss.analysis.dataset import Dataset, Record

__all__ = ["TimeoutBounds", "timeout_bounds", "timeouts"]


@dataclass(frozen=True, slots=True, eq=False)
class TimeoutBounds:
    """Timeout counts and LER bounds of one record."""

    record: Record
    timeouts: int  # solver + hard
    lo: float  # bounds of the whole-circuit rate
    hi: float
    eps: float  # per-round rate and its bounds
    eps_lo: float
    eps_hi: float

    @property
    def fraction(self) -> float:
        return self.timeouts / self.record.N

    def row(self) -> dict[str, Any]:
        r = self.record
        return {
            "file": r.file,
            "decoder": r.decoder,
            "d": r.d,
            "p": r.p,
            "N": r.N,
            "E": r.E,
            "timeouts": self.timeouts,
            "solver_timeouts": r.solver_timeouts,
            "hard_timeouts": r.hard_timeouts,
            "flag_no_candidate": r.flag_no_candidate,
            "unmatched": r.unmatched,
            "fraction": self.fraction,
            "ler": r.ler,
            "ler_lo": self.lo,
            "ler_hi": self.hi,
            "eps": self.eps,
            "eps_lo": self.eps_lo,
            "eps_hi": self.eps_hi,
        }


def timeout_bounds(record: Record) -> TimeoutBounds:
    t = record.solver_timeouts + record.hard_timeouts
    n = record.N
    lo, hi = max(0, record.E - t) / n, min(n, record.E + t) / n
    eps_lo, eps_hi = per_round_ci(lo, hi, record.rounds)
    return TimeoutBounds(
        record=record,
        timeouts=t,
        lo=lo,
        hi=hi,
        eps=float(per_round_rate(record.ler, record.rounds)),
        eps_lo=float(eps_lo),
        eps_hi=float(eps_hi),
    )


def timeouts(ds: Dataset, *, only_nonzero: bool = False) -> list[TimeoutBounds]:
    """:func:`timeout_bounds` of every record (``only_nonzero``: records with timeouts or
    flagged measurements without a candidate only)."""
    return [
        timeout_bounds(r)
        for r in ds
        if not only_nonzero or r.solver_timeouts or r.hard_timeouts or r.flag_no_candidate
    ]
