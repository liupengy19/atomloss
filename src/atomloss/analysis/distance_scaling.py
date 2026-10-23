"""Distance scaling: ``ln ε = α + β d`` at fixed ``p``, and the suppression factor ``Λ``.

``Λ = ε_d / ε_{d+2} = exp(−2β)`` with ``SE(Λ) = 2 Λ SE(β)`` and the interval
``exp(−2(β ± z SE(β)))``. ``"wls"`` weights ``ln ε`` by the delta-method ``σ_ε/ε`` on points with
at least ``min_errors`` errors (default 10); ``"glm"`` is the binomial GLM of
:func:`atomloss.analysis.fits.per_round_glm` in ``x = d`` (default ``min_errors = 0``). The
covariance is scaled by ``max(1, χ²/dof)``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from atomloss.analysis.fits import LinearFit, dispersion, per_round_glm, weighted_linear_fit
from atomloss.analysis.per_round import per_round_rate, per_round_se
from atomloss.results.stats import Z95

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from atomloss.analysis.dataset import Dataset

__all__ = ["DEFAULT_BY", "DistanceScaling", "distance_scaling", "fit_distance_scaling"]

DEFAULT_BY: Final = ("series", "p")
Method = Literal["wls", "glm"]


def fit_distance_scaling(
    d: ArrayLike,
    ler: ArrayLike,
    se: ArrayLike,
    rounds: ArrayLike,
    *,
    method: Method = "wls",
    errors: ArrayLike | None = None,
    shots: ArrayLike | None = None,
    var: ArrayLike | None = None,
    folded: bool = True,
) -> LinearFit:
    """Fit ``ln ε = intercept + slope · d`` to the given points (no filtering)."""
    x = np.asarray(d, dtype=np.float64)
    if method == "wls":
        eps = per_round_rate(ler, rounds, folded=folded)
        sigma = per_round_se(ler, se, rounds, folded=folded)
        with np.errstate(divide="ignore", invalid="ignore"):
            return weighted_linear_fit(x, np.log(eps), sigma / eps)
    if method == "glm":
        if errors is None or shots is None:
            raise ValueError("method 'glm' needs errors and shots")
        return per_round_glm(x, errors, shots, rounds, phi=dispersion(errors, shots, var))
    raise ValueError(f"unknown method {method!r}; expected 'wls' or 'glm'")


@dataclass(frozen=True, slots=True, eq=False)
class DistanceScaling:
    """Distance-scaling fit of one group (``fit`` is None when it was not possible)."""

    key: Mapping[str, Any]
    info: Mapping[str, Any]
    p: float | None  # the group's p, if unique
    method: str
    fit: LinearFit | None
    distances: tuple[int, ...]  # distances used
    points: int
    excluded: int
    note: str = ""

    @property
    def beta(self) -> float:
        """Slope of ``ln ε`` per unit of distance."""
        return self.fit.slope if self.fit is not None else math.nan

    @property
    def beta_se(self) -> float:
        return self.fit.slope_se if self.fit is not None else math.nan

    @property
    def lam(self) -> float:
        """``Λ = exp(−2β)``."""
        return math.exp(-2.0 * self.beta)

    @property
    def lam_se(self) -> float:
        return 2.0 * self.lam * self.beta_se

    def lam_ci(self, z: float = Z95) -> tuple[float, float]:
        b, s = self.beta, self.beta_se
        return (math.exp(-2.0 * (b + z * s)), math.exp(-2.0 * (b - z * s)))

    def row(self) -> dict[str, Any]:
        f = self.fit
        lo, hi = self.lam_ci()
        return {
            **self.key,
            **self.info,
            "p": self.p,
            "distances": self.distances,
            "lam": self.lam,
            "lam_se": self.lam_se,
            "lam_lo": lo,
            "lam_hi": hi,
            "beta": self.beta,
            "beta_se": self.beta_se,
            "intercept": f.intercept if f else math.nan,
            "chi2": f.chi2 if f else math.nan,
            "dof": f.dof if f else None,
            "points": self.points,
            "excluded": self.excluded,
            "method": self.method,
            "note": self.note,
        }


def distance_scaling(
    ds: Dataset,
    by: Sequence[str] = DEFAULT_BY,
    *,
    method: Method = "wls",
    min_errors: int | None = None,
    folded: bool = True,
) -> list[DistanceScaling]:
    """Distance-scaling fit of every group of ``ds`` (default: per series and ``p``)."""
    if method not in ("wls", "glm"):
        raise ValueError(f"unknown method {method!r}; expected 'wls' or 'glm'")
    threshold = (10 if method == "wls" else 0) if min_errors is None else min_errors
    out: list[DistanceScaling] = []
    for group in ds.groups(by):
        p, d, ler, se, rounds, e, n, var = group.data.arrays(
            "p", "d", "ler", "se", "rounds", "E", "N", "var"
        )
        keep = (e >= threshold) & (n > 0)
        if method == "wls":
            sigma = per_round_se(ler, se, rounds, folded=folded)
            eps = per_round_rate(ler, rounds, folded=folded)
            keep &= (e > 0) & (e < n) & np.isfinite(sigma) & (sigma > 0) & (eps > 0)
        ps = np.unique(p)
        fit, note = None, ""
        used = tuple(int(v) for v in np.unique(d[keep]))
        if len(used) < 2:
            note = f"fewer than 2 distances with >= {threshold} errors"
        else:
            try:
                fit = fit_distance_scaling(
                    d[keep],
                    ler[keep],
                    se[keep],
                    rounds[keep],
                    method=method,
                    errors=e[keep],
                    shots=n[keep],
                    var=var[keep],
                    folded=folded,
                )
            except ValueError as exc:
                note = str(exc)
        out.append(
            DistanceScaling(
                key=group.key,
                info=group.info,
                p=float(ps[0]) if ps.size == 1 else None,
                method=method,
                fit=fit,
                distances=used,
                points=int(keep.sum()),
                excluded=int((~keep).sum()),
                note=note,
            )
        )
    return out
