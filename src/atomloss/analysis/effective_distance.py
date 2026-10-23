"""Effective distance: the slope of ``ln ε`` against ``ln p`` at fixed code distance.

Below threshold ``ε ∝ p^{d_eff}``. Two estimators:

- ``"wls"`` (default): weighted least squares of ``ln ε`` on ``ln p`` with the delta-method
  errors ``σ_ε/ε`` (:mod:`atomloss.analysis.per_round`), on points with at least ``min_errors``
  errors (default 10, where ``ln ε`` is close to normal);
- ``"glm"``: the binomial GLM of :func:`atomloss.analysis.fits.per_round_glm` on the error counts
  of every point (default ``min_errors = 0``), with the cluster-variance dispersion; for low
  counts.

The covariance is scaled by ``max(1, χ²/dof)``. ``relative = slope/d`` measures the effective
distance per unit of code distance; :func:`mean_relative_distance` averages it over ``d``, with
the errors of the (independent) fits propagated.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from atomloss.analysis.fits import LinearFit, dispersion, per_round_glm, weighted_linear_fit
from atomloss.analysis.per_round import per_round_rate, per_round_se

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from atomloss.analysis.dataset import Dataset

__all__ = [
    "DEFAULT_BY",
    "EffectiveDistance",
    "RelativeDistance",
    "effective_distance",
    "fit_effective_distance",
    "mean_relative_distance",
]

DEFAULT_BY: Final = ("series", "d")
Method = Literal["wls", "glm"]


def fit_effective_distance(
    p: ArrayLike,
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
    """Fit ``ln ε = intercept + slope · ln p`` to the given points (no filtering).

    ``"wls"`` uses ``ler``, ``se`` and ``rounds``; ``"glm"`` needs ``errors`` and ``shots``
    (``var``, the cluster variance, sets the dispersion).
    """
    x = np.log(np.asarray(p, dtype=np.float64))
    if method == "wls":
        eps = per_round_rate(ler, rounds, folded=folded)
        sigma = per_round_se(ler, se, rounds, folded=folded)
        with np.errstate(divide="ignore", invalid="ignore"):
            return weighted_linear_fit(x, np.log(eps), sigma / eps)
    if method == "glm":
        if errors is None or shots is None:
            raise ValueError("method 'glm' needs errors and shots")
        phi = dispersion(errors, shots, var)
        return per_round_glm(x, errors, shots, rounds, phi=phi)
    raise ValueError(f"unknown method {method!r}; expected 'wls' or 'glm'")


@dataclass(frozen=True, slots=True, eq=False)
class EffectiveDistance:
    """Effective-distance fit of one group (``fit`` is None when it was not possible)."""

    key: Mapping[str, Any]
    info: Mapping[str, Any]
    d: int | None  # the group's distance, if unique
    method: str
    fit: LinearFit | None
    points: int  # points used
    excluded: int  # points left out (too few errors, undefined ε)
    p_min: float
    p_max: float
    note: str = ""  # why there is no fit

    @property
    def slope(self) -> float:
        return self.fit.slope if self.fit is not None else math.nan

    @property
    def slope_se(self) -> float:
        return self.fit.slope_se if self.fit is not None else math.nan

    @property
    def relative(self) -> float:
        """``slope / d`` (nan without a unique d)."""
        return self.slope / self.d if self.d else math.nan

    @property
    def relative_se(self) -> float:
        return self.slope_se / self.d if self.d else math.nan

    def row(self) -> dict[str, Any]:
        f = self.fit
        return {
            **self.key,
            **self.info,
            "d": self.d,
            "slope": self.slope,
            "slope_se": self.slope_se,
            "relative": self.relative,
            "relative_se": self.relative_se,
            "intercept": f.intercept if f else math.nan,
            "intercept_se": f.intercept_se if f else math.nan,
            "chi2": f.chi2 if f else math.nan,
            "dof": f.dof if f else None,
            "points": self.points,
            "excluded": self.excluded,
            "p_min": self.p_min,
            "p_max": self.p_max,
            "method": self.method,
            "note": self.note,
        }


def effective_distance(
    ds: Dataset,
    by: Sequence[str] = DEFAULT_BY,
    *,
    method: Method = "wls",
    min_errors: int | None = None,
    folded: bool = True,
) -> list[EffectiveDistance]:
    """Effective distance of every group of ``ds`` (default: per series and distance).

    ``min_errors``: points with fewer errors are left out (default 10 for ``"wls"``, 0 for
    ``"glm"``). A group needs two distinct ``p`` values; otherwise its ``fit`` is None.
    """
    if method not in ("wls", "glm"):
        raise ValueError(f"unknown method {method!r}; expected 'wls' or 'glm'")
    threshold = (10 if method == "wls" else 0) if min_errors is None else min_errors
    out: list[EffectiveDistance] = []
    for group in ds.groups(by):
        data = group.data
        p, ler, se, rounds, e, n, var, d = data.arrays(
            "p", "ler", "se", "rounds", "E", "N", "var", "d"
        )
        keep = (e >= threshold) & (n > 0)
        if method == "wls":
            sigma = per_round_se(ler, se, rounds, folded=folded)
            eps = per_round_rate(ler, rounds, folded=folded)
            keep &= (e > 0) & (e < n) & np.isfinite(sigma) & (sigma > 0) & (eps > 0)
        distances = np.unique(d)
        d_value = int(distances[0]) if distances.size == 1 else None
        fit, note = None, ""
        if np.unique(p[keep]).size < 2:
            note = f"fewer than 2 distinct p with >= {threshold} errors"
        else:
            try:
                fit = fit_effective_distance(
                    p[keep],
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
            EffectiveDistance(
                key=group.key,
                info=group.info,
                d=d_value,
                method=method,
                fit=fit,
                points=int(keep.sum()),
                excluded=int((~keep).sum()),
                p_min=float(p[keep].min()) if keep.any() else math.nan,
                p_max=float(p[keep].max()) if keep.any() else math.nan,
                note=note,
            )
        )
    return out


@dataclass(frozen=True, slots=True, eq=False)
class RelativeDistance:
    """Mean of ``slope_d / d`` over the distances of one group of effective-distance fits."""

    key: Mapping[str, Any]
    info: Mapping[str, Any]
    distances: tuple[int, ...]
    value: float
    se: float  # sqrt(Σ (σ_d/d)²) / k, independent fits

    def row(self) -> dict[str, Any]:
        return {
            **self.key,
            **self.info,
            "distances": self.distances,
            "relative": self.value,
            "relative_se": self.se,
        }


def mean_relative_distance(
    results: Iterable[EffectiveDistance], over: str = "d"
) -> list[RelativeDistance]:
    """Average ``relative`` over ``over`` (a key of the fits, normally ``"d"``) within groups of
    the remaining key columns; fits without a result or a distance are left out."""
    groups: dict[tuple[Any, ...], list[EffectiveDistance]] = {}
    keys: dict[tuple[Any, ...], dict[str, Any]] = {}
    for res in results:
        if res.fit is None or not res.d:
            continue
        key = {k: v for k, v in res.key.items() if k != over}
        ident = tuple(key.items())
        groups.setdefault(ident, []).append(res)
        keys[ident] = key
    out: list[RelativeDistance] = []
    for ident, members in groups.items():
        members.sort(key=lambda r: r.d or 0)
        info = {
            k: v for k, v in members[0].info.items() if all(m.info.get(k) == v for m in members[1:])
        }
        k = len(members)
        value = sum(m.relative for m in members) / k
        se = math.sqrt(sum(m.relative_se**2 for m in members)) / k
        out.append(
            RelativeDistance(
                key=keys[ident],
                info=info,
                distances=tuple(m.d or 0 for m in members),
                value=value,
                se=se,
            )
        )
    return out
