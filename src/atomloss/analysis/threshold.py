"""Thresholds: finite-size scaling collapse and pairwise curve crossings of per-round rates.

**Collapse** (:func:`fit_threshold`, grouped :func:`threshold`). Near the threshold ``p_c`` the
per-round rate depends on ``p`` and ``d`` through ``x = (p − p_c) d^{1/ν}``; to second order

    ε = a + b x + c x².

The five parameters are fitted by weighted least squares (``σ_ε`` from the delta method) with
``scipy.optimize.least_squares`` and an analytic Jacobian, within the bounds
``p_c ∈ [p_min − Δ, p_max + Δ]`` (``Δ`` half the sampled range) and ``ν ∈ [0.3, 3]``. The starts
come from a profile scan: ``χ²`` minimised over the linear ``(a, b, c)`` on a 41 × 15 grid of
``(p_c, ν)`` covering the bounds; ``least_squares`` runs from the best grid points of up to five
separate basins and the lowest ``χ²`` wins. The covariance is ``(JᵀJ)⁻¹ · max(1, χ²/dof)``. A parametric bootstrap
gives the confidence interval of ``p_c`` (and ``ν``): whole-circuit rates are redrawn as
``P* ~ N(P_fit, σ_P² · max(1, χ²/dof))`` around the fitted model at every point, converted to
per-round rates and refitted (seeded, so repeatable). ``χ²/dof`` is reported as a check of the
model: the quadratic only holds close to ``p_c``.

**Crossings** (:func:`fit_crossing`, grouped :func:`crossings`): the ``p`` where the curves of two
distances cross, from the piecewise-linear interpolants of ``ln ε`` against ``ln p`` over their
common ``p`` range (the median root if noise makes them cross several times), with a parametric
bootstrap error (``P* ~ N(P_obs, σ_P²)``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from atomloss.analysis.per_round import ler_from_per_round, per_round_rate, per_round_se
from atomloss.results.stats import Z95

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from atomloss.analysis.dataset import Dataset

__all__ = [
    "DEFAULT_BY",
    "NU_BOUNDS",
    "CollapseFit",
    "Crossing",
    "CrossingFit",
    "ThresholdFit",
    "collapse_model",
    "crossing_point",
    "crossings",
    "fit_crossing",
    "fit_threshold",
    "group_seed",
    "threshold",
]

DEFAULT_BY: Final = ("series",)
NU_BOUNDS: Final = (0.3, 3.0)
PROFILE_PC: Final = 41  # profile scan of (p_c, ν) over the bounds
PROFILE_NU: Final = 15
N_STARTS: Final = 5  # least_squares starts taken from the scan
PARAMS: Final = ("pc", "nu", "a", "b", "c")


def collapse_model(theta: ArrayLike, p: ArrayLike, d: ArrayLike) -> np.ndarray:
    """``a + b x + c x²`` with ``x = (p − p_c) d^{1/ν}``, ``theta = (p_c, ν, a, b, c)``."""
    pc, nu, a, b, c = (float(t) for t in np.asarray(theta, dtype=np.float64))
    x = (np.asarray(p, dtype=np.float64) - pc) * np.asarray(d, dtype=np.float64) ** (1.0 / nu)
    return a + b * x + c * x * x


def group_seed(seed: int, key: Any) -> np.random.SeedSequence:
    """Seed of one group: ``seed`` combined with a hash of the group key (order independent)."""
    digest = hashlib.sha256(repr(key).encode()).digest()
    return np.random.SeedSequence([seed, int.from_bytes(digest[:8], "little")])


# ------------------------------------------------------------------------------------------------
# Collapse
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class CollapseFit:
    """Result of :func:`fit_threshold`."""

    pc: float
    nu: float
    a: float
    b: float
    c: float
    cov: np.ndarray  # 5x5 over PARAMS, scaled by `scale`
    chi2: float
    dof: int
    scale: float  # max(1, chi2/dof)
    pc_ci: tuple[float, float]  # bootstrap percentile interval (Jacobian ±z σ without bootstrap)
    nu_ci: tuple[float, float]
    pc_boot_se: float  # std of the bootstrap p_c (nan without bootstrap)
    boot: int  # successful bootstrap refits
    at_bound: bool  # p_c or ν ended on a bound: not a reliable threshold
    n: int
    distances: tuple[int, ...]
    p_range: tuple[float, float]

    @property
    def pc_se(self) -> float:
        return math.sqrt(self.cov[0, 0])

    @property
    def nu_se(self) -> float:
        return math.sqrt(self.cov[1, 1])

    @property
    def chi2_red(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else math.nan

    @property
    def theta(self) -> np.ndarray:
        return np.array([self.pc, self.nu, self.a, self.b, self.c])

    def predict(self, p: ArrayLike, d: ArrayLike) -> np.ndarray:
        """Fitted per-round rate at ``(p, d)``."""
        return collapse_model(self.theta, p, d)


class _Collapse:
    """Weighted residuals and Jacobian of the collapse model for fixed data."""

    __slots__ = ("eps", "logd", "p", "w")

    def __init__(self, p: np.ndarray, d: np.ndarray, eps: np.ndarray, sigma: np.ndarray) -> None:
        self.p = p
        self.logd = np.log(d)
        self.eps = eps
        self.w = 1.0 / sigma

    def _x(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.exp(self.logd / theta[1])
        return (self.p - theta[0]) * s, s

    def residuals(self, theta: np.ndarray) -> np.ndarray:
        x, _ = self._x(theta)
        return (theta[2] + theta[3] * x + theta[4] * x * x - self.eps) * self.w

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        x, s = self._x(theta)
        slope = theta[3] + 2.0 * theta[4] * x
        jac = np.empty((x.size, 5))
        jac[:, 0] = -slope * s
        jac[:, 1] = -slope * x * self.logd / (theta[1] * theta[1])
        jac[:, 2] = 1.0
        jac[:, 3] = x
        jac[:, 4] = x * x
        return jac * self.w[:, None]

    def profile(self, pc: np.ndarray, nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``χ²`` minimised over ``(a, b, c)`` at every ``(p_c, ν)`` of two broadcast grids, and
        the minimising ``(a, b, c)`` (shape ``(..., 3)``)."""
        pc_g, nu_g = np.broadcast_arrays(pc, nu)
        x = (self.p - pc_g[..., None]) * np.exp(self.logd / nu_g[..., None])
        basis = np.stack([np.ones_like(x), x, x * x], axis=-1) * self.w[:, None]  # (..., n, 3)
        target = self.eps * self.w
        gram = np.einsum("...ni,...nj->...ij", basis, basis)
        rhs = np.einsum("...ni,n->...i", basis, target)
        # Tiny ridge keeps degenerate grid points (x ≈ 0 everywhere) solvable.
        ridge = 1e-12 * np.trace(gram, axis1=-2, axis2=-1)[..., None, None] * np.eye(3)
        abc = np.linalg.solve(gram + ridge, rhs[..., None])[..., 0]
        resid = np.einsum("...ni,...i->...n", basis, abc) - target
        return np.einsum("...n,...n->...", resid, resid), abc


def _starts(model: _Collapse, lower: np.ndarray, upper: np.ndarray) -> list[np.ndarray]:
    """Starting points: the best points of a profile scan of ``(p_c, ν)`` over the bounds that
    are not adjacent to a better one (distinct basins first), at most ``N_STARTS``."""
    pcs = np.linspace(lower[0], upper[0], PROFILE_PC)
    nus = np.geomspace(lower[1], upper[1], PROFILE_NU)
    chi2, abc = model.profile(pcs[:, None], nus[None, :])
    chi2 = np.where(np.isfinite(chi2), chi2, np.inf)
    order = np.argsort(chi2, axis=None)
    chosen: list[tuple[int, int]] = []
    for flat in order:
        i, j = divmod(int(flat), PROFILE_NU)
        if not np.isfinite(chi2[i, j]):
            break
        if any(abs(i - a) <= 2 and abs(j - b) <= 2 for a, b in chosen):
            continue
        chosen.append((i, j))
        if len(chosen) == N_STARTS:
            break
    return [np.array([pcs[i], nus[j], *abc[i, j]]) for i, j in chosen]


def _least_squares(
    model: _Collapse,
    start: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    fast: bool = False,
) -> tuple[np.ndarray, float, np.ndarray] | None:
    """``(theta, χ², Jacobian)`` of a local fit from ``start`` within the bounds, or None.

    The bounded trust-region method; ``fast`` (bootstrap refits from a nearby optimum) first
    tries a short unbounded Levenberg–Marquardt run (MINPACK, several times faster) with looser
    tolerances and keeps it if it converges inside the bounds.
    """
    from scipy.optimize import least_squares

    margin = 1e-9 * (upper[:2] - lower[:2])
    start = start.copy()
    start[:2] = np.clip(start[:2], lower[:2] + margin, upper[:2] - margin)
    tol = 1e-9 if fast else 1e-12
    for method in ("lm", "trf") if fast else ("trf",):
        bounded = method == "trf"
        try:
            with np.errstate(over="ignore", invalid="ignore"):
                res = least_squares(
                    model.residuals,
                    start,
                    jac=model.jacobian,
                    bounds=(lower, upper) if bounded else (-np.inf, np.inf),
                    method=method,
                    x_scale="jac",
                    xtol=tol,
                    ftol=tol,
                    gtol=tol,
                    max_nfev=2000 if bounded else 100,
                )
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not (res.status > 0 and np.all(np.isfinite(res.x))):
            continue
        if bounded or bool(np.all((res.x >= lower) & (res.x <= upper))):
            return res.x, float(2.0 * res.cost), np.asarray(res.jac)
    return None


def _data(
    p: ArrayLike, d: ArrayLike, ler: ArrayLike, se: ArrayLike, rounds: ArrayLike
) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(v, dtype=np.float64) for v in (p, d, ler, se, rounds))
    shape = arrays[0].shape
    if arrays[0].ndim != 1 or any(a.shape != shape for a in arrays):
        raise ValueError("p, d, ler, se and rounds must be 1-D arrays of equal length")
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise ValueError("p, d, ler, se and rounds must be finite")
    return arrays


def fit_threshold(
    p: ArrayLike,
    d: ArrayLike,
    ler: ArrayLike,
    se: ArrayLike,
    rounds: ArrayLike,
    *,
    folded: bool = True,
    bootstrap: int = 200,
    seed: int | np.random.SeedSequence = 0,
    nu_bounds: tuple[float, float] = NU_BOUNDS,
) -> CollapseFit:
    """Scaling-collapse fit of whole-circuit rates ``ler`` ± ``se`` at ``(p, d)`` with ``rounds``.

    Points need ``σ_ε > 0`` (no zero-error points) and there must be at least two distances and
    six points. Raises ``ValueError`` when no start converges.
    """
    pa, da, la, sa, ra = _data(p, d, ler, se, rounds)
    eps = per_round_rate(la, ra, folded=folded)
    sigma = per_round_se(la, sa, ra, folded=folded)
    if not np.all(np.isfinite(eps) & np.isfinite(sigma) & (sigma > 0.0)):
        raise ValueError("every point needs a finite per-round rate and a positive error")
    distances = tuple(int(v) for v in np.unique(da))
    if len(distances) < 2:
        raise ValueError(f"a collapse needs at least 2 distances, got {list(distances)}")
    if pa.size < 6:
        raise ValueError(f"a collapse needs at least 6 points, got {pa.size}")
    p_min, p_max = float(pa.min()), float(pa.max())
    half = 0.5 * (p_max - p_min)
    lower = np.array([p_min - half, nu_bounds[0], -np.inf, -np.inf, -np.inf])
    upper = np.array([p_max + half, nu_bounds[1], np.inf, np.inf, np.inf])
    model = _Collapse(pa, da, eps, sigma)
    best: tuple[np.ndarray, float, np.ndarray] | None = None
    for start in _starts(model, lower, upper):
        res = _least_squares(model, start, lower, upper)
        if res is not None and (best is None or res[1] < best[1]):
            best = res
    if best is None:
        raise ValueError("the collapse fit did not converge from any start")
    theta, chi2, jac = best
    dof = pa.size - 5
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    cov = np.linalg.pinv(jac.T @ jac) * scale
    span = upper[:2] - lower[:2]
    at_bound = bool(np.any(np.abs(theta[:2] - lower[:2]) < 1e-6 * span)) or bool(
        np.any(np.abs(upper[:2] - theta[:2]) < 1e-6 * span)
    )
    pc_se, nu_se = math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1])
    pc_ci = (theta[0] - Z95 * pc_se, theta[0] + Z95 * pc_se)
    nu_ci = (theta[1] - Z95 * nu_se, theta[1] + Z95 * nu_se)
    boot_se, n_boot = math.nan, 0
    if bootstrap > 0:
        rng = np.random.default_rng(seed)
        eps_fit = np.clip(collapse_model(theta, pa, da), 0.0, 0.5)
        p_fit = np.clip(ler_from_per_round(eps_fit, ra), 0.0, 0.5)
        noise = sa * math.sqrt(scale)
        samples: list[np.ndarray] = []
        for _ in range(bootstrap):
            p_star = np.clip(p_fit + noise * rng.standard_normal(pa.size), 0.0, 1.0)
            sigma_star = per_round_se(p_star, sa, ra, folded=folded)
            ok = np.isfinite(sigma_star) & (sigma_star > 0.0)
            if not np.all(ok):
                sigma_star = np.where(ok, sigma_star, np.max(sigma_star[ok], initial=1.0))
            boot_model = _Collapse(pa, da, per_round_rate(p_star, ra, folded=folded), sigma_star)
            res = _least_squares(boot_model, theta, lower, upper, fast=True)
            if res is not None:
                samples.append(res[0][:2])
        if samples:
            arr = np.array(samples)
            n_boot = len(samples)
            boot_se = float(arr[:, 0].std(ddof=1)) if n_boot > 1 else math.nan
            lo, hi = np.percentile(arr, [2.5, 97.5], axis=0)
            pc_ci, nu_ci = (float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))
    return CollapseFit(
        pc=float(theta[0]),
        nu=float(theta[1]),
        a=float(theta[2]),
        b=float(theta[3]),
        c=float(theta[4]),
        cov=cov,
        chi2=chi2,
        dof=dof,
        scale=scale,
        pc_ci=(float(pc_ci[0]), float(pc_ci[1])),
        nu_ci=(float(nu_ci[0]), float(nu_ci[1])),
        pc_boot_se=boot_se,
        boot=n_boot,
        at_bound=at_bound,
        n=int(pa.size),
        distances=distances,
        p_range=(p_min, p_max),
    )


@dataclass(frozen=True, slots=True, eq=False)
class ThresholdFit:
    """Collapse fit of one group (``fit`` is None when it was not possible)."""

    key: Mapping[str, Any]
    info: Mapping[str, Any]
    fit: CollapseFit | None
    points: int
    excluded: int
    note: str = ""

    @property
    def pc(self) -> float:
        return self.fit.pc if self.fit is not None else math.nan

    @property
    def pc_se(self) -> float:
        return self.fit.pc_se if self.fit is not None else math.nan

    def row(self) -> dict[str, Any]:
        f = self.fit
        nan = math.nan
        return {
            **self.key,
            **self.info,
            "distances": f.distances if f else (),
            "pc": f.pc if f else nan,
            "pc_se": f.pc_se if f else nan,
            "pc_lo": f.pc_ci[0] if f else nan,
            "pc_hi": f.pc_ci[1] if f else nan,
            "pc_boot_se": f.pc_boot_se if f else nan,
            "nu": f.nu if f else nan,
            "nu_se": f.nu_se if f else nan,
            "nu_lo": f.nu_ci[0] if f else nan,
            "nu_hi": f.nu_ci[1] if f else nan,
            "a": f.a if f else nan,
            "b": f.b if f else nan,
            "c": f.c if f else nan,
            "chi2": f.chi2 if f else nan,
            "dof": f.dof if f else None,
            "chi2_red": f.chi2_red if f else nan,
            "boot": f.boot if f else 0,
            "at_bound": f.at_bound if f else None,
            "points": self.points,
            "excluded": self.excluded,
            "p_min": f.p_range[0] if f else nan,
            "p_max": f.p_range[1] if f else nan,
            "note": self.note,
        }


def _usable(
    data: Dataset, min_errors: int, folded: bool
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Points with errors, failure-free shots and a finite, positive per-round error
    (``P' = 1/2`` exactly has an infinite one)."""
    p, d, ler, se, rounds, e, n = data.arrays("p", "d", "ler", "se", "rounds", "E", "N")
    sigma = per_round_se(ler, se, rounds, folded=folded)
    keep = (e >= max(min_errors, 1)) & (e < n) & (se > 0.0) & np.isfinite(sigma) & (sigma > 0.0)
    return keep, (p, d, ler, se, rounds)


MapFn = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]


def _fit_task(task: tuple[tuple[np.ndarray, ...], dict[str, Any]]) -> CollapseFit | str:
    """One group's collapse fit (top level, so a process pool can run it): fit or error text."""
    arrays, kwargs = task
    try:
        return fit_threshold(*arrays, **kwargs)
    except ValueError as exc:
        return str(exc)


def threshold(
    ds: Dataset,
    by: Sequence[str] = DEFAULT_BY,
    *,
    distances: Sequence[int] | None = None,
    min_errors: int = 1,
    bootstrap: int = 200,
    seed: int = 0,
    folded: bool = True,
    map_fn: MapFn = map,
) -> list[ThresholdFit]:
    """Collapse fit (:func:`fit_threshold`) of every group of ``ds`` (default: per series).

    ``distances`` restricts the fit to those distances; points with fewer than ``min_errors``
    errors (at least 1), no failure-free shots or ``P' = 1/2`` exactly are left out. Each group's bootstrap seed is
    derived from ``seed`` and its key, so results do not depend on the grouping order or on
    ``map_fn`` (e.g. a process pool's ``imap``; default the builtin ``map``).
    """
    data_all = ds if distances is None else ds.select(d=list(distances))
    groups = data_all.groups(by)
    keeps, tasks = [], []
    for group in groups:
        keep, arrays = _usable(group.data, min_errors, folded)
        keeps.append(keep)
        kwargs = {
            "folded": folded,
            "bootstrap": bootstrap,
            "seed": group_seed(seed, tuple(group.key.items())),
        }
        tasks.append((tuple(a[keep] for a in arrays), kwargs))
    out: list[ThresholdFit] = []
    for group, keep, res in zip(groups, keeps, map_fn(_fit_task, tasks), strict=True):
        fit = res if isinstance(res, CollapseFit) else None
        note = res if isinstance(res, str) else ("p_c or nu on a bound" if res.at_bound else "")
        out.append(
            ThresholdFit(
                key=group.key,
                info=group.info,
                fit=fit,
                points=int(keep.sum()),
                excluded=int((~keep).sum()),
                note=note,
            )
        )
    return out


# ------------------------------------------------------------------------------------------------
# Crossings
# ------------------------------------------------------------------------------------------------


def crossing_point(
    p1: ArrayLike, eps1: ArrayLike, p2: ArrayLike, eps2: ArrayLike
) -> tuple[float, int]:
    """``(p, roots)``: where the log-log interpolants of two curves cross.

    The curves are compared on the union of their ``p`` values within the common range; the
    difference of the two interpolants is piecewise linear there, so its roots are exact. With
    several roots the median is returned; ``(nan, 0)`` when the curves do not cross.
    """
    u1, v1 = _curve(p1, eps1)
    u2, v2 = _curve(p2, eps2)
    lo, hi = max(u1[0], u2[0]), min(u1[-1], u2[-1])
    if not hi > lo:
        return math.nan, 0
    grid = np.unique(np.concatenate([u1, u2, [lo, hi]]))
    grid = grid[(grid >= lo) & (grid <= hi)]
    f = np.interp(grid, u1, v1) - np.interp(grid, u2, v2)
    roots: list[float] = [float(grid[k]) for k in range(grid.size) if f[k] == 0.0]
    for k in range(grid.size - 1):
        if f[k] * f[k + 1] < 0.0:
            roots.append(float(grid[k] - f[k] * (grid[k + 1] - grid[k]) / (f[k + 1] - f[k])))
    if not roots:
        return math.nan, 0
    return math.exp(float(np.median(roots))), len(roots)


def _curve(p: ArrayLike, eps: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    pa = np.asarray(p, dtype=np.float64)
    ea = np.asarray(eps, dtype=np.float64)
    if pa.ndim != 1 or pa.shape != ea.shape or pa.size < 2:
        raise ValueError("each curve needs at least 2 points (1-D p and eps of equal length)")
    if not (np.all(pa > 0.0) and np.all(ea > 0.0)):
        raise ValueError("p and eps must be positive (log-log interpolation)")
    order = np.argsort(pa)
    u = np.log(pa[order])
    if np.any(np.diff(u) == 0.0):
        raise ValueError("a curve has repeated p values")
    return u, np.log(ea[order])


@dataclass(frozen=True, slots=True, eq=False)
class CrossingFit:
    """Result of :func:`fit_crossing`."""

    pc: float  # nan when the curves do not cross
    roots: int
    se: float  # bootstrap std (nan without bootstrap or without a crossing)
    ci: tuple[float, float]  # bootstrap percentile interval
    boot: int  # bootstrap samples with a crossing
    boot_total: int


def fit_crossing(
    p1: ArrayLike,
    ler1: ArrayLike,
    se1: ArrayLike,
    rounds1: ArrayLike,
    p2: ArrayLike,
    ler2: ArrayLike,
    se2: ArrayLike,
    rounds2: ArrayLike,
    *,
    folded: bool = True,
    bootstrap: int = 200,
    seed: int | np.random.SeedSequence = 0,
) -> CrossingFit:
    """Crossing of two per-round curves given as whole-circuit rates, with a bootstrap error."""
    curves = []
    for p, ler, se, rounds in ((p1, ler1, se1, rounds1), (p2, ler2, se2, rounds2)):
        arrays = tuple(np.asarray(v, dtype=np.float64) for v in (p, ler, se, rounds))
        curves.append(arrays)
    eps = [per_round_rate(c[1], c[3], folded=folded) for c in curves]
    pc, roots = crossing_point(curves[0][0], eps[0], curves[1][0], eps[1])
    se, ci, ok = math.nan, (math.nan, math.nan), 0
    if bootstrap > 0:
        rng = np.random.default_rng(seed)
        values: list[float] = []
        for _ in range(bootstrap):
            star = []
            for _, ler, s, rounds in curves:
                draw = np.clip(ler + s * rng.standard_normal(ler.size), 1e-12, 1.0)
                star.append(per_round_rate(draw, rounds, folded=folded))
            value, _ = crossing_point(curves[0][0], star[0], curves[1][0], star[1])
            if math.isfinite(value):
                values.append(value)
        ok = len(values)
        if ok > 1 and math.isfinite(pc):  # no interval around a crossing the data do not show
            se = float(np.std(values, ddof=1))
            lo, hi = np.percentile(values, [2.5, 97.5])
            ci = (float(lo), float(hi))
    return CrossingFit(pc=pc, roots=roots, se=se, ci=ci, boot=ok, boot_total=bootstrap)


@dataclass(frozen=True, slots=True, eq=False)
class Crossing:
    """Crossing of the curves of distances ``d1 < d2`` in one group."""

    key: Mapping[str, Any]
    info: Mapping[str, Any]
    d1: int
    d2: int
    fit: CrossingFit | None
    note: str = ""

    @property
    def pc(self) -> float:
        return self.fit.pc if self.fit is not None else math.nan

    def row(self) -> dict[str, Any]:
        f = self.fit
        nan = math.nan
        return {
            **self.key,
            **self.info,
            "d1": self.d1,
            "d2": self.d2,
            "pc": f.pc if f else nan,
            "pc_se": f.se if f else nan,
            "pc_lo": f.ci[0] if f else nan,
            "pc_hi": f.ci[1] if f else nan,
            "roots": f.roots if f else 0,
            "boot": f.boot if f else 0,
            "note": self.note,
        }


def crossings(
    ds: Dataset,
    pairs: Sequence[tuple[int, int]] | None = None,
    by: Sequence[str] = DEFAULT_BY,
    *,
    min_errors: int = 1,
    bootstrap: int = 200,
    seed: int = 0,
    folded: bool = True,
) -> list[Crossing]:
    """Pairwise crossings in every group of ``ds``; ``pairs`` default to consecutive distances."""
    out: list[Crossing] = []
    for group in ds.groups(by):
        keep, (p, d, ler, se, rounds) = _usable(group.data, min_errors, folded)
        present = sorted({int(v) for v in d[keep]})
        todo = list(pairs) if pairs is not None else list(pairwise(present))
        for d1, d2 in todo:
            d1, d2 = sorted((int(d1), int(d2)))
            fit, note = None, ""
            m1, m2 = keep & (d == d1), keep & (d == d2)
            try:
                fit = fit_crossing(
                    p[m1],
                    ler[m1],
                    se[m1],
                    rounds[m1],
                    p[m2],
                    ler[m2],
                    se[m2],
                    rounds[m2],
                    folded=folded,
                    bootstrap=bootstrap,
                    seed=group_seed(seed, (*group.key.items(), d1, d2)),
                )
                if fit.roots == 0:
                    note = "no crossing in the common p range"
            except ValueError as exc:
                note = str(exc)
            out.append(Crossing(key=group.key, info=group.info, d1=d1, d2=d2, fit=fit, note=note))
    return out
