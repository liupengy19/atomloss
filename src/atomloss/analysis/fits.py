"""Straight-line fits of logical error rates: weighted least squares and a binomial GLM.

Both fit ``y = intercept + slope · x`` and return a :class:`LinearFit` whose covariance is scaled
by ``max(1, χ²/dof)``: the quoted errors never claim more precision than the scatter of the data
allows (model misfit or underestimated point errors inflate them; a fit better than expected
does not shrink them).

- :func:`weighted_linear_fit`: WLS with known point errors ``σ``.
- :func:`per_round_glm`: ``ln ε = intercept + slope · x`` fitted to the error *counts* with the
  binomial likelihood of the whole-circuit rate ``P = (1 − (1 − 2ε)^R)/2`` (a GLM with that
  inverse link), by iteratively reweighted least squares. Points with few or no errors are used
  as they are, with no log of zero and no delta-method approximation, so this is the method for
  low counts. Over-dispersion of clustered data (``m > 1`` shots per loss pattern) enters through
  per-point dispersions ``φ = var / var_binomial``; ``χ²`` is Pearson's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = ["LinearFit", "dispersion", "per_round_glm", "weighted_linear_fit"]


@dataclass(frozen=True, slots=True)
class LinearFit:
    """``y = intercept + slope · x`` with the (scaled) covariance of the two parameters."""

    intercept: float
    slope: float
    intercept_se: float
    slope_se: float
    cov: float  # Cov(intercept, slope), scaled like the standard errors
    chi2: float
    dof: int
    scale: float  # max(1, chi2/dof) (1 when dof == 0), already applied to the errors
    n: int  # points used

    @property
    def chi2_red(self) -> float:
        return self.chi2 / self.dof if self.dof > 0 else math.nan

    def predict(self, x: ArrayLike) -> np.ndarray:
        return self.intercept + self.slope * np.asarray(x, dtype=np.float64)

    def predict_se(self, x: ArrayLike) -> np.ndarray:
        """Standard error of the fitted line at ``x``."""
        x = np.asarray(x, dtype=np.float64)
        var = self.intercept_se**2 + 2.0 * x * self.cov + x * x * self.slope_se**2
        return np.sqrt(np.maximum(var, 0.0))


def _solve(x: np.ndarray, z: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted LS of ``z`` on ``[1, x]``: parameters and unscaled covariance ``(XᵀWX)⁻¹``.

    ``x`` is centred internally for conditioning.
    """
    sw = w.sum()
    xm = float((w * x).sum() / sw)
    xc = x - xm
    sxx = float((w * xc * xc).sum())
    if not sxx > 0.0:
        raise ValueError("a line needs at least two distinct x values with positive weight")
    slope = float((w * xc * z).sum() / sxx)
    mean = float((w * z).sum() / sw)
    intercept = mean - slope * xm
    # Var(mean) = 1/Σw, Var(slope) = 1/Sxx, Cov(mean, slope) = 0; then shift by xm.
    var_slope = 1.0 / sxx
    var_int = 1.0 / sw + xm * xm * var_slope
    cov = -xm * var_slope
    return np.array([intercept, slope]), np.array([[var_int, cov], [cov, var_slope]])


def _finish(params: np.ndarray, cov: np.ndarray, chi2: float, n: int) -> LinearFit:
    dof = n - 2
    scale = max(1.0, chi2 / dof) if dof > 0 else 1.0
    cov = cov * scale
    return LinearFit(
        intercept=float(params[0]),
        slope=float(params[1]),
        intercept_se=math.sqrt(cov[0, 0]),
        slope_se=math.sqrt(cov[1, 1]),
        cov=float(cov[0, 1]),
        chi2=float(chi2),
        dof=dof,
        scale=scale,
        n=n,
    )


def weighted_linear_fit(x: ArrayLike, y: ArrayLike, sigma: ArrayLike) -> LinearFit:
    """WLS fit of ``y`` on ``x`` with point errors ``sigma`` (> 0, finite).

    ``Cov = (XᵀWX)⁻¹ · max(1, χ²/dof)``, ``W = diag(1/σ²)``.
    """
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    sa = np.asarray(sigma, dtype=np.float64)
    if not (xa.shape == ya.shape == sa.shape and xa.ndim == 1):
        raise ValueError("x, y and sigma must be 1-D arrays of equal length")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("x and y must be finite")
    if not np.all((sa > 0.0) & np.isfinite(sa)):
        raise ValueError("sigma must be positive and finite")
    if xa.size < 2:
        raise ValueError(f"a line needs at least 2 points, got {xa.size}")
    w = 1.0 / (sa * sa)
    params, cov = _solve(xa, ya, w)
    resid = ya - params[0] - params[1] * xa
    return _finish(params, cov, float((w * resid * resid).sum()), xa.size)


def dispersion(errors: ArrayLike, shots: ArrayLike, var: ArrayLike | None) -> np.ndarray:
    """Per-point dispersion ``φ = var / (p̂(1−p̂)/N)`` (at least 1).

    Points where it is not estimable (``E ∈ {0, N}`` or no variance) get the median of the others,
    or 1.
    """
    e = np.asarray(errors, dtype=np.float64)
    n = np.asarray(shots, dtype=np.float64)
    if var is None:
        return np.ones_like(e)
    v = np.asarray(var, dtype=np.float64)
    p = e / n
    binom = p * (1.0 - p) / n
    ok = (e > 0) & (e < n) & (v > 0) & np.isfinite(v)
    phi = np.ones_like(e)
    phi[ok] = np.maximum(v[ok] / binom[ok], 1.0)
    if np.any(ok) and not np.all(ok):
        phi[~ok] = float(np.median(phi[ok]))
    return phi


def per_round_glm(
    x: ArrayLike,
    errors: ArrayLike,
    shots: ArrayLike,
    rounds: ArrayLike,
    *,
    phi: ArrayLike | None = None,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> LinearFit:
    """Binomial GLM ``ln ε = intercept + slope · x`` on error counts (see the module docstring).

    ``E_i ~ Binomial(N_i, P_i)`` (quasi-binomial with variance ``φ_i P_i(1−P_i)/N_i``),
    ``P_i = (1 − (1 − 2ε_i)^{R_i})/2``. ``phi`` defaults to 1 (see :func:`dispersion`). Points
    near ``P = 1/2`` carry almost no information about ``ε`` and get little weight. Raises
    ``ValueError`` when the errors fall on fewer than two distinct ``x`` (no finite maximum
    likelihood) or when IRLS does not converge.
    """
    xa = np.asarray(x, dtype=np.float64)
    e = np.asarray(errors, dtype=np.float64)
    n = np.asarray(shots, dtype=np.float64)
    r = np.asarray(rounds, dtype=np.float64)
    f = np.ones_like(e) if phi is None else np.asarray(phi, dtype=np.float64)
    if not (xa.shape == e.shape == n.shape == r.shape == f.shape and xa.ndim == 1):
        raise ValueError("x, errors, shots, rounds and phi must be 1-D arrays of equal length")
    if xa.size < 2 or np.unique(xa).size < 2:
        raise ValueError("a line needs at least two distinct x values")
    if not np.all(n > 0) or np.any(e < 0) or np.any(e > n):
        raise ValueError("need 0 <= errors <= shots and shots > 0")
    if e.sum() <= 0:
        raise ValueError("no errors at all: the per-round rate is not identifiable")
    if np.unique(xa[e > 0]).size < 2:
        # All errors at one x: the likelihood keeps growing as |slope| -> inf (no MLE).
        raise ValueError("errors at a single x value only: the slope is not identifiable")
    y = e / n

    def mean_and_slope(eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eps = np.exp(eta)
        log1m = np.log1p(-2.0 * eps)
        mu = -0.5 * np.expm1(r * log1m)
        dmu = r * np.exp((r - 1.0) * log1m) * eps  # dP/dη = R (1 − 2ε)^{R−1} ε
        return mu, dmu

    def deviance(eta: np.ndarray) -> float:
        mu, _ = mean_and_slope(eta)
        mu = np.clip(mu, 1e-300, 1.0 - 1e-16)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(e > 0, e * np.log(y / mu), 0.0)
            t2 = np.where(e < n, (n - e) * np.log((1.0 - y) / (1.0 - mu)), 0.0)
        return float(2.0 * ((t1 + t2) / f).sum())

    eta_max = math.log(0.5) - 1e-9  # ε < 1/2
    # Start: per-round rates of points with errors (others at half an error), straight line.
    from atomloss.analysis.per_round import per_round_rate

    eps0 = per_round_rate(np.maximum(e, 0.5) / n, r)
    eps0 = np.clip(eps0, 1e-300, 0.45)
    params, _ = _solve(xa, np.log(eps0), np.maximum(e, 0.5))
    params[0] -= max(0.0, float(np.max(params[0] + params[1] * xa)) - math.log(0.45))
    dev = deviance(params[0] + params[1] * xa)
    # The deviance sums terms of size ~N_i (cancelling to O(points)), so it carries rounding
    # noise of order 1e-16 · Σ N_i/φ_i: deviance changes below that are not real.
    noise = 64.0 * np.finfo(np.float64).eps * float((n / f).sum())
    for _ in range(max_iter):
        eta = params[0] + params[1] * xa
        mu, dmu = mean_and_slope(eta)
        var = f * mu * (1.0 - mu) / n
        w = dmu * dmu / var
        z = eta + (y - mu) / dmu
        new, _ = _solve(xa, z, w)
        # Step halving keeps the deviance decreasing (and ε < 1/2 at every point).
        step = new - params
        small = np.max(np.abs(step)) < 1e-8 * (1.0 + np.max(np.abs(params)))
        for _ in range(30):
            cand = params + step
            eta_c = cand[0] + cand[1] * xa
            if np.all(eta_c < eta_max):
                dev_c = deviance(eta_c)
                if dev_c <= dev + 1e-12 * max(1.0, abs(dev)) + noise:
                    break
            step = step / 2.0
        else:
            if small:  # at the optimum: only rounding noise is left
                break
            raise ValueError("IRLS step halving failed")
        params, done = cand, abs(dev - dev_c) <= tol * (abs(dev_c) + 0.1) + noise
        dev = dev_c
        if done and np.max(np.abs(step)) < 1e-8 * (1.0 + np.max(np.abs(params))):
            break
    else:
        raise ValueError(f"IRLS did not converge in {max_iter} iterations")
    eta = params[0] + params[1] * xa
    mu, dmu = mean_and_slope(eta)
    var = f * mu * (1.0 - mu) / n
    _, cov = _solve(xa, eta, dmu * dmu / var)
    pearson = float(((y - mu) ** 2 / var).sum())
    return _finish(params, cov, pearson, xa.size)
