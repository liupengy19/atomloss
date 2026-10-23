"""Logical error rate against the physical error rate, one curve per code distance.

:func:`ler_vs_p` plots whole-circuit rates ``P`` (Wilson 95 % intervals), :func:`per_round_vs_p`
per-round rates ``ε`` (rounds from each result point, intervals mapped from the Wilson interval).
Optionally with the effective-distance fits (weighted ``ln ε`` on ``ln p``; for whole-circuit
rates the fitted ``ε`` is converted back with the point's rounds). Points without errors are drawn
as hollow downward triangles at the upper end of their interval.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np

from atomloss.analysis import effective_distance, ler_from_per_round, per_round
from atomloss.plotting.common import (
    distance_colors,
    grid_shape,
    interval_yerr,
    new_figure,
    plain_log_axis,
    series_info,
)
from atomloss.results.stats import Z95

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from atomloss.analysis import Dataset, EffectiveDistance
    from atomloss.plotting.common import SeriesInfo

__all__ = ["ler_vs_p", "per_round_vs_p"]


def ler_vs_p(
    ds: Dataset,
    *,
    per_round: bool = False,
    fit: bool = True,
    by: Sequence[str] = ("series",),
    method: Literal["wls", "glm"] = "wls",
    min_errors: int | None = None,
    max_cols: int = 3,
) -> Figure:
    """One panel per group of ``ds`` (``by``, default: series); in each, one curve per distance.

    ``fit``: draw the effective-distance fit of every (series, distance) with its slope ``d_eff``
    (of the per-round rate, also on whole-circuit rates) and 95 % interval in the legend
    (``method`` / ``min_errors`` as in :func:`atomloss.analysis.effective_distance`).
    """
    if not len(ds):
        raise ValueError("no records to plot")
    groups = ds.groups(tuple(by))
    rows, cols = grid_shape(len(groups), max_cols)
    fig, axes = new_figure(rows, cols)
    infos = series_info(ds)
    distances = ds.unique("d")
    layouts = ds.unique("rng_layout")
    fits: dict[tuple[str, int], EffectiveDistance] = {}
    if fit:
        for res in effective_distance(ds, ("series", "d"), method=method, min_errors=min_errors):
            if res.fit is not None and res.d is not None:
                fits[(str(res.key["series"]), res.d)] = res
    for ax, group in zip(axes.flat, groups, strict=False):
        series = group.data.unique("series")
        panel_infos = [infos[s] for s in series]
        types = {i.decoder_type for i in panel_infos}
        colors = distance_colors(types.pop() if len(types) == 1 else None, distances)
        for s in series:
            for d in group.data.select(series=s).unique("d"):
                recs = group.data.select(series=s, d=d).sorted("p")
                label = f"$d={d}$" if len(series) == 1 else f"{infos[s].label}, $d={d}$"
                _curve(ax, recs, infos[s], colors[d], label, per_round, fits.get((s, d)))
        _decorate(ax, per_round, [float(v) for v in group.data.unique("p")])
        if len(panel_infos) == 1:
            title = panel_infos[0].title()
            if len(layouts) > 1:  # results of several sample layouts: tell the panels apart
                title += f" (rng_layout {panel_infos[0].rng_layout})"
            ax.set_title(title, fontsize="medium")
        else:
            ax.set_title(", ".join(f"{k}={v}" for k, v in group.key.items()), fontsize="medium")
        ax.legend(fontsize="small")
    for ax in list(axes.flat)[len(groups) :]:
        ax.set_visible(False)
    return fig


def per_round_vs_p(
    ds: Dataset,
    *,
    fit: bool = True,
    by: Sequence[str] = ("series",),
    method: Literal["wls", "glm"] = "wls",
    min_errors: int | None = None,
    max_cols: int = 3,
) -> Figure:
    """:func:`ler_vs_p` of per-round rates."""
    return ler_vs_p(
        ds,
        per_round=True,
        fit=fit,
        by=by,
        method=method,
        min_errors=min_errors,
        max_cols=max_cols,
    )


def _curve(
    ax: Axes,
    recs: Dataset,
    info: SeriesInfo,
    color: object,
    label: str,
    per_round_rates: bool,
    fit: EffectiveDistance | None,
) -> None:
    p, ler, lo, hi, e, rounds = recs.arrays("p", "ler", "ci_lo", "ci_hi", "E", "rounds")
    if per_round_rates:
        pr = per_round(recs)
        y, lo, hi = pr.eps, pr.lo, pr.hi
    else:
        y = ler
    has = e > 0
    if fit is not None and fit.fit is not None:
        half = Z95 * fit.slope_se
        label += rf" ($d_{{\mathrm{{eff}}}}={fit.slope:.2f} \pm {half:.2f}$)"
    ax.errorbar(
        p[has],
        y[has],
        yerr=interval_yerr(y[has], lo[has], hi[has]),
        color=color,
        marker=info.marker,
        markersize=6,
        linestyle="none",
        capsize=3,
        elinewidth=1.0,
        label=label,
    )
    if (~has).any():
        ax.plot(
            p[~has],
            hi[~has],
            linestyle="none",
            marker="v",
            markerfacecolor="none",
            color=color,
        )
    if fit is not None and fit.fit is not None:
        grid = np.geomspace(fit.p_min, fit.p_max, 50)
        eps = np.exp(fit.fit.predict(np.log(grid)))
        r = float(np.median(rounds))
        ax.plot(
            grid,
            eps if per_round_rates else ler_from_per_round(eps, r),
            color=color,
            linestyle="--",
            linewidth=1.2,
        )


def _decorate(ax: Axes, per_round_rates: bool, p_values: Sequence[float]) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    plain_log_axis(ax.xaxis, p_values)
    plain_log_axis(ax.yaxis)
    ax.set_xlabel("Physical error rate $p$")
    ax.set_ylabel("Logical error rate per round" if per_round_rates else "Logical error rate")
    ax.grid(True, which="major", color="#e1e0d9", linewidth=0.6)
    ax.set_axisbelow(True)
