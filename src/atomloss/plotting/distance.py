"""Effective distance and distance scaling.

- :func:`effective_distance_vs_composition`: the slope ``d_eff`` of ``ln ε`` on ``ln p`` at one
  code distance against the loss contribution (one panel per distance);
- :func:`relative_distance_vs_composition`: ``d_eff / d`` averaged over distances (the
  "relative effective distance");
- :func:`effective_distance_vs_distance`: ``d_eff`` against ``d`` at one composition, with the
  optimum ``d_eff = d``;
- :func:`distance_scaling`: per-round rates against ``d`` at fixed ``p`` with the fits
  ``ln ε = α + β d`` and ``Λ = exp(−2β)``, optionally with the rate ratio of two selections at
  the largest distance.

The fits are those of :mod:`atomloss.analysis` (weighted least squares by default), computed here
per series and distance or passed in as ``results``. Error bars: 95 % (``±1.96 σ``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from atomloss.analysis import (
    compare_records,
    distance_scaling as fit_distance_scaling_groups,
    effective_distance,
    mean_relative_distance,
    per_round,
)
from atomloss.plotting import names
from atomloss.plotting.common import (
    DEFAULT_LINE_BY,
    LinePoint,
    axes_or_new,
    display_order,
    draw_lines,
    grid_shape,
    info_for,
    interval_yerr,
    new_figure,
    plain_log_axis,
    series_info,
    split_legend,
    unique_one,
)
from atomloss.results.stats import Z95

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from atomloss.analysis import Dataset, DistanceScaling, EffectiveDistance, RelativeDistance
    from atomloss.plotting.common import SeriesInfo

__all__ = [
    "distance_scaling",
    "effective_distance_vs_composition",
    "effective_distance_vs_distance",
    "effective_distances",
    "relative_distance_vs_composition",
    "relative_distances",
]

Method = Literal["wls", "glm"]
_ETA = r"Loss contribution $\eta$"


def effective_distances(
    ds: Dataset, *, method: Method = "wls", min_errors: int | None = None
) -> list[EffectiveDistance]:
    """:func:`atomloss.analysis.effective_distance` per series and distance."""
    return effective_distance(ds, ("series", "d"), method=method, min_errors=min_errors)


def _results(
    ds: Dataset,
    results: Sequence[EffectiveDistance] | None,
    method: Method,
    min_errors: int | None,
) -> list[EffectiveDistance]:
    out = (
        list(results)
        if results is not None
        else effective_distances(ds, method=method, min_errors=min_errors)
    )
    for res in out:
        if "series" not in res.key or res.d is None:
            raise ValueError("effective-distance results must be grouped by ('series', 'd')")
    return [r for r in out if r.fit is not None]


def _slope_point(info: SeriesInfo, x: float, res: EffectiveDistance) -> LinePoint:
    half = Z95 * res.slope_se
    return LinePoint(info=info, x=x, y=res.slope, lo=res.slope - half, hi=res.slope + half)


def _loss(info: SeriesInfo) -> float:
    if info.loss is None:
        raise ValueError(
            f"series {info.series} ({info.label}) has no composition pX_lY; "
            "tag it with meta.tags.composition"
        )
    return info.loss


def effective_distance_vs_composition(
    ds: Dataset,
    *,
    d: int | Sequence[int] | None = None,
    results: Sequence[EffectiveDistance] | None = None,
    method: Method = "wls",
    min_errors: int | None = None,
    line_by: Sequence[str] = DEFAULT_LINE_BY,
    ax: Axes | None = None,
    legend: bool = True,
) -> Figure:
    """Effective distance against the loss contribution, one panel per distance ``d`` (default:
    every distance with a fit; ``ax`` needs a single one)."""
    fits = _results(ds, results, method, min_errors)
    available = sorted({r.d for r in fits if r.d is not None})
    wanted = available if d is None else ([d] if isinstance(d, int) else list(d))
    missing = [v for v in wanted if v not in available]
    if missing or not wanted:
        raise ValueError(f"no effective-distance fit at d={missing or wanted}; have {available}")
    infos = series_info(ds)
    if ax is not None:
        if len(wanted) != 1:
            raise ValueError("one distance per axes")
        fig, axes = axes_or_new(ax)[0], np.array([[ax]])
    else:
        rows, cols = grid_shape(len(wanted), 3)
        fig, axes = new_figure(rows, cols)
    drawn = []
    for panel, dist in zip(axes.flat, wanted, strict=False):
        pts = [
            _slope_point(info_for(infos, r.key), _loss(info_for(infos, r.key)), r)
            for r in fits
            if r.d == dist
        ]
        drawn += draw_lines(panel, pts, line_by=line_by, x_name="loss contribution")
        panel.set_xlabel(_ETA)
        panel.set_ylabel(r"Effective distance $d_{\mathrm{eff}}$")
        if len(wanted) > 1 or ax is None:
            panel.set_title(f"$d={dist}$", fontsize="medium")
    if legend:  # one legend for all panels (same decoders and codes)
        split_legend(axes.flat[0], drawn, fontsize="small")
    for panel in list(axes.flat)[len(wanted) :]:
        panel.set_visible(False)
    return fig


def relative_distances(
    ds: Dataset,
    *,
    distances: Sequence[int] | None = None,
    results: Sequence[EffectiveDistance] | None = None,
    method: Method = "wls",
    min_errors: int | None = None,
) -> list[RelativeDistance]:
    """``mean_d(d_eff / d)`` per series over ``distances`` (default: all of the series' fits).

    With ``distances``, a series without a fit at one of them raises ``ValueError``.
    """
    fits = _results(ds, results, method, min_errors)
    if distances is not None:
        wanted = set(distances)
        fits = [r for r in fits if r.d in wanted]
        have: dict[str, set[int]] = {}
        for r in fits:
            have.setdefault(str(r.key["series"]), set()).add(r.d or 0)
        infos = series_info(ds)
        for series, info in infos.items():
            lacking = sorted(wanted - have.get(series, set()))
            if lacking and series in have:
                raise ValueError(f"{info.title()} has no effective-distance fit at d={lacking}")
    return mean_relative_distance(fits)


def relative_distance_vs_composition(
    ds: Dataset,
    *,
    distances: Sequence[int] | None = None,
    results: Sequence[EffectiveDistance] | None = None,
    method: Method = "wls",
    min_errors: int | None = None,
    line_by: Sequence[str] = DEFAULT_LINE_BY,
    ax: Axes | None = None,
    legend: bool = True,
) -> Figure:
    """Relative effective distance ``mean_d(d_eff / d)`` against the loss contribution."""
    rel = relative_distances(
        ds, distances=distances, results=results, method=method, min_errors=min_errors
    )
    if not rel:
        raise ValueError("no effective-distance fits to average")
    infos = series_info(ds)
    pts = []
    for r in rel:
        info = info_for(infos, r.key)
        half = Z95 * r.se
        pts.append(LinePoint(info, _loss(info), r.value, r.value - half, r.value + half))
    fig, ax = axes_or_new(ax)
    drawn = draw_lines(ax, pts, line_by=line_by, x_name="loss contribution")
    ax.set_xlabel(_ETA)
    ax.set_ylabel(r"Relative effective distance $d_{\mathrm{eff}}/d$")
    if legend:
        split_legend(ax, drawn, fontsize="small")
    return fig


def effective_distance_vs_distance(
    ds: Dataset,
    *,
    composition: str | None = None,
    results: Sequence[EffectiveDistance] | None = None,
    method: Method = "wls",
    min_errors: int | None = None,
    optimum: bool = True,
    line_by: Sequence[str] = DEFAULT_LINE_BY,
    ax: Axes | None = None,
    legend: bool = True,
) -> Figure:
    """Effective distance against the code distance at one composition (default: the only one
    in ``ds``); fits of different series (e.g. a d = 11 run of its own) join one line when they
    agree in ``line_by``."""
    infos = series_info(ds)
    if composition is None:
        composition = unique_one((i.composition for i in infos.values()), "composition")
    fits = [
        r
        for r in _results(ds, results, method, min_errors)
        if info_for(infos, r.key).composition == composition
    ]
    if not fits:
        raise ValueError(f"no effective-distance fit at composition {composition}")
    pts = [_slope_point(info_for(infos, r.key), float(r.d or 0), r) for r in fits]
    fig, ax = axes_or_new(ax)
    drawn = draw_lines(ax, pts, line_by=line_by, x_name="d")
    ds_all = sorted({int(p.x) for p in pts})
    extra = []
    if optimum:
        (line,) = ax.plot(
            ds_all,
            ds_all,
            color=names.INK["primary"],
            linestyle="--",
            linewidth=1.0,
            zorder=1,
            label=r"$d_{\mathrm{eff}}=d$",
        )
        extra.append(line)
    ax.set_xticks(ds_all)
    ax.set_xlabel("Code distance $d$")
    ax.set_ylabel(r"Effective distance $d_{\mathrm{eff}}$")
    ax.set_title(names.composition_label(composition), fontsize="medium")
    if legend:
        split_legend(ax, drawn, extra=extra, fontsize="small")
    return fig


# ------------------------------------------------------------------------------------------------
# Distance scaling
# ------------------------------------------------------------------------------------------------


def distance_scaling(
    ds: Dataset,
    *,
    results: Sequence[DistanceScaling] | None = None,
    ratio: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
    method: Method = "wls",
    min_errors: int | None = None,
    ax: Axes | None = None,
    legend: bool = True,
) -> Figure:
    """Per-round rate against ``d`` at fixed ``p`` (one panel per composition) with the fits and
    their ``Λ`` (95 % interval) in the legend.

    ``ratio = (a, b)`` (``select`` criteria): an arrow from selection ``a`` to ``b`` at their
    largest common distance in each panel, labelled with ``ε_a / ε_b`` and its 95 % interval.
    """
    if results is None:
        results = fit_distance_scaling_groups(
            ds, ("series", "p"), method=method, min_errors=min_errors
        )
    infos = series_info(ds)
    panels: dict[str | None, list[DistanceScaling]] = {}
    for res in results:
        panels.setdefault(info_for(infos, res.key).composition, []).append(res)
    if not panels:
        raise ValueError("no records to plot")
    if ax is not None:
        if len(panels) != 1:
            raise ValueError("one composition per axes")
        fig, axes = axes_or_new(ax)[0], np.array([[ax]])
    else:
        rows, cols = grid_shape(len(panels), 2)
        fig, axes = new_figure(rows, cols)
    keys = sorted(panels, key=lambda c: (names.loss_contribution(c) or 0.0, str(c)))
    for panel, comp in zip(axes.flat, keys, strict=False):
        _scaling_panel(panel, ds, infos, panels[comp], comp, ratio, legend)
    for panel in list(axes.flat)[len(keys) :]:
        panel.set_visible(False)
    return fig


def _scaling_panel(
    ax: Axes,
    ds: Dataset,
    infos: Mapping[str, SeriesInfo],
    results: Sequence[DistanceScaling],
    composition: str | None,
    ratio: tuple[Mapping[str, Any], Mapping[str, Any]] | None,
    legend: bool,
) -> None:
    order = sorted(results, key=lambda r: (display_order(info_for(infos, r.key)), r.p or 0.0))
    ps = sorted({r.p for r in order if r.p is not None})
    all_d: set[int] = set()
    for res in order:
        info = info_for(infos, res.key)
        recs = ds.select(series=info.series, p=res.p).sorted("d")
        pr = per_round(recs)
        d = recs.column("d")
        all_d.update(int(v) for v in d)
        label = info.label if len(ps) == 1 else f"{info.label}, $p={res.p:g}$"
        if res.fit is not None:
            lo, hi = res.lam_ci()
            label += rf": $\Lambda={res.lam:.2f}$ [{lo:.2f}, {hi:.2f}]"
        ok = recs.column("E") > 0
        ax.errorbar(
            d[ok],
            pr.eps[ok],
            yerr=interval_yerr(pr.eps[ok], pr.lo[ok], pr.hi[ok]),
            color=info.color,
            marker=info.marker,
            markersize=7,
            linestyle="none",
            capsize=3,
            elinewidth=1.0,
            label=label,
        )
        if res.fit is not None:
            grid = np.linspace(d.min(), d.max(), 50)
            ax.plot(
                grid,
                np.exp(res.fit.predict(grid)),
                color=info.color,
                linestyle=info.linestyle,
                linewidth=1.2,
                alpha=0.8,
            )
    if ratio is not None:
        _ratio_arrow(ax, ds.select(series=[info_for(infos, r.key).series for r in order]), ratio)
    ax.set_yscale("log")
    plain_log_axis(ax.yaxis)
    ax.set_xticks(sorted(all_d))
    ax.set_xlabel("Code distance $d$")
    ax.set_ylabel("Logical error rate per round")
    title = names.composition_label(composition) if composition else ""
    if len(ps) == 1:
        title += f"{', ' if title else ''}$p={ps[0]:g}$"
    ax.set_title(title, fontsize="medium")
    if legend:  # below the axes: the curves fill the panel diagonally
        ax.legend(fontsize="small", loc="upper center", bbox_to_anchor=(0.5, -0.16))


def _ratio_arrow(ax: Axes, ds: Dataset, ratio: tuple[Mapping[str, Any], Mapping[str, Any]]) -> None:
    a_all, b_all = ds.select(**dict(ratio[0])), ds.select(**dict(ratio[1]))
    common = sorted(set(a_all.unique("d")) & set(b_all.unique("d")))
    if not common:
        return
    d = common[-1]
    a_recs, b_recs = a_all.select(d=d), b_all.select(d=d)
    if len(a_recs) != 1 or len(b_recs) != 1:
        raise ValueError(f"ratio selections must match one record each at d={d}")
    a, b = a_recs[0], b_recs[0]
    cmp = compare_records(a, b, per_round=True)
    ya, yb = float(per_round(a).eps[0]), float(per_round(b).eps[0])
    x = d + 0.15
    ax.annotate(
        "",
        xy=(x, yb),
        xytext=(x, ya),
        arrowprops={"arrowstyle": "->", "color": names.INK["primary"], "lw": 1.5},
    )
    lo, hi = cmp.ci
    ax.text(
        x + 0.2,
        float(np.sqrt(ya * yb)),
        f"{cmp.value:.1f}×\n[{lo:.1f}, {hi:.1f}]",
        va="center",
        ha="left",
        fontsize="small",
    )
    left, right = ax.get_xlim()
    ax.set_xlim(left, max(right, x + 1.6))
