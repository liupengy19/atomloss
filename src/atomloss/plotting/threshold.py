"""Threshold figures: ``p_c`` against the loss contribution, and the scaling collapse.

Both use :func:`atomloss.analysis.threshold` (one collapse fit ``ε = a + b x + c x²``,
``x = (p − p_c) d^{1/ν}``, per series; a separate ``_d9`` run of the same configuration is the same
series), or fits computed beforehand and passed as ``fits``. Threshold error bars are the
bootstrap 95 % percentile intervals (``±1.96 σ`` from the Jacobian when ``bootstrap = 0``); fits
with ``p_c`` or ``ν`` on a bound are drawn with an empty face and a ring.

:func:`write_thresholds` writes the fits as a table: ``.toml`` in the ``atomloss.thresholds/1``
layout that ``atomloss gen`` specs look up (``[<decoder type>.<code dir>] "<composition>" =
{ pc, pc_err, ... }``), ``.csv`` / ``.json`` as flat rows.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from atomloss.analysis import Dataset, per_round, per_round_se, threshold, write_rows
from atomloss.plotting import names
from atomloss.plotting.common import (
    DEFAULT_LINE_BY,
    LinePoint,
    axes_or_new,
    clip_ylim,
    distance_colors,
    draw_lines,
    hollow_note,
    info_for,
    interval_yerr,
    new_figure,
    panel_label,
    result_rows,
    series_info,
    split_legend,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from atomloss.analysis import CollapseFit, ThresholdFit
    from atomloss.plotting.common import SeriesInfo

__all__ = [
    "THRESHOLDS_SCHEMA",
    "collapse",
    "fit_thresholds",
    "threshold_rows",
    "threshold_table",
    "threshold_vs_composition",
    "write_thresholds",
]

THRESHOLDS_SCHEMA = "atomloss.thresholds/1"
MapFn = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]


def fit_thresholds(
    ds: Dataset,
    *,
    distances: Sequence[int] | None = None,
    min_errors: int = 1,
    bootstrap: int = 200,
    seed: int = 0,
    map_fn: MapFn = map,
) -> list[ThresholdFit]:
    """:func:`atomloss.analysis.threshold` per series (the grouping every figure here needs)."""
    return threshold(
        ds,
        ("series",),
        distances=distances,
        min_errors=min_errors,
        bootstrap=bootstrap,
        seed=seed,
        map_fn=map_fn,
    )


def threshold_vs_composition(
    ds: Dataset,
    *,
    fits: Sequence[ThresholdFit] | None = None,
    distances: Sequence[int] | None = None,
    min_errors: int = 1,
    bootstrap: int = 200,
    seed: int = 0,
    map_fn: MapFn = map,
    line_by: Sequence[str] = DEFAULT_LINE_BY,
    ax: Axes | None = None,
    legend: bool = True,
) -> Figure:
    """Threshold ``p_c`` (%) of every series against its loss contribution ``η``; lines join the
    compositions of one decoder and code. ``fits`` (from :func:`fit_thresholds` on ``ds``) skip
    the fitting."""
    if fits is None:
        fits = fit_thresholds(
            ds,
            distances=distances,
            min_errors=min_errors,
            bootstrap=bootstrap,
            seed=seed,
            map_fn=map_fn,
        )
    infos = series_info(ds)
    points = []
    for res in fits:
        if res.fit is None:
            continue
        info = info_for(infos, res.key)
        f = res.fit
        points.append(
            LinePoint(
                info=info,
                x=_loss(info),
                y=100.0 * f.pc,
                lo=100.0 * f.pc_ci[0],
                hi=100.0 * f.pc_ci[1],
                hollow=f.at_bound,
            )
        )
    if not points:
        raise ValueError("no threshold fit succeeded")
    fig, ax = axes_or_new(ax)
    drawn = draw_lines(ax, points, line_by=line_by, x_name="loss contribution")
    ax.set_xlabel(r"Loss contribution $\eta$")
    ax.set_ylabel(r"Threshold $p_c$ (%)")
    if legend:
        extra = [hollow_note()] if any(p.hollow for p in points) else []
        split_legend(ax, drawn, extra=extra, fontsize="small")
    return fig


def _loss(info: SeriesInfo) -> float:
    if info.loss is None:
        raise ValueError(
            f"series {info.series} ({info.label}) has no composition pX_lY; "
            "tag it with meta.tags.composition"
        )
    return info.loss


# ------------------------------------------------------------------------------------------------
# Collapse
# ------------------------------------------------------------------------------------------------


def _usable(data: Dataset, min_errors: int) -> Dataset:
    """The points :func:`atomloss.analysis.threshold` fits (errors, failure-free shots, finite
    positive per-round error)."""
    keep = []
    for rec in data:
        sigma = float(per_round_se(rec.ler, rec.se, rec.rounds))
        if (
            max(min_errors, 1) <= rec.E
            and rec.E < rec.N
            and rec.se > 0
            and math.isfinite(sigma)
            and sigma > 0
        ):
            keep.append(rec)
    return Dataset(keep)


def collapse(
    ds: Dataset,
    *,
    fits: Sequence[ThresholdFit] | None = None,
    distances: Sequence[int] | None = None,
    min_errors: int = 1,
    bootstrap: int = 200,
    seed: int = 0,
) -> Figure:
    """Per series, two panels: a) per-round rates (%) against ``p`` (%) per distance with the
    fitted curves and ``p_c`` (shaded: its 95 % interval); b) the same rates against the scaling
    variable ``(p − p_c) d^{1/ν}`` (%) with the common quadratic. The y range follows the points:
    the interval of a point near ``P = 1/2`` (up to 50 %) runs off the axes."""
    data = ds if distances is None else ds.select(d=list(distances))
    if not len(data):
        raise ValueError("no records to plot")
    if fits is None:
        fits = fit_thresholds(data, min_errors=min_errors, bootstrap=bootstrap, seed=seed)
    by_series = {str(r.key.get("series")): r for r in fits}
    infos = series_info(data)
    groups = data.groups(("series",))
    if len(groups) > 12:
        raise ValueError(
            f"{len(groups)} series is too many for a collapse plot; narrow the selection"
        )
    fig, axes = new_figure(len(groups), 2)
    for row, group in enumerate(groups):
        series = str(group.key["series"])
        info = infos[series]
        res = by_series.get(series)
        points = _usable(group.data, min_errors)
        _collapse_row(axes[row, 0], axes[row, 1], points, info, res.fit if res else None)
        if res is None or res.fit is None:
            note = res.note if res is not None else "not fitted"
            axes[row, 1].text(
                0.5,
                0.5,
                f"no fit: {note}",
                transform=axes[row, 1].transAxes,
                ha="center",
                va="center",
            )
        if len(groups) > 1:
            axes[row, 0].set_title(info.title(), fontsize="medium")
    if len(groups) == 1:
        fig.suptitle(infos[str(groups[0].key["series"])].title())
    return fig


def _collapse_row(
    ax_raw: Axes, ax_col: Axes, points: Dataset, info: SeriesInfo, fit: CollapseFit | None
) -> None:
    colors = distance_colors(info.decoder_type, points.unique("d") or [0])
    all_pr = per_round(points)
    for d in points.unique("d"):
        recs = points.select(d=d).sorted("p")
        p = recs.column("p")
        pr = per_round(recs)
        yerr = 100.0 * interval_yerr(pr.eps, pr.lo, pr.hi)
        style: dict[str, Any] = {
            "color": colors[d],
            "marker": info.marker,
            "linestyle": "none",
            "capsize": 3,
            "elinewidth": 1.0,
            "label": f"$d={d}$",
        }
        ax_raw.errorbar(100.0 * p, 100.0 * pr.eps, yerr=yerr, **style)
        if fit is None:
            continue
        grid = np.linspace(p.min(), p.max(), 200)
        ax_raw.plot(100.0 * grid, 100.0 * fit.predict(grid, d), color=colors[d], linewidth=1.2)
        x = 100.0 * (p - fit.pc) * float(d) ** (1.0 / fit.nu)  # in % like p
        ax_col.errorbar(x, 100.0 * pr.eps, yerr=yerr, **style)
    for ax in (ax_raw, ax_col):  # points near P = 1/2 have intervals up to 50 %
        clip_ylim(ax, 100.0 * all_pr.eps, 100.0 * all_pr.lo, 100.0 * all_pr.hi)
    ax_raw.set_xlabel("Physical error rate $p$ (%)")
    ax_raw.set_ylabel("Logical error rate per round (%)")
    ax_col.set_xlabel(r"$(p-p_c)\,d^{1/\nu}$ (%)")
    ax_col.set_ylabel("Logical error rate per round (%)")
    for ax, tag in ((ax_raw, "a)"), (ax_col, "b)")):
        panel_label(ax, tag)
    if fit is None:
        ax_raw.legend(fontsize="small", loc="upper left")
        return
    ink = names.INK["secondary"]
    ax_raw.axvspan(100.0 * fit.pc_ci[0], 100.0 * fit.pc_ci[1], color=ink, alpha=0.12, lw=0)
    ax_raw.axvline(
        100.0 * fit.pc,
        color=ink,
        linestyle="--",
        linewidth=1.0,
        label=rf"$p_c={100 * fit.pc:.3f}\%$",
    )
    ax_raw.legend(fontsize="small", loc="upper left")  # the curves rise to the right
    lo, hi = ax_col.get_xlim()
    grid = np.linspace(lo, hi, 300) / 100.0
    ax_col.plot(
        100.0 * grid,
        100.0 * (fit.a + fit.b * grid + fit.c * grid**2),
        color=names.INK["primary"],
        linewidth=1.2,
        label="common fit",
    )
    ax_col.set_xlim(lo, hi)
    ax_col.axvline(0.0, color=names.INK["muted"], linestyle=":", linewidth=1.0)
    text = (
        rf"$p_c={100 * fit.pc:.3f}\%$ [{100 * fit.pc_ci[0]:.3f}, {100 * fit.pc_ci[1]:.3f}]"
        "\n" + rf"$\nu={fit.nu:.2f}$ [{fit.nu_ci[0]:.2f}, {fit.nu_ci[1]:.2f}]"
        "\n" + rf"$\chi^2/\mathrm{{dof}}={fit.chi2_red:.2f}$"
    )
    if fit.at_bound:
        text += "\n(on a fit bound)"
    ax_col.text(0.06, 0.9, text, transform=ax_col.transAxes, va="top", fontsize="small")


# ------------------------------------------------------------------------------------------------
# Thresholds table
# ------------------------------------------------------------------------------------------------


def threshold_rows(ds: Dataset, fits: Sequence[ThresholdFit]) -> list[dict[str, Any]]:
    """Flat rows of the fits with the display columns (decoder, code, loss contribution)."""
    return result_rows(ds, fits)


def threshold_table(ds: Dataset, fits: Sequence[ThresholdFit]) -> dict[str, Any]:
    """``{decoder_type: {code dir: {composition: {pc, pc_err, ...}}}}`` of the successful fits.

    ``pc_err`` is the standard error of ``p_c`` (Jacobian, scaled by ``max(1, χ²/dof)``).
    Raises ``ValueError`` when two fits share a key (e.g. two campaigns in ``ds``).
    """
    infos = series_info(ds)
    table: dict[str, Any] = {}
    for res in fits:
        f = res.fit
        if f is None:
            continue
        info = info_for(infos, res.key)
        if info.composition is None or info.decoder_type is None:
            raise ValueError(f"series {info.series} ({info.label}) has no composition or type")
        node = table.setdefault(info.decoder_type, {}).setdefault(names.code_dir(info.code), {})
        if info.composition in node:
            raise ValueError(
                f"two threshold fits for {info.decoder_type}.{names.code_dir(info.code)}"
                f".{info.composition}; narrow the selection (e.g. one campaign)"
            )
        node[info.composition] = {
            "pc": f.pc,
            "pc_err": f.pc_se,
            "pc_lo": f.pc_ci[0],
            "pc_hi": f.pc_ci[1],
            "nu": f.nu,
            "chi2_red": f.chi2_red if math.isfinite(f.chi2_red) else 0.0,
            "distances": list(f.distances),
            "at_bound": f.at_bound,
        }
    return {
        k: {c: dict(sorted(v.items())) for c, v in sorted(t.items())}
        for k, t in sorted(table.items())
    }


def write_thresholds(
    path: str | os.PathLike[str],
    ds: Dataset,
    fits: Sequence[ThresholdFit],
    *,
    source: str = "",
) -> None:
    """Write the fits: ``.toml`` as a ``atomloss.thresholds/1`` lookup table, ``.csv`` / ``.json``
    as flat rows (:func:`threshold_rows`)."""
    path = Path(path)
    if path.suffix.lower() != ".toml":
        write_rows(path, threshold_rows(ds, fits))
        return
    import tomli_w

    from atomloss.util.atomic import write_text_atomic

    header = (
        "# Thresholds p_c (in units of the sweep parameter p) of scaling-collapse fits, per\n"
        "# decoder type, code directory and composition p{X}_l{Y}. Written by atomloss.plotting.\n"
    )
    body = {"schema": THRESHOLDS_SCHEMA, "source": source, **threshold_table(ds, fits)}
    write_text_atomic(path, header + tomli_w.dumps(body))
