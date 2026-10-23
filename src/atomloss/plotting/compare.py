"""Decoder comparison: the error-rate ratio ``A / B`` of two selections with 95 % intervals.

Records are matched by :func:`atomloss.analysis.compare` (default on ``setup``, ``d``, ``p``);
the interval uses the paired covariance (and the comparison counts as paired) when both decoders
decoded the same shots, i.e. come from one multi-decoder result file. Two layouts:

- ``x="p"``: one panel per setup (code and composition), the ratio against ``p`` per distance;
- ``x="composition"``: one panel per distance, the ratio against the loss contribution at one
  point of each grid (``p_index``; default the middle of the grid, where the campaign grids are
  centred), one line per code.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from atomloss.analysis import Dataset, compare
from atomloss.plotting import names
from atomloss.plotting.common import (
    LinePoint,
    distance_colors,
    draw_lines,
    grid_shape,
    interval_yerr,
    new_figure,
    plain_log_axis,
    series_info,
    split_legend,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from atomloss.analysis import Comparison

__all__ = ["decoder_ratios", "ratio_label"]

Selection = Mapping[str, Any] | str


def ratio_label(a: Comparison) -> str:
    """``Envelope-MLE / Average-MLE`` of a comparison."""
    na = names.decoder_name(a.a.decoder_type, a.a.envelope)
    nb = names.decoder_name(a.b.decoder_type, a.b.envelope)
    return f"{na} / {nb}"


def decoder_ratios(
    ds: Dataset,
    a: Selection,
    b: Selection,
    *,
    on: Sequence[str] = ("setup", "d", "p"),
    per_round: bool = False,
    x: Literal["p", "composition"] = "p",
    d: int | Sequence[int] | None = None,
    p_index: int | None = None,
    comparisons: Sequence[Comparison] | None = None,
) -> Figure:
    """Ratio of the (whole-circuit, or ``per_round``) error rates of selection ``a`` to ``b``.

    ``a`` / ``b`` are ``select`` criteria or a decoder label. ``d`` restricts the distances.
    ``comparisons`` (from :func:`atomloss.analysis.compare`) skip the matching.
    """
    if comparisons is None:
        comparisons = compare(ds, a, b, on=on, per_round=per_round)
    cmps = list(comparisons)
    if d is not None:
        wanted = {d} if isinstance(d, int) else set(d)
        cmps = [c for c in cmps if c.a.d in wanted]
    if not cmps:
        raise ValueError("no matched records to compare")
    if x == "p":
        return _by_p(cmps)
    if x == "composition":
        return _by_composition(ds, cmps, p_index)
    raise ValueError(f"unknown x {x!r}; expected 'p' or 'composition'")


def _unity(ax: Axes) -> None:
    ax.axhline(1.0, color=names.INK["muted"], linewidth=1.0, zorder=1)


def _ylabel(cmps: Sequence[Comparison]) -> str:
    return "Per-round rate ratio" if cmps[0].per_round else "Logical error rate ratio"


def _ratio_scale(ax: Axes, cmps: Sequence[Comparison]) -> None:
    """Log scale only when the ratios span more than a factor of 10."""
    values = [c.value for c in cmps if math.isfinite(c.value) and c.value > 0]
    if values and max(values) / min(values) > 10.0:
        ax.set_yscale("log")
        plain_log_axis(ax.yaxis)


def _by_p(cmps: Sequence[Comparison]) -> Figure:
    from matplotlib.lines import Line2D

    infos = series_info(_records(cmps))
    panels: dict[str, list[Comparison]] = {}
    for c in cmps:
        panels.setdefault(c.a.setup, []).append(c)
    rows, cols = grid_shape(len(panels), 3)
    fig, axes = new_figure(rows, cols)
    distances = sorted({c.a.d for c in cmps})
    # Points of different distances at one p are spread apart a little (log x).
    dodge = {d: 1.0 + 0.006 * (k - (len(distances) - 1) / 2) for k, d in enumerate(distances)}
    for k, (ax, (_, group)) in enumerate(
        zip(
            axes.flat,
            sorted(panels.items(), key=lambda kv: _setup_rank(infos[kv[1][0].a.series])),
            strict=False,
        )
    ):
        info = infos[group[0].a.series]
        colors = distance_colors(info.decoder_type, distances)
        for dist in sorted({c.a.d for c in group}):
            pts = sorted((c for c in group if c.a.d == dist), key=lambda c: c.a.p)
            p = np.array([c.a.p for c in pts])
            v = np.array([c.value for c in pts])
            lo = np.array([c.ci[0] for c in pts])
            hi = np.array([c.ci[1] for c in pts])
            ok = np.isfinite(v) & (v > 0)
            ax.errorbar(
                p[ok] * dodge[dist],
                v[ok],
                yerr=interval_yerr(v[ok], lo[ok], hi[ok]),
                color=colors[dist],
                marker=info.marker,
                linestyle="-",
                capsize=3,
                elinewidth=1.0,
                label=f"$d={dist}$",
            )
        _unity(ax)
        ax.set_xscale("log")
        plain_log_axis(ax.xaxis, sorted({c.a.p for c in group}))
        _ratio_scale(ax, cmps)  # one scale for all panels
        ax.set_xlabel("Physical error rate $p$")
        ax.set_ylabel(_ylabel(group))
        title = info.code_name
        if info.composition:
            title += f", {names.composition_label(info.composition)}"
        ax.set_title(title, fontsize="medium")
        if k == 0:  # one legend of every distance (colour) for all panels
            ax.legend(
                handles=[
                    Line2D([0], [0], color=colors[d], marker=info.marker, label=f"$d={d}$")
                    for d in distances
                ],
                fontsize="small",
            )
    for ax in list(axes.flat)[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(ratio_label(cmps[0]))
    return fig


def _setup_rank(info: Any) -> tuple[Any, ...]:
    return (info.code, info.loss if info.loss is not None else -1.0, info.composition or "")


def _records(cmps: Sequence[Comparison]) -> Dataset:
    return Dataset([c.a for c in cmps] + [c.b for c in cmps])


def _by_composition(ds: Dataset, cmps: Sequence[Comparison], p_index: int | None) -> Figure:
    infos = series_info(_records(cmps))
    grid_size: dict[str, int] = {}
    for rec in ds.select(series=sorted({c.a.series for c in cmps})):
        grid_size[rec.series] = max(grid_size.get(rec.series, 0), rec.p_index + 1)
    chosen = []
    for c in cmps:
        want = p_index if p_index is not None else (grid_size.get(c.a.series, 1) - 1) // 2
        if c.a.p_index == want:
            chosen.append(c)
    if not chosen:
        raise ValueError(f"no comparison at p_index={p_index}")
    distances = sorted({c.a.d for c in chosen})
    rows, cols = grid_shape(len(distances), 3)
    fig, axes = new_figure(rows, cols)
    drawn = []
    for ax, dist in zip(axes.flat, distances, strict=False):
        pts = []
        for c in chosen:
            if c.a.d != dist:
                continue
            info = infos[c.a.series]
            if info.loss is None:
                raise ValueError(f"{info.label} has no composition pX_lY")
            lo, hi = c.ci
            pts.append(LinePoint(info, info.loss, c.value, lo, hi))
        drawn += draw_lines(ax, pts, line_by=("decoder_type", "code"), x_name="loss contribution")
        _unity(ax)
        _ratio_scale(ax, chosen)  # one scale for all panels
        ax.set_xlabel(r"Loss contribution $\eta$")
        ax.set_ylabel(_ylabel(chosen))
        where = "middle of each p grid" if p_index is None else f"p_index={p_index}"
        ax.set_title(f"$d={dist}$ ({where})", fontsize="medium")
    split_legend(axes.flat[0], drawn, decoders=False, fontsize="small")  # codes of all panels
    for ax in list(axes.flat)[len(distances) :]:
        ax.set_visible(False)
    fig.suptitle(ratio_label(chosen[0]))
    return fig
