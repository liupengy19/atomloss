"""Shared pieces of the figure functions: figures and panels, series descriptions, lines, legends.

Figures are built with the object-oriented API (``matplotlib.figure.Figure``, constrained layout),
never through ``pyplot``: no global figure state, no GUI backend, nothing to close. Error bars are
95 % intervals throughout (Wilson intervals of the rates mapped to per-round rates, z = 1.96 times
the standard error of fitted slopes, bootstrap percentile intervals of thresholds).
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from atomloss.plotting import names

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from atomloss.analysis import Dataset, Record

__all__ = [
    "BOUND_RING",
    "DEFAULT_LINE_BY",
    "LinePoint",
    "SeriesInfo",
    "axes_or_new",
    "clip_ylim",
    "display_order",
    "distance_colors",
    "draw_lines",
    "figure_of",
    "grid_shape",
    "hollow_note",
    "info_for",
    "interval_yerr",
    "new_figure",
    "panel_label",
    "plain_log_axis",
    "result_rows",
    "save_figure",
    "series_info",
    "split_legend",
    "unique_one",
]

# Columns of SeriesInfo that identify one line of a summary plot (points: one per series).
DEFAULT_LINE_BY: Final = ("decoder_type", "envelope", "decoder", "code")
MAX_PANELS: Final = 48
BOUND_RING: Final = "fit-on-a-bound"  # gid of the rings around flagged points
_RING_SIZE: Final = 13.0


# ------------------------------------------------------------------------------------------------
# Series descriptions
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SeriesInfo:
    """What a series is, for labels and styling (taken from its first record)."""

    series: str
    setup: str
    decoder: str
    decoder_type: str | None
    envelope: str | None
    variant: str
    experiment: str
    code: str  # names.code_key
    composition: str | None  # meta tag, or derived from pauli_loss_mix noise multipliers
    loss: float | None  # loss share of the composition
    campaign: str | None
    orders: str  # "x_order/z_order"
    rng_layout: int  # sample layout of the series' results (atomloss.analysis.dataset)
    distances: tuple[int, ...] = field(default=())

    @classmethod
    def of(cls, records: Sequence[Record]) -> SeriesInfo:
        rec = records[0]
        composition = rec.get("composition")
        if not isinstance(composition, str) or names.parse_composition(composition) is None:
            composition = names.pauli_loss_composition(rec.noise)
        campaign = rec.get("campaign")
        return cls(
            series=rec.series,
            setup=rec.setup,
            decoder=rec.decoder,
            decoder_type=rec.decoder_type,
            envelope=rec.envelope,
            variant=rec.variant,
            experiment=rec.experiment,
            code=names.code_key(rec.variant, rec.experiment, rec.noise),
            composition=composition,
            loss=names.loss_contribution(composition),
            campaign=campaign if isinstance(campaign, str) else None,
            orders=f"{rec.x_order}/{rec.z_order}",
            rng_layout=rec.rng_layout,
            distances=tuple(sorted({r.d for r in records})),
        )

    def get(self, key: str) -> Any:
        return getattr(self, key)

    @property
    def decoder_name(self) -> str:
        """Paper name of the decoder type (and envelope); the config label is left out."""
        return names.decoder_name(self.decoder_type, self.envelope)

    @property
    def code_name(self) -> str:
        return names.code_name(self.code)

    @property
    def color(self) -> str:
        return names.decoder_color(self.decoder_type)

    @property
    def marker(self) -> str:
        return names.code_marker(self.code)

    @property
    def linestyle(self) -> str:
        return names.decoder_linestyle(self.decoder_type)

    @property
    def label(self) -> str:
        """``Envelope-MLE, Mid-SWAP``."""
        return f"{self.decoder_name}, {self.code_name}"

    def title(self) -> str:
        """``Envelope-MLE, Mid-SWAP, η = 0.5``."""
        parts = [self.label]
        if self.composition:
            parts.append(names.composition_label(self.composition))
        return ", ".join(parts)


def series_info(ds: Dataset) -> dict[str, SeriesInfo]:
    """:class:`SeriesInfo` of every series of ``ds``."""
    by_series: dict[str, list[Record]] = {}
    for rec in ds:
        by_series.setdefault(rec.series, []).append(rec)
    return {key: SeriesInfo.of(recs) for key, recs in by_series.items()}


def result_rows(ds: Dataset, results: Iterable[Any]) -> list[dict[str, Any]]:
    """Rows of analysis results keyed by ``series`` (``row()``), led by the display columns of
    the series: decoder type and name, code key and name, composition, loss share, campaign."""
    infos = series_info(ds)
    rows = []
    for res in results:
        info = info_for(infos, res.key)
        rows.append(
            {
                "decoder_type": info.decoder_type,
                "decoder_name": info.decoder_name,
                "code": names.code_dir(info.code),
                "code_name": info.code_name,
                "composition": info.composition,
                "loss": info.loss,
                "campaign": info.campaign,
                **res.row(),
            }
        )
    return rows


def unique_one(values: Iterable[Any], what: str) -> Any:
    """The single distinct value of ``values``; ``ValueError`` naming ``what`` otherwise."""
    distinct = sorted(set(values), key=str)
    if len(distinct) != 1:
        found = ", ".join(map(str, distinct)) or "none"
        raise ValueError(f"expected one {what}, found {found}; narrow the selection")
    return distinct[0]


# ------------------------------------------------------------------------------------------------
# Figures and panels
# ------------------------------------------------------------------------------------------------


def grid_shape(n: int, max_cols: int = 4) -> tuple[int, int]:
    """``(rows, cols)`` of a balanced grid of ``n`` panels (at most ``max_cols`` columns; 4
    panels in 3 columns are 2 × 2, not 3 + 1)."""
    if n < 1:
        raise ValueError("nothing to plot")
    if n > MAX_PANELS:
        raise ValueError(f"{n} panels is too many (at most {MAX_PANELS}); narrow the selection")
    rows = math.ceil(n / max_cols)
    return rows, math.ceil(n / rows)


def new_figure(
    nrows: int = 1,
    ncols: int = 1,
    *,
    panel: tuple[float, float] | None = None,
    sharex: bool = False,
    sharey: bool = False,
) -> tuple[Figure, np.ndarray]:
    """A figure with an ``nrows × ncols`` array of axes (always 2-D) and constrained layout.

    ``panel`` is the size of one panel in inches (default: ``figure.figsize`` for a single
    panel, 0.8 of it per panel in a grid).
    """
    import matplotlib
    from matplotlib.figure import Figure

    if panel is None:
        w, h = (float(v) for v in matplotlib.rcParams["figure.figsize"])
        panel = (w, h) if nrows * ncols == 1 else (0.8 * w, 0.8 * h)
    fig = Figure(figsize=(panel[0] * ncols, panel[1] * nrows), layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False, sharex=sharex, sharey=sharey)
    return fig, np.asarray(axes)


FIGURE_FORMATS: Final = ("pdf", "png", "svg", "eps", "ps", "jpg", "jpeg", "tif", "tiff", "webp")


def save_figure(fig: Figure, path: str | os.PathLike[str], *, dpi: float | None = None) -> None:
    """Save ``fig`` atomically; the format is the file suffix."""
    from atomloss.util.atomic import atomic_open

    fmt = Path(path).suffix.lower().lstrip(".")
    if fmt not in FIGURE_FORMATS:
        raise ValueError(
            f"unsupported figure format {fmt!r}; use one of {', '.join(FIGURE_FORMATS)}"
        )
    kwargs: dict[str, Any] = {} if dpi is None else {"dpi": dpi}  # default: savefig.dpi
    with atomic_open(path, "wb") as f:
        fig.savefig(f, format=fmt, **kwargs)


def figure_of(ax: Axes) -> Figure:
    fig = ax.get_figure(root=True)
    if fig is None:
        raise ValueError("axes without a figure")
    return fig  # pyright: ignore[reportReturnType]


def axes_or_new(ax: Axes | None) -> tuple[Figure, Axes]:
    """``(figure, ax)``: the given axes, or a new single-panel figure."""
    if ax is not None:
        return figure_of(ax), ax
    fig, axes = new_figure()
    return fig, axes[0, 0]


def panel_label(ax: Axes, text: str) -> None:
    """Bold panel tag (``a)``) above the top-left corner of the axes."""
    ax.text(0.0, 1.02, text, transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


def distance_colors(decoder_type: str | None, distances: Iterable[int]) -> dict[int, Any]:
    """Colour per code distance: the decoder's hue, darker for larger distances (positions
    fixed by the distance range, so a distance keeps its colour when others are left out)."""
    import matplotlib

    ds = sorted(set(distances))
    cmap = matplotlib.colormaps[names.DISTANCE_CMAPS.get(decoder_type or "", "Greys")]
    if len(ds) == 1:
        return {ds[0]: cmap(0.8)}
    lo, hi = ds[0], ds[-1]
    return {d: cmap(0.42 + 0.53 * (d - lo) / (hi - lo)) for d in ds}


def interval_yerr(y: Any, lo: Any, hi: Any) -> np.ndarray:
    """``yerr`` (2 × n, non-negative, nan -> 0) of intervals ``[lo, hi]`` around ``y``."""
    ya, la, ha = (np.asarray(v, dtype=np.float64) for v in (y, lo, hi))
    err = np.stack([ya - la, ha - ya])
    return np.where(np.isfinite(err), np.maximum(err, 0.0), 0.0)


def clip_ylim(ax: Axes, y: Any, lo: Any, hi: Any, *, reach: float = 0.35) -> None:
    """y range of the points ``y`` with intervals ``[lo, hi]``: an interval may extend it by at
    most ``reach`` of the spread of the points, so an uninformative point (e.g. a per-round rate
    near ``P = 1/2`` whose interval reaches 0.5) does not flatten the others; its bar runs off."""
    ya, la, ha = (np.asarray(v, dtype=np.float64).ravel() for v in (y, lo, hi))
    ok = np.isfinite(ya)
    if not ok.any():
        return
    top, bottom = float(ya[ok].max()), float(ya[ok].min())
    spread = top - bottom or 0.1 * abs(top) or 1.0
    upper = min(float(np.nanmax(np.where(ok, ha, top))), top + reach * spread)
    lower = max(float(np.nanmin(np.where(ok, la, bottom))), bottom - reach * spread)
    pad = 0.05 * (max(upper, top) - min(lower, bottom))
    ax.set_ylim(min(lower, bottom) - pad, max(upper, top) + pad)


def plain_log_axis(axis: Any, values: Sequence[float] | None = None) -> None:
    """Readable ticks on a log axis spanning little more than a decade: ticks at ``values``
    (when 2–6 are given) or at 1, 2, 5 × 10^k, labelled as plain numbers; wider axes keep the
    default ``10^k`` labels."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    def fmt(v: float, _: Any) -> str:
        return f"{v:.3g}"

    if values is not None and 2 <= len(set(values)) <= 6:
        axis.set_major_locator(FixedLocator(sorted(set(values))))
        axis.set_major_formatter(FuncFormatter(fmt))
        axis.set_minor_formatter(NullFormatter())
        return
    lo, hi = axis.get_view_interval()
    if lo > 0 and hi / lo < 30:
        subs: tuple[float, ...] = (1.0, 2.0, 5.0)
        decades = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
        if sum(lo <= s * 10.0**k <= hi for k in decades for s in subs) < 2:  # a narrow axis
            subs = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0)
        axis.set_major_locator(LogLocator(subs=subs))
        axis.set_major_formatter(FuncFormatter(fmt))
        axis.set_minor_formatter(NullFormatter())


# ------------------------------------------------------------------------------------------------
# Summary lines: one point per series, joined across series that differ only in x
# ------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LinePoint:
    """One plotted point of a summary line."""

    info: SeriesInfo
    x: float
    y: float
    lo: float  # 95 % interval
    hi: float
    hollow: bool = False  # flagged (e.g. a fit on a bound)


def _line_key(info: SeriesInfo, line_by: Sequence[str]) -> tuple[Any, ...]:
    return tuple(info.get(k) for k in line_by)


def _decoder_rank(info: SeriesInfo) -> tuple[int, str]:
    order = names.DECODER_ORDER
    t = info.decoder_type or ""
    return (order.index(t) if t in order else len(order), info.decoder_name)


def _code_rank(code: str) -> tuple[int, str]:
    keys = list(names.CODE_MARKERS)
    return (keys.index(code) if code in keys else len(keys), code)


def display_order(info: SeriesInfo) -> tuple[Any, ...]:
    """Sort key of series in legends: decoder in paper order, then code."""
    return (_decoder_rank(info), _code_rank(info.code))


def draw_lines(
    ax: Axes,
    points: Iterable[LinePoint],
    *,
    line_by: Sequence[str] = DEFAULT_LINE_BY,
    x_name: str = "x",
    connect: bool = True,
) -> list[SeriesInfo]:
    """Draw the points as lines (colour: decoder, marker: code, line style: decoder family),
    one line per distinct ``line_by`` value, sorted by x, with interval error bars.

    Returns the :class:`SeriesInfo` of one point per line (for :func:`split_legend`). Two points
    of a line at the same x raise ``ValueError``: the selection holds two series that differ in
    something ``line_by`` does not resolve.
    """
    lines: dict[tuple[Any, ...], list[LinePoint]] = {}
    for pt in points:
        lines.setdefault(_line_key(pt.info, line_by), []).append(pt)
    drawn: list[SeriesInfo] = []
    order = sorted(
        lines, key=lambda k: (_decoder_rank(lines[k][0].info), _code_rank(lines[k][0].info.code))
    )
    for key in order:
        pts = sorted(lines[key], key=lambda p: p.x)
        for a, b in pairwise(pts):
            if a.x == b.x:
                hint = (
                    f" (results of rng_layout {a.info.rng_layout} and {b.info.rng_layout}: e.g. "
                    f"select rng_layout={a.info.rng_layout})"
                    if a.info.rng_layout != b.info.rng_layout
                    else ""
                )
                raise ValueError(
                    f"two series of line {a.info.label} at {x_name}={a.x:g} "
                    f"(series {a.info.series} and {b.info.series}); narrow the selection{hint}"
                )
        info = pts[0].info
        x = np.array([p.x for p in pts])
        y = np.array([p.y for p in pts])
        yerr = interval_yerr(y, [p.lo for p in pts], [p.hi for p in pts])
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            color=info.color,
            linestyle=info.linestyle if connect else "none",
            marker="none",
            capsize=3,
            elinewidth=1.0,
            zorder=2,
        )
        hollow = np.array([p.hollow for p in pts])
        # Flagged points: an empty (white) face, which unfilled markers such as Mid-SWAP's 'x'
        # do not have, so also a ring around them (BOUND_RING; see hollow_note).
        for mask, face in ((~hollow, info.color), (hollow, "white")):
            if mask.any():
                ax.plot(
                    x[mask],
                    y[mask],
                    linestyle="none",
                    marker=info.marker,
                    color=info.color,
                    markerfacecolor=face,
                    markersize=7,
                    zorder=3,
                )
        if hollow.any():
            ax.plot(
                x[hollow],
                y[hollow],
                linestyle="none",
                marker="o",
                markersize=_RING_SIZE,
                markerfacecolor="none",
                markeredgecolor=info.color,
                markeredgewidth=1.0,
                zorder=3,
                gid=BOUND_RING,
            )
        drawn.append(info)
    return drawn


def split_legend(
    ax: Axes,
    infos: Iterable[SeriesInfo],
    *,
    loc: str = "best",
    extra: Sequence[Artist] = (),
    decoders: bool = True,
    codes: bool = True,
    **kwargs: Any,
) -> None:
    """Legend with one entry per decoder (colour and line style) and one per code (marker)."""
    from matplotlib.lines import Line2D

    infos = list(infos)
    handles: list[Artist] = []
    if decoders:
        seen: dict[str, SeriesInfo] = {}
        for info in sorted(infos, key=_decoder_rank):
            seen.setdefault(info.decoder_name, info)
        handles += [
            Line2D([0], [0], color=i.color, linestyle=cast(Any, i.linestyle), label=name)
            for name, i in seen.items()
        ]
    if codes:
        code_seen = sorted({i.code for i in infos}, key=_code_rank)
        handles += [
            Line2D(
                [0],
                [0],
                color=names.INK["primary"],
                marker=names.code_marker(c),
                linestyle="none",
                label=names.code_name(c),
            )
            for c in code_seen
        ]
    handles += list(extra)
    if handles:
        ax.legend(handles=handles, loc=cast(Any, loc), **kwargs)


def hollow_note() -> Artist:
    """Legend entry explaining the rings around flagged points."""
    from matplotlib.lines import Line2D

    return Line2D(
        [0],
        [0],
        color=names.INK["secondary"],
        marker="o",
        markersize=_RING_SIZE * 0.8,
        markerfacecolor="none",
        markeredgewidth=1.0,
        linestyle="none",
        label="fit on a bound",
    )


def info_for(infos: Mapping[str, SeriesInfo], key: Mapping[str, Any]) -> SeriesInfo:
    """The :class:`SeriesInfo` of an analysis result keyed by ``series``."""
    series = key.get("series")
    if series is None:
        raise ValueError("analysis results must be grouped by 'series' to be plotted")
    if series not in infos:
        raise ValueError(f"series {series} of the results is not in the dataset plotted")
    return infos[series]
