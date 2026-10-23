"""Configuration cube, decoder × schedule square and configuration panels.

The eight configurations of the paper are the vertices of a cube with three binary axes, each
pointing from the baseline to the improved setting:

- decoder: Average-MLE -> Envelope-MLE;
- schedule: Swap -> Mid-SWAP (for the Meteor boundary: Meteor-Swap -> Meteor);
- order / boundary: Meteor (fixed order, boundary replenishment ancillas) -> N0/N3 (alternating
  N0/N3, Z0/Z3 order without them).

:data:`PAPER_VERTICES` maps every vertex to the ``select`` criteria of its records; any other
mapping of the eight :class:`Vertex` values works the same way. The cube and the square show the
logical error rate of each vertex at one point ``(d, p)`` and, on every edge, the error-rate ratio
start / end (how much the improvement along that axis reduces the error) with its 95 % interval
(:func:`atomloss.analysis.compare_records`; paired when the two vertices share a result file).
The panels compare the two order/boundary settings by effective distance in a 2 × 2 grid of
decoder × schedule.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from atomloss.analysis import Dataset, compare_records, per_round_rate
from atomloss.plotting import names
from atomloss.plotting.common import figure_of, new_figure
from atomloss.plotting.distance import (
    effective_distance_vs_distance,
    effective_distances,
    relative_distance_vs_composition,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from atomloss.analysis import Comparison, EffectiveDistance, Record

__all__ = [
    "AXES",
    "AXIS_COLORS",
    "PAPER_VERTICES",
    "CubeEdge",
    "Vertex",
    "configuration_cube",
    "configuration_panels",
    "cube_edges",
    "cube_records",
    "cube_rows",
    "decoder_schedule_ablation",
]


@dataclass(frozen=True, slots=True, order=True)
class Vertex:
    decoder: int  # 0: Average-MLE, 1: Envelope-MLE
    schedule: int  # 0: Swap, 1: Mid-SWAP
    protocol: int  # 0: Meteor boundary, fixed order; 1: N0/N3 alternating order

    def coords(self) -> tuple[int, int, int]:
        return (self.decoder, self.schedule, self.protocol)


AXES: Final = ("decoder", "schedule", "protocol")
AXIS_TEXT: Final = {
    "decoder": ("Average-MLE", "Envelope-MLE"),
    "schedule": ("Swap", "Mid-SWAP"),
    "protocol": ("Meteor", "N0/N3"),
}
# First three categorical slots of the validated palette (all pairs pass the CVD checks).
AXIS_COLORS: Final = {"decoder": "#2a78d6", "schedule": "#eb6834", "protocol": "#1baf7a"}
_VARIANTS: Final = {(0, 0): "METEORSWAP", (1, 0): "METEOR", (0, 1): "SWAP", (1, 1): "MIDSWAP"}
PAPER_VERTICES: Final[Mapping[Vertex, Mapping[str, Any]]] = {
    Vertex(dec, sch, prot): {
        "decoder_type": ("average_mle", "envelope_mle")[dec],
        "variant": _VARIANTS[(sch, prot)],
        "experiment": "MEMORY",
    }
    for dec in range(2)
    for sch in range(2)
    for prot in range(2)
}


def cube_records(
    ds: Dataset,
    *,
    d: int,
    p: float | None = None,
    p_index: int | None = None,
    vertices: Mapping[Vertex, Mapping[str, Any]] = PAPER_VERTICES,
) -> dict[Vertex, Record]:
    """The record of every vertex at distance ``d`` and ``p`` (or grid index ``p_index``; neither:
    the vertex must have a single point at ``d``). The vertices must share ``p``."""
    out: dict[Vertex, Record] = {}
    for vertex, criteria in vertices.items():
        sel = ds.select(d=d, **dict(criteria))
        if p is not None:
            sel = sel.select(p=lambda v, p=p: math.isclose(v, p, rel_tol=1e-6))
        elif p_index is not None:
            sel = sel.select(p_index=p_index)
        if len(sel) != 1:
            found = "; ".join(f"{r.file} [{r.decoder}] p={r.p:g}" for r in sel) or "none"
            raise ValueError(f"vertex {vertex.coords()} ({dict(criteria)}, d={d}): {found}")
        out[vertex] = sel[0]
    values = [r.p for r in out.values()]
    if any(not math.isclose(v, values[0], rel_tol=1e-6) for v in values):
        raise ValueError(f"the vertices are at different p: {sorted(set(values))}")
    return out


@dataclass(frozen=True, slots=True, eq=False)
class CubeEdge:
    """An edge from the baseline vertex ``start`` to the improved ``end`` along ``axis``."""

    axis: str  # decoder | schedule | protocol | both (the square's diagonal)
    start: Vertex
    end: Vertex
    comparison: Comparison  # start / end

    @property
    def factor(self) -> float:
        return self.comparison.value


def _rate(rec: Record, per_round: bool) -> float:
    return float(per_round_rate(rec.ler, rec.rounds)) if per_round else rec.ler


def cube_edges(records: Mapping[Vertex, Record], *, per_round: bool = False) -> list[CubeEdge]:
    """The axis-parallel edges between the given vertices (start / end ratios)."""
    edges = []
    for start in sorted(records):
        for k, axis in enumerate(AXES):
            if start.coords()[k]:
                continue
            c = list(start.coords())
            c[k] = 1
            end = Vertex(*c)
            if end in records:
                cmp = compare_records(records[start], records[end], per_round=per_round)
                edges.append(CubeEdge(axis, start, end, cmp))
    return edges


def cube_rows(
    records: Mapping[Vertex, Record], edges: Sequence[CubeEdge], *, per_round: bool = False
) -> list[dict[str, Any]]:
    """Table of the vertex rates and edge ratios (what the cube and the square print)."""
    rows: list[dict[str, Any]] = []
    for v, rec in sorted(records.items()):
        rows.append(
            {
                "kind": "vertex",
                "vertex": "".join(map(str, v.coords())),
                "decoder_type": rec.decoder_type,
                "variant": rec.variant,
                "d": rec.d,
                "p": rec.p,
                "N": rec.N,
                "E": rec.E,
                "rate": _rate(rec, per_round),
                "ler": rec.ler,
                "ci_lo": rec.ci_lo,
                "ci_hi": rec.ci_hi,
                "file": rec.file,
            }
        )
    for e in edges:
        c = e.comparison
        rows.append(
            {
                "kind": "edge",
                "axis": e.axis,
                "start": "".join(map(str, e.start.coords())),
                "end": "".join(map(str, e.end.coords())),
                "ratio": c.value,
                "ratio_lo": c.ci[0],
                "ratio_hi": c.ci[1],
                "se_log": c.se_log,
                "paired": c.paired,
            }
        )
    return rows


# ------------------------------------------------------------------------------------------------
# Drawing
# ------------------------------------------------------------------------------------------------


def _node_colors(values: Sequence[float]) -> tuple[Any, Any]:
    """Neutral sequential colour scale over the vertex rates (log): darker = worse."""
    import matplotlib
    from matplotlib.colors import LogNorm

    lo, hi = min(values), max(values)
    if not hi > lo:
        hi = lo * 1.0001 if lo > 0 else 1.0
    norm = LogNorm(vmin=lo, vmax=hi)
    cmap = matplotlib.colormaps["Greys"]
    return norm, lambda v: cmap(0.12 + 0.68 * float(norm(v)))


def _node(ax: Axes, xy: Any, value: float, color: Any, size: float) -> None:
    r, g, b, _ = color
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    ax.scatter(
        [xy[0]],
        [xy[1]],
        s=size,
        color=[color],
        edgecolor=names.INK["primary"],
        linewidth=1.2,
        zorder=3,
    )
    ax.text(
        xy[0],
        xy[1],
        _percent(value),
        color="black" if luminance > 0.55 else "white",
        fontsize="small",
        fontweight="bold",
        ha="center",
        va="center",
        zorder=4,
    )


def _percent(value: float) -> str:
    return f"{100.0 * value:.3g}%"


def _edge_text(ax: Axes, xy: Any, edge: CubeEdge, rotation: float = 0.0) -> None:
    lo, hi = edge.comparison.ci
    text = f"{edge.factor:.2f}×"
    if math.isfinite(lo) and math.isfinite(hi):
        text += f"\n[{lo:.2f}, {hi:.2f}]"
    ax.text(
        xy[0],
        xy[1],
        text,
        color=names.INK["primary"],
        fontsize="x-small",
        ha="center",
        va="center",
        rotation=rotation,
        linespacing=1.0,
        zorder=2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 0.8},
    )


def _target(ax: Axes | None, panel: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is not None:
        return figure_of(ax), ax
    fig, axes = new_figure(panel=panel)
    return fig, axes[0, 0]


_ORIGIN: Final = np.array([2.9, 0.9])
_AXIS_VECTORS: Final = (np.array([4.6, 0.0]), np.array([0.0, 4.0]), np.array([-2.1, 1.75]))
_NODE_SIZE: Final = 2100.0  # scatter marker area (points^2)


def _project(v: Vertex) -> np.ndarray:
    out = _ORIGIN.copy()
    for c, vec in zip(v.coords(), _AXIS_VECTORS, strict=True):
        out = out + c * vec
    return out


def _label_fraction(edge: CubeEdge) -> float:
    """Where along an edge its label goes: clear of the crossings of the projected cube."""
    dec, sch, prot = edge.start.coords()
    if edge.axis == "decoder" and (sch, prot) == (0, 1):
        return 0.62
    if edge.axis == "decoder" and (sch, prot) == (1, 0):
        return 0.38
    if edge.axis == "schedule" and (dec, prot) == (0, 0):
        return 0.62
    if edge.axis == "schedule" and (dec, prot) == (1, 1):
        return 0.7
    return 0.5


def _arrow(ax: Axes, s: Any, t: Any, color: str, shrink: float, zorder: int = 1) -> None:
    ax.annotate(
        "",
        xy=tuple(t),
        xytext=tuple(s),
        zorder=zorder,
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 2.0,
            "shrinkA": shrink,
            "shrinkB": shrink,
            "mutation_scale": 14,
        },
    )


def _title(rec: Record, extra: str = "") -> str:
    comp = rec.get("composition")
    if not isinstance(comp, str) or names.parse_composition(comp) is None:
        comp = names.pauli_loss_composition(rec.noise)
    parts = [f"$d={rec.d}$"]
    if comp is not None:
        parts.append(names.composition_label(comp))
    parts.append(f"$p={100 * rec.p:.3g}\\%$")
    return (extra + " " if extra else "") + ", ".join(parts)


def configuration_cube(
    ds: Dataset,
    *,
    d: int,
    p: float | None = None,
    p_index: int | None = None,
    per_round: bool = False,
    vertices: Mapping[Vertex, Mapping[str, Any]] = PAPER_VERTICES,
    ax: Axes | None = None,
    label: str = "",
) -> Figure:
    """The cube at ``(d, p)``: vertex rates (whole-circuit, or ``per_round``) and the ratio of
    every edge with its 95 % interval. ``label`` prefixes the title (e.g. ``"a)"``)."""
    records = cube_records(ds, d=d, p=p, p_index=p_index, vertices=vertices)
    edges = cube_edges(records, per_round=per_round)
    fig, ax = _target(ax, (8.0, 6.4))
    values = {v: _rate(r, per_round) for v, r in records.items()}
    shrink = math.sqrt(_NODE_SIZE) / 2.0 + 2.0
    for e in edges:
        s, t = _project(e.start), _project(e.end)
        _arrow(ax, s, t, AXIS_COLORS[e.axis], shrink)
        _edge_text(ax, s + _label_fraction(e) * (t - s), e)
    _, color_of = _node_colors(list(values.values()))
    for v, value in values.items():
        _node(ax, _project(v), value, color_of(value), _NODE_SIZE)
    o = _ORIGIN
    dec, sch, prot = _AXIS_VECTORS
    normal = np.array([-0.64, -0.77])  # outward normal of the protocol axis (bottom-left)
    below, right = np.array([0.0, -0.85]), np.array([0.8, 0.0])
    axis_spec = [
        ("decoder", o + below, o + dec + below, np.array([0.0, -0.32]), 0.0),
        ("schedule", o + dec + right, o + dec + sch + right, np.array([0.32, 0.0]), 90.0),
        ("protocol", o + 0.8 * normal, o + prot + 0.8 * normal, 0.4 * normal, -39.8),
    ]
    for axis, start, end, off, rot in axis_spec:
        _arrow(ax, start, end, AXIS_COLORS[axis], 0.0, zorder=2)
        mid = (start + end) / 2 + off
        a, b = AXIS_TEXT[axis]
        # The protocol arrow points up-left; its label reads left to right along it.
        text = f"{b} ← {a}" if axis == "protocol" else f"{a} → {b}"
        ax.text(
            mid[0],
            mid[1],
            text,
            color=names.INK["primary"],
            fontsize="small",
            ha="center",
            va="center",
            rotation=rot,
        )
    ax.set_title(_title(next(iter(records.values())), label), fontsize="medium")
    ax.set_xlim(-0.9, 9.3)
    ax.set_ylim(-0.6, 7.3)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def decoder_schedule_ablation(
    ds: Dataset,
    *,
    d: int,
    p: float | None = None,
    p_index: int | None = None,
    per_round: bool = False,
    protocol: int = 1,
    vertices: Mapping[Vertex, Mapping[str, Any]] = PAPER_VERTICES,
    ax: Axes | None = None,
    label: str = "",
) -> Figure:
    """The decoder × schedule face of the cube (order/boundary fixed to ``protocol``) with the
    four edge ratios and the diagonal (both changes at once)."""
    face = {v: c for v, c in vertices.items() if v.protocol == protocol}
    records = cube_records(ds, d=d, p=p, p_index=p_index, vertices=face)
    edges = cube_edges(records, per_round=per_round)
    v00, v11 = Vertex(0, 0, protocol), Vertex(1, 1, protocol)
    edges.append(
        CubeEdge("both", v00, v11, compare_records(records[v00], records[v11], per_round=per_round))
    )
    fig, ax = _target(ax, (5.6, 4.4))
    pos = {(0, 0): (0.0, 0.0), (1, 0): (3.0, 0.0), (0, 1): (0.0, 2.4), (1, 1): (3.0, 2.4)}

    def at(v: Vertex) -> np.ndarray:
        return np.array(pos[(v.decoder, v.schedule)])

    colors = {**AXIS_COLORS, "both": names.INK["secondary"]}
    for e in edges:
        s, t = at(e.start), at(e.end)
        ax.annotate(
            "",
            xy=tuple(t),
            xytext=tuple(s),
            zorder=1,
            arrowprops={
                "arrowstyle": "-|>",
                "color": colors[e.axis],
                "lw": 2.0,
                "shrinkA": 22,
                "shrinkB": 22,
                "mutation_scale": 14,
            },
        )
        mid = (s + t) / 2
        if e.axis == "decoder":
            mid = mid + np.array([0.0, -0.3 if e.start.schedule == 0 else 0.3])
        elif e.axis == "schedule":
            mid = mid + np.array([-0.5 if e.start.decoder == 0 else 0.5, 0.0])
        else:
            mid = mid + np.array([0.75, -0.45])  # clear of the diagonal arrow
        _edge_text(ax, mid, e)
    values = {v: _rate(r, per_round) for v, r in records.items()}
    _, color_of = _node_colors(list(values.values()))
    for v, value in values.items():
        _node(ax, at(v), value, color_of(value), 1800)
    ax.text(0.0, -0.8, AXIS_TEXT["decoder"][0], ha="center", va="top", fontsize="small")
    ax.text(3.0, -0.8, AXIS_TEXT["decoder"][1], ha="center", va="top", fontsize="small")
    ax.text(-0.9, 0.0, AXIS_TEXT["schedule"][0], ha="right", va="center", fontsize="small")
    ax.text(-0.9, 2.4, AXIS_TEXT["schedule"][1], ha="right", va="center", fontsize="small")
    order = AXIS_TEXT["protocol"][protocol]
    ax.set_title(_title(next(iter(records.values())), label) + f" ({order})", fontsize="medium")
    ax.set_xlim(-2.4, 4.4)
    ax.set_ylim(-1.4, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


def configuration_panels(
    ds: Dataset,
    *,
    kind: Literal["all-loss", "relative"] = "all-loss",
    composition: str = "p0.0_l1.0",
    distances: Sequence[int] | None = None,
    results: Sequence[EffectiveDistance] | None = None,
    vertices: Mapping[Vertex, Mapping[str, Any]] = PAPER_VERTICES,
) -> Figure:
    """Effective distance of the two order/boundary settings in a decoder (rows) × schedule
    (columns) grid: ``"all-loss"`` against ``d`` at ``composition``; ``"relative"`` the mean
    ``d_eff / d`` over ``distances`` against the loss contribution."""
    if kind not in ("all-loss", "relative"):
        raise ValueError(f"unknown kind {kind!r}; expected 'all-loss' or 'relative'")
    if results is None:
        results = effective_distances(ds)
    fig, axes = new_figure(2, 2, sharex=True, sharey=True)
    for dec in range(2):
        for sch in range(2):
            ax = axes[dec, sch]
            parts = [
                ds.select(**dict(vertices[Vertex(dec, sch, prot)]))
                for prot in range(2)
                if Vertex(dec, sch, prot) in vertices
            ]
            sub = Dataset([r for part in parts for r in part])
            series = set(sub.unique("series"))
            sub_results = [r for r in results if r.key.get("series") in series]
            if not len(sub):
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
                continue
            if kind == "all-loss":
                effective_distance_vs_distance(
                    sub, composition=composition, results=sub_results, ax=ax
                )
                ax.set_title("")
            else:
                relative_distance_vs_composition(
                    sub, distances=distances, results=sub_results, ax=ax
                )
            if dec == 0:
                ax.set_title(AXIS_TEXT["schedule"][sch], fontsize="medium")
            if sch == 1:
                ax.text(
                    1.04,
                    0.5,
                    AXIS_TEXT["decoder"][dec],
                    transform=ax.transAxes,
                    rotation=-90,
                    ha="left",
                    va="center",
                    fontweight="bold",
                )
            if dec == 0:
                ax.set_xlabel("")
            if sch == 1:
                ax.set_ylabel("")
    return fig
