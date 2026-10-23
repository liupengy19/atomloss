"""Tuned Envelope-Matching weights against the loss contribution.

Paper: the optimal hyperparameters (time-like and space-like edge weights) of Envelope-Matching on
Swap and Mid-SWAP at d = 13 against the loss contribution (appendix on the search for optimal
hyperparameters).

Reads a weights table (``atomloss.weights/1``, written by ``atomloss tune --table``; default
``specs/tables/envelope_matching_weights.toml``, ``--weights FILE``) and draws ``w_time`` and
``w_space`` of the ``--search`` tuning (default ``large_distance``) at ``--distance`` (default
13) against the loss share of the composition, a) Swap, b) Mid-SWAP, with the theoretical values
0.25 (time-like) and 0.5 (space-like) as dashed lines. Skipped with a note while the table has
no such entries (the shipped table is empty until the tuning has run). Figure
``best_hyperparams``; numbers ``best_hyperparams.csv``.

    uv run --offline python figures/best_hyperparams.py [--weights FILE] [--out DIR]
"""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from _common import ROOT, parser, run, save, style, table

VARIANTS = ("swap", "mid_swap")  # the variant key of the tuning tables (code directory names)
THEORY = {"w_time": 0.25, "w_space": 0.5}
# Time-like / space-like edges: the blue and red of the decoder palette (atomloss.plotting.names).
COLORS = {"w_time": "#2a78d6", "w_space": "#e34948"}
LABELS = {"w_time": "Time-like", "w_space": "Space-like"}


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__)
    p.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "specs" / "tables" / "envelope_matching_weights.toml",
        help="weights table (default: specs/tables/envelope_matching_weights.toml)",
    )
    p.add_argument(
        "--search", default="large_distance", help="tuning search (default: %(default)s)"
    )
    p.add_argument("--distance", type=int, default=13, help="code distance (default: 13)")
    args = p.parse_args(argv)
    rows = _rows(args.weights, args.search, args.distance)
    if not rows:
        print(
            f"skipped best_hyperparams: no d={args.distance} weights of the {args.search} search "
            f"in {args.weights}",
            file=sys.stderr,
        )
        return 0
    with style(args):
        save(_figure(rows, args.distance), args, "best_hyperparams")
    table(args, "best_hyperparams", rows)
    return 0


def _tables(node: Mapping[str, Any], depth: int, key: tuple[str, ...] = ()) -> Iterator[Any]:
    """``(key, table)`` of the tables ``depth`` levels below ``node``."""
    if depth == 0:
        yield key, node
        return
    for name, child in node.items():
        if isinstance(child, Mapping):
            yield from _tables(child, depth - 1, (*key, name))


def _rows(path: Path, search: str, d: int) -> list[dict[str, Any]]:
    from atomloss.plotting import names

    if not path.is_file():
        return []
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    keys = list(doc.get("keys", []))
    if doc.get("schema") != "atomloss.weights/1" or not {"search", "variant"} <= set(keys):
        raise SystemExit(f"{path}: not a weights table keyed by search and variant")
    body = {k: v for k, v in doc.items() if k not in ("schema", "keys")}
    rows = []
    for key, entry in _tables(body, len(keys)):
        tags = dict(zip(keys, key, strict=True))
        point = entry.get(f"d{d}")
        if tags["search"] != search or tags["variant"] not in VARIANTS or point is None:
            continue
        composition = tags.get("composition")
        rows.append(
            {
                "variant": tags["variant"],
                "composition": composition,
                "loss": names.loss_contribution(composition),
                "d": d,
                "w_time": point["w_time"],
                "w_space": point["w_space"],
                **{k: v for k, v in point.items() if k not in ("w_time", "w_space")},
            }
        )
    return sorted(rows, key=lambda r: (VARIANTS.index(r["variant"]), r["loss"] or 0.0))


def _figure(rows: list[dict[str, Any]], d: int) -> Any:
    from matplotlib.lines import Line2D

    from atomloss.plotting import names
    from atomloss.plotting.common import new_figure, panel_label

    fig, axes = new_figure(1, 2, sharey=True)
    variants = {v: k for k, v in names.CODE_DIRS.items()}
    for ax, variant, tag in zip(axes.flat, VARIANTS, "ab", strict=True):
        pts = [r for r in rows if r["variant"] == variant and r["loss"] is not None]
        code = variants[variant]
        for weight, color in COLORS.items():
            ax.plot(
                [r["loss"] for r in pts],
                [r[weight] for r in pts],
                color=color,
                marker=names.code_marker(code),
                markersize=7,
            )
            ax.axhline(THEORY[weight], color=color, linestyle="--", linewidth=1.2)
        ax.set_ylim(0.0, 0.6)
        ax.set_xlabel(r"Loss contribution $\eta$")
        ax.set_title(f"{names.code_name(code)}, $d={d}$", fontsize="medium")
        panel_label(ax, f"{tag})")
    axes[0, 0].set_ylabel("Edge weight")
    handles = [
        Line2D([0], [0], color=c, marker="o", linestyle="none", label=LABELS[w])
        for w, c in COLORS.items()
    ] + [
        Line2D([0], [0], color=names.INK["primary"], linestyle="-", label="Tuned"),
        Line2D([0], [0], color=names.INK["primary"], linestyle="--", label="Theory"),
    ]
    axes[0, 0].legend(handles=handles, loc="lower left", fontsize="small")
    return fig


if __name__ == "__main__":
    run(main)
