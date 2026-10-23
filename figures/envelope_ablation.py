"""Envelope ablation: Envelope-MLE with the Pauli envelope against removing the gates of lost atoms.

Paper: the impact of the Pauli envelope on decoding performance for Swap and Mid-SWAP at code
distances 5 and 7, loss contribution 1 (appendix on the nonlinearity of atom loss events).

envelope_ablation campaign (loss-dominated Swap and Mid-SWAP memory, d rounds): the logical error
rate (whole circuit, Wilson 95 % intervals) against the physical error rate, log-log, a panel per
distance, with the weighted log-linear fit ``ln P = a + b ln x`` of every line (points with
errors). Colour: envelope; marker: code. The x axis is the loss probability of a qubit per
operation, ``p`` times the loss multiplier of the config (2p), as the paper figure plots it.
Numbers: ``envelope_ablation.csv`` (points), ``envelope_ablation_fits.csv`` (slopes) and, when
the two envelopes share points, ``envelope_ablation_ratio.csv`` (Remove Gates / Pauli Envelope
rate ratios with 95 % intervals, paired when both decoded the same shots).

    uv run --offline python figures/envelope_ablation.py [--out DIR]
"""

from __future__ import annotations

import math
from typing import Any

from _common import load, parser, require, run, save, style, table

ENVELOPES = ("pauli", "remove_gates")
LOSS = 5  # index of the loss multiplier in Record.noise


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    from atomloss import analysis as qa

    ds = load(
        args.results_root,
        "envelope_ablation",
        compositions=None,
        decoder_type="envelope_mle",
        envelope=list(ENVELOPES),
        experiment="MEMORY",
    )
    if not require(ds, "envelope_ablation"):
        return 0
    points, fits = _rows(ds)
    with style(args):
        save(_figure(points, fits), args, "envelope_ablation")
    table(args, "envelope_ablation", points)
    table(args, "envelope_ablation_fits", fits)
    cmps = qa.compare(ds, {"envelope": "remove_gates"}, {"envelope": "pauli"})
    if cmps:
        table(args, "envelope_ablation_ratio", [{"p_index": c.a.p_index, **c.row()} for c in cmps])
    return 0


def _rows(ds: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np

    from atomloss import analysis as qa
    from atomloss.plotting import names

    points: list[dict[str, Any]] = []
    fits: list[dict[str, Any]] = []
    for (d, variant, envelope), sub in ds.group_by("d", "variant", "envelope").items():
        recs = sub.sorted("p")
        line = {
            "d": d,
            "variant": variant,
            "code": names.code_dir(variant),
            "envelope": envelope,
            "envelope_name": names.ENVELOPE_NAMES.get(envelope, envelope),
            "decoder": recs[0].decoder,
        }
        for r in recs:
            points.append(
                {
                    **line,
                    "p": r.p,
                    "x": r.p * r.noise[LOSS],
                    "N": r.N,
                    "E": r.E,
                    "ler": r.ler,
                    "ci_lo": r.ci_lo,
                    "ci_hi": r.ci_hi,
                }
            )
        used = [r for r in recs if r.E > 0 and r.se > 0]
        fit = None
        if len(used) >= 2:
            x = np.log([r.p * r.noise[LOSS] for r in used])
            y = np.log([r.ler for r in used])
            fit = qa.weighted_linear_fit(x, y, [r.se / r.ler for r in used])
        fits.append(
            {
                **line,
                "points": len(used),
                "slope": fit.slope if fit else math.nan,
                "slope_se": fit.slope_se if fit else math.nan,
                "intercept": fit.intercept if fit else math.nan,
                "chi2_red": fit.chi2_red if fit else math.nan,
            }
        )
    return points, fits


def _figure(points: list[dict[str, Any]], fits: list[dict[str, Any]]) -> Any:
    import numpy as np
    from matplotlib.lines import Line2D

    from atomloss.plotting import names
    from atomloss.plotting.common import interval_yerr, new_figure, panel_label, plain_log_axis

    distances = sorted({r["d"] for r in points})
    fig, axes = new_figure(1, len(distances))
    for ax, d, tag in zip(axes.flat, distances, "abcdefgh", strict=False):
        for fit in (f for f in fits if f["d"] == d):
            key = (fit["variant"], fit["envelope"])
            pts = [r for r in points if r["d"] == d and (r["variant"], r["envelope"]) == key]
            color = names.ENVELOPE_COLORS.get(fit["envelope"], names.INK["secondary"])
            x = np.array([r["x"] for r in pts])
            y = np.array([r["ler"] for r in pts])
            ax.errorbar(
                x,
                y,
                yerr=interval_yerr(y, [r["ci_lo"] for r in pts], [r["ci_hi"] for r in pts]),
                color=color,
                marker=names.code_marker(fit["variant"]),
                markersize=7,
                linestyle="none",
                capsize=3,
                elinewidth=1.0,
            )
            if math.isfinite(fit["slope"]):
                ax.plot(
                    x,
                    np.exp(fit["intercept"] + fit["slope"] * np.log(x)),
                    color=color,
                    linestyle="--",
                    linewidth=1.2,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        plain_log_axis(ax.xaxis, sorted({r["x"] for r in points if r["d"] == d}))
        plain_log_axis(ax.yaxis)
        ax.set_xlabel("Physical error rate")
        ax.set_ylabel("Logical error rate")
        ax.set_title(f"$d={d}$", fontsize="medium")
        panel_label(ax, f"{tag})")
    envelopes = [e for e in ENVELOPES if any(r["envelope"] == e for r in points)]
    variants = list(dict.fromkeys(r["variant"] for r in points))
    handles = [
        Line2D([0], [0], color=names.ENVELOPE_COLORS[e], label=names.ENVELOPE_NAMES[e])
        for e in envelopes
    ] + [
        Line2D(
            [0],
            [0],
            color=names.INK["primary"],
            marker=names.code_marker(v),
            linestyle="none",
            label=names.code_name(v),
        )
        for v in variants
    ]
    axes[0, 0].legend(handles=handles, fontsize="small")
    return fig


if __name__ == "__main__":
    run(main)
