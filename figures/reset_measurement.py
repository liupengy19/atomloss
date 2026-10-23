"""Logical error rate against how the readout noise splits between measurement and reset.

Paper: the reset and measurement error sensitivity of Swap, Mid-SWAP and the standard (Rotated)
syndrome extraction circuit (appendix on measurement and reset error sensitivity).

reset_measurement campaign (Pauli noise only, Naive Matching, fixed CNOT orders, d rounds): the
per-round logical error rate at one distance and p (``--distance``, ``--p``; default d = 7,
p = 0.008, the point of the paper figure) against the measurement-error contribution x, the
measurement multiplier of the config (reset multiplier 2 − x), for Swap, Mid-SWAP and Rotated.
Per-round rates use the round count of each point (here d); error bars are 95 % intervals.
Figure ``reset_measurement``; numbers ``reset_measurement.csv`` (variant, x, eps, eps_lo, eps_hi
and the counts).

    uv run --offline python figures/reset_measurement.py [--distance D] [--p P] [--out DIR]
"""

from __future__ import annotations

from typing import Any

from _common import load, parser, require, run, save, style, table

VARIANTS = ("SWAP", "MIDSWAP", "ROTATED")
MEASURE, RESET = 3, 0  # indices of the measure and reset multipliers in Record.noise


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__)
    p.add_argument("--distance", type=int, default=7, help="code distance (default: 7)")
    p.add_argument("--p", type=float, default=0.008, help="physical error rate (default: 0.008)")
    args = p.parse_args(argv)
    ds = load(
        args.results_root,
        "reset_measurement",
        compositions=None,
        experiment="MEMORY",
        variant=list(VARIANTS),
    )
    if not require(ds, "reset_measurement"):
        return 0
    at = ds.select(d=args.distance, p=args.p)
    if not require(at, f"reset_measurement at d={args.distance}, p={args.p:g}"):
        return 0
    rows = _rows(at)
    with style(args):
        save(_figure(rows, args.distance, args.p), args, "reset_measurement")
    table(args, "reset_measurement", rows)
    return 0


def _rows(ds: Any) -> list[dict[str, Any]]:
    from atomloss.analysis import per_round
    from atomloss.plotting import names

    rows = []
    for variant in [v for v in VARIANTS if v in ds.unique("variant")]:
        recs = sorted(ds.select(variant=variant), key=lambda r: r.noise[MEASURE])
        pr = per_round(recs)
        for i, r in enumerate(recs):
            rows.append(
                {
                    "variant": variant,
                    "code": names.code_dir(variant),
                    "code_name": names.code_name(variant),
                    "decoder_type": r.decoder_type,
                    "x": r.noise[MEASURE],
                    "reset": r.noise[RESET],
                    "d": r.d,
                    "p": r.p,
                    "rounds": r.rounds,
                    "N": r.N,
                    "E": r.E,
                    "ler": r.ler,
                    "eps": float(pr.eps[i]),
                    "eps_lo": float(pr.lo[i]),
                    "eps_hi": float(pr.hi[i]),
                }
            )
    return rows


def _figure(rows: list[dict[str, Any]], d: int, p: float) -> Any:
    from atomloss.plotting import names
    from atomloss.plotting.common import interval_yerr, new_figure

    fig, axes = new_figure()
    ax = axes[0, 0]
    for variant in dict.fromkeys(r["variant"] for r in rows):
        pts = [r for r in rows if r["variant"] == variant]
        y = [r["eps"] for r in pts]
        ax.errorbar(
            [r["x"] for r in pts],
            y,
            yerr=interval_yerr(y, [r["eps_lo"] for r in pts], [r["eps_hi"] for r in pts]),
            color=names.code_color(variant),
            marker=names.code_marker(variant),
            markersize=7,
            capsize=3,
            elinewidth=1.0,
            label=names.code_name(variant),
        )
    ax.set_xlabel("Measurement error contribution $x$ (reset: $2-x$)")
    ax.set_ylabel("Logical error rate per round")
    ax.set_title(rf"$d={d}$, $p={p:g}$", fontsize="medium")
    ax.legend(fontsize="small")
    return fig


if __name__ == "__main__":
    run(main)
