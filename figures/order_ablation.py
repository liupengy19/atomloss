"""CNOT-order ablation: a fixed order against orders alternating every round.

Paper: the stabilizer-order control of the attribution appendix (fixed geometry, Average-MLE,
only the CNOT order changes), the factors at pure loss and at η = 0.5 for d = 3 ... 9.

order_ablation campaign: the ratio ``P_fixed / P_alternating`` of the whole-circuit logical
error rates of the fixed order (N0 / Z0) and the alternating orders (N0, N3 / Z0, Z3) at the
``--p-index`` point of the p grid (default 2, the middle of five), per distance and composition
(pure loss and the equal mix), with 95 % intervals (independent samples unless both orders
decoded the same shots); Average-MLE on ``--code`` (default ``meteor``; also ``toric_midswap``).
Figure ``order_ablation`` (ratio against d); numbers ``order_ablation.csv``.

    uv run --offline python figures/order_ablation.py [--code CODE] [--p-index I] [--out DIR]
"""

from __future__ import annotations

import sys
from typing import Any

from _common import load, parser, require, run, save, style, table

FIXED = {"x_order": "N0", "z_order": "Z0"}
ALTERNATING = {"x_order": "N0,N3", "z_order": "Z0,Z3"}


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__)
    p.add_argument("--code", default="meteor", help="code directory name (default: meteor)")
    p.add_argument("--p-index", type=int, default=2, help="point of the p grid (default: 2)")
    args = p.parse_args(argv)
    from atomloss import analysis as qa
    from atomloss.plotting import names

    variants = {v: k for k, v in names.CODE_DIRS.items()}
    variant = variants.get(args.code) or str(args.code).upper()
    ds = load(
        args.results_root,
        "order_ablation",
        decoder_type="average_mle",
        experiment="MEMORY",
        variant=variant,
        p_index=args.p_index,
    )
    if not require(ds, f"order_ablation ({args.code})"):
        return 0
    rows = []
    for (composition, d), sub in ds.group_by("composition", "d").items():
        fixed, alternating = sub.select(**FIXED), sub.select(**ALTERNATING)
        if len(fixed) != 1 or len(alternating) != 1:
            continue
        cmp = qa.compare_records(fixed[0], alternating[0])
        rates = cmp.row()
        rows.append(
            {
                "variant": variant,
                "code": args.code,
                "decoder_type": "average_mle",
                "composition": composition,
                "loss": names.loss_contribution(composition),
                "d": d,
                "p_index": args.p_index,
                "p": fixed[0].p,
                "p_alternating": alternating[0].p,
                "N_fixed": fixed[0].N,
                "E_fixed": fixed[0].E,
                "N_alternating": alternating[0].N,
                "E_alternating": alternating[0].E,
                "rate_fixed": rates["rate_a"],
                "rate_alternating": rates["rate_b"],
                "ratio": cmp.value,
                "ratio_lo": cmp.ci[0],
                "ratio_hi": cmp.ci[1],
                "paired": cmp.paired,
            }
        )
    if not rows:
        print("skipped order_ablation: no matching fixed / alternating points", file=sys.stderr)
        return 0
    with style(args):
        save(_figure(rows, variant), args, "order_ablation")
    table(args, "order_ablation", rows)
    return 0


def _figure(rows: list[dict[str, Any]], variant: str) -> Any:
    import matplotlib

    from atomloss.plotting import names
    from atomloss.plotting.common import interval_yerr, new_figure

    fig, axes = new_figure()
    ax = axes[0, 0]
    cmap = matplotlib.colormaps[names.DISTANCE_CMAPS["average_mle"]]
    compositions = sorted(
        {r["composition"] for r in rows}, key=lambda c: -(names.loss_contribution(c) or 0)
    )
    for i, composition in enumerate(compositions):
        pts = sorted((r for r in rows if r["composition"] == composition), key=lambda r: r["d"])
        y = [r["ratio"] for r in pts]
        ax.errorbar(
            [r["d"] for r in pts],
            y,
            yerr=interval_yerr(y, [r["ratio_lo"] for r in pts], [r["ratio_hi"] for r in pts]),
            color=cmap(0.9 - 0.4 * i / max(1, len(compositions) - 1)),
            marker=names.code_marker(variant),
            markersize=7,
            capsize=3,
            elinewidth=1.0,
            label=names.composition_label(composition),
        )
    ax.axhline(1.0, color=names.INK["muted"], linestyle=":", linewidth=1.0)
    ax.set_xticks(sorted({r["d"] for r in rows}))
    ax.set_xlabel("Code distance $d$")
    ax.set_ylabel(r"$P_{\mathrm{fixed}} / P_{\mathrm{alternating}}$")
    ax.set_title(
        f"{names.decoder_name('average_mle')}, {names.code_name(variant)}", fontsize="medium"
    )
    ax.legend(fontsize="small")
    return fig


if __name__ == "__main__":
    run(main)
