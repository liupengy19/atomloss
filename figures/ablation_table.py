"""Threshold and effective distance of the four decoder-circuit combinations.

Paper: the table of thresholds (η = 1 and η = 0.5, fitted to d = 5, 7, 9) and pure-loss effective
distances (d = 9 and d = 11) of Average-MLE / Envelope-MLE on Swap / Mid-SWAP (attribution
appendix, circuit versus decoder).

Thresholds: the collapse fits of the near_threshold campaign at d = 5, 7, 9 (as
``threshold_vs_composition.py``); effective distances: the weighted fits of the pure-loss runs,
d = 9 from medium_error_rate and d = 11 from small_error_rate (as ``effective_distance.py``).
Numbers: ``ablation_table.csv`` (value, standard error and 95 % interval of every entry) and the
LaTeX table ``ablation_table.tex`` (value with its standard error in the last digits, thresholds
in percent).

    uv run --offline python figures/ablation_table.py [--out DIR] [--jobs N]
"""

from __future__ import annotations

import math
from typing import Any

from _common import MLE, fit_thresholds, load, parser, require, run, table, text

MEMORY = {"experiment": "MEMORY", "variant": ["SWAP", "MIDSWAP"]}
ROWS = (
    ("average_mle", "SWAP"),
    ("average_mle", "MIDSWAP"),
    ("envelope_mle", "SWAP"),
    ("envelope_mle", "MIDSWAP"),
)
# column -> (header, kind, composition or distance)
COLUMNS = {
    "pth_eta1": (r"$p_{\mathrm{th}}^{\eta=1}$ (\%)", "threshold", "p0.0_l1.0"),
    "pth_eta0.5": (r"$p_{\mathrm{th}}^{\eta=0.5}$ (\%)", "threshold", "p0.5_l0.5"),
    "deff_d9": (r"$d_{\mathrm{eff}}^{d=9}$", "distance", 9),
    "deff_d11": (r"$d_{\mathrm{eff}}^{d=11}$", "distance", 11),
}


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__, thresholds=True).parse_args(argv)
    from atomloss import plotting as qp
    from atomloss.results.stats import Z95

    root = args.results_root
    types = {"decoder_type": list(MLE), **MEMORY}
    near = load(root, "near_threshold", compositions=["p0.0_l1.0", "p0.5_l0.5"], **types)
    pure = load(root, "medium_error_rate", compositions=["p0.0_l1.0"], d=9, **types)
    pure += load(root, "small_error_rate", compositions=["p0.0_l1.0"], d=11, **types)
    have_near = require(near, "ablation_table thresholds")
    have_pure = require(pure, "ablation_table effective distances")
    if not (have_near or have_pure):
        return 0
    entries: dict[tuple[str, str, str], dict[str, Any]] = {}
    if have_near:
        for res in fit_thresholds(near, args, distances=(5, 7, 9)):
            f = res.fit
            rec = near.select(series=res.key["series"])[0]
            column = "pth_eta1" if rec.get("composition") == "p0.0_l1.0" else "pth_eta0.5"
            entries[(rec.decoder_type or "", rec.variant, column)] = {
                "value": 100.0 * f.pc if f else math.nan,
                "se": 100.0 * f.pc_se if f else math.nan,
                "lo": 100.0 * f.pc_ci[0] if f else math.nan,
                "hi": 100.0 * f.pc_ci[1] if f else math.nan,
                "at_bound": f.at_bound if f else None,
                "note": res.note,
            }
    for res in qp.effective_distances(pure):
        if res.d not in (9, 11):
            continue
        rec = pure.select(series=res.key["series"])[0]
        half = Z95 * res.slope_se
        entries[(rec.decoder_type or "", rec.variant, f"deff_d{res.d}")] = {
            "value": res.slope,
            "se": res.slope_se,
            "lo": res.slope - half,
            "hi": res.slope + half,
            "at_bound": None,
            "note": res.note,
        }
    rows = _rows(entries)
    table(args, "ablation_table", rows)
    text(args, "ablation_table.tex", _latex(entries))
    return 0


def _rows(entries: dict[tuple[str, str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    from atomloss.plotting import names

    rows = []
    for decoder_type, variant in ROWS:
        for column, (_, kind, at) in COLUMNS.items():
            entry = entries.get((decoder_type, variant, column))
            if entry is None:
                continue
            rows.append(
                {
                    "decoder_type": decoder_type,
                    "decoder_name": names.decoder_name(decoder_type),
                    "variant": variant,
                    "code_name": names.code_name(variant),
                    "quantity": column,
                    "kind": kind,
                    "at": at,
                    **entry,
                }
            )
    return rows


def _digits(value: float, se: float) -> str:
    """``3.35(3)``: two decimals, the standard error in units of the last digit."""
    if not math.isfinite(value):
        return "--"
    if not math.isfinite(se):
        return f"${value:.2f}$"
    return f"${value:.2f}({round(100 * se)})$"


def _latex(entries: dict[tuple[str, str, str], dict[str, Any]]) -> str:
    from atomloss.plotting import names

    lines = [
        "% Written by figures/ablation_table.py: value(standard error in the last digits).",
        r"\begin{tabular}{llcccc}",
        r"  \hline\hline",
        "  Decoder & Circuit & " + " & ".join(h for h, _, _ in COLUMNS.values()) + r" \\",
        r"  \hline",
    ]
    for decoder_type, variant in ROWS:
        cells = []
        for column in COLUMNS:
            entry = entries.get((decoder_type, variant, column))
            cells.append(_digits(entry["value"], entry["se"]) if entry else "--")
        name = names.decoder_name(decoder_type)
        lines.append(f"  {name} & {names.code_name(variant)} & " + " & ".join(cells) + r" \\")
    lines += [r"  \hline\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run(main)
