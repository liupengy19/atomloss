"""Threshold against the loss contribution.

Paper: panel a) of the Envelope-MLE / Average-MLE comparison and of the Envelope-Matching /
Marginal-Matching comparison (threshold versus loss contribution on Swap and Mid-SWAP), and the
thresholds quoted in the evaluation (3.35 % -> 4.75 %, 3.42 % -> 4.38 %).

Collapse fits of the near_threshold campaign, one per decoder, code (Swap, Mid-SWAP memory) and
composition; a separate ``_d9`` run of a configuration joins its d = 5, 7 sibling (same series).
Writes the ``envelope_mle_vs_average_mle_threshold`` and
``envelope_matching_vs_marginal_matching_threshold`` figures, the fits as a ``atomloss.thresholds/1``
lookup table (``thresholds.toml``, for ``atomloss gen`` specs) and as rows
(``threshold_vs_composition.csv``).

    uv run --offline python figures/threshold_vs_composition.py [--out DIR] [--jobs N]
"""

from __future__ import annotations

from _common import MATCHING, MLE, fit_thresholds, load, parser, require, run, save, style, table

PAIRS = {"envelope_mle_vs_average_mle": MLE, "envelope_matching_vs_marginal_matching": MATCHING}


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__, thresholds=True).parse_args(argv)
    from atomloss import plotting as qp

    ds = load(
        args.results_root,
        "near_threshold",
        experiment="MEMORY",
        variant=["SWAP", "MIDSWAP"],
        decoder_type=[*MLE, *MATCHING],
    )
    if not require(ds, "threshold_vs_composition"):
        return 0
    fits = fit_thresholds(ds, args)
    with style(args):
        for name, types in PAIRS.items():
            sub = ds.select(decoder_type=list(types))
            if not require(sub, name):
                continue
            series = set(sub.unique("series"))
            sub_fits = [f for f in fits if f.key["series"] in series]
            save(qp.threshold_vs_composition(sub, fits=sub_fits), args, f"{name}_threshold")
    qp.write_thresholds(args.out / "thresholds.toml", ds, fits, source="near_threshold")
    print(f"wrote {args.out / 'thresholds.toml'}")
    table(args, "threshold_vs_composition", qp.threshold_rows(ds, fits))
    return 0


if __name__ == "__main__":
    run(main)
