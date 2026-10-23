"""Distance scaling at one physical error rate.

Paper: panel d) of the Envelope-MLE / Average-MLE comparison (distance scaling at η = 90 % and
p = 1.5 %) and the 6x error suppression over prior work quoted in the evaluation.

Per-round rates of the distance_scaling campaign (one p, d = 3 ... 9) for Envelope-MLE and
Average-MLE on Swap and Mid-SWAP, the weighted fits ln ε = α + β d with Λ = exp(−2β) (95 %
interval), and the arrow from Average-MLE / Swap to Envelope-MLE / Mid-SWAP at the largest d,
labelled with the rate ratio and its 95 % interval. One figure per composition
(``distance_scaling_<composition>``); numbers in ``distance_scaling.csv`` (fits) and
``distance_scaling_ratio.csv``.

    uv run --offline python figures/distance_scaling.py [--out DIR]
"""

from __future__ import annotations

from _common import MLE, load, parser, require, run, save, style, table, tagged

RATIO = (
    {"decoder_type": "average_mle", "variant": "SWAP"},
    {"decoder_type": "envelope_mle", "variant": "MIDSWAP"},
)


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    from atomloss import analysis as qa, plotting as qp

    ds = load(
        args.results_root,
        "distance_scaling",
        compositions=None,
        decoder_type=list(MLE),
        experiment="MEMORY",
        variant=["SWAP", "MIDSWAP"],
    )
    if not require(ds, "distance_scaling"):
        return 0
    fit_rows, ratio_rows = [], []
    for composition in ds.unique("composition"):
        sub = ds.select(composition=composition)
        results = qa.distance_scaling(sub, ("series", "p"))
        with style(args):
            fig = qp.distance_scaling(sub, results=results, ratio=RATIO)
            save(fig, args, f"distance_scaling_{composition}")
        fit_rows += qp.result_rows(sub, results)
        a, b = sub.select(**RATIO[0]), sub.select(**RATIO[1])
        d = max(set(a.unique("d")) & set(b.unique("d")))
        cmp = qa.compare_records(a.select(d=d)[0], b.select(d=d)[0], per_round=True)
        ratio_rows += tagged([cmp.row()], composition=composition, d=d)
    table(args, "distance_scaling", fit_rows)
    table(args, "distance_scaling_ratio", ratio_rows)
    return 0


if __name__ == "__main__":
    run(main)
