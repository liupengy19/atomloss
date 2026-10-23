"""Effective distance against the loss contribution and the code distance.

Paper: panels b) and c) of the Envelope-MLE / Average-MLE comparison (effective distance versus
code distance at η = 1 up to d = 11; at d = 9 versus loss contribution) and of the
Envelope-Matching / Marginal-Matching comparison (up to d = 13; at d = 13), as separate figures,
and the effective distances quoted in the evaluation (6.9, 8.8, 11.3 at d = 7, 9, 11).

``d_eff`` is the weighted slope of ln(per-round rate) against ln(p) at fixed d. Two decoder pairs
on Swap and Mid-SWAP memory:

- ``envelope_mle_vs_average_mle``: medium_error_rate at d = 3, 5, 7, 9 (the ``_d9`` runs join
  their series), and the pure-loss d = 11 runs of small_error_rate (own p grid);
- ``envelope_matching_vs_marginal_matching``: large_distance at d = 3 ... 13.

Figures per pair: ``<pair>_distance`` (d_eff against the loss contribution, a panel per d),
``<pair>_distance_avg`` (mean d_eff / d) and ``<pair>_distance_all_loss`` (pure loss, d_eff
against d with the optimum d_eff = d). Numbers: ``effective_distance.csv``,
``relative_distance.csv``.

    uv run --offline python figures/effective_distance.py [--out DIR]
"""

from __future__ import annotations

from _common import (
    MATCHING,
    MLE,
    distances_in,
    load,
    parser,
    require,
    run,
    save,
    style,
    table,
    tagged,
)

MEMORY = {"experiment": "MEMORY", "variant": ["SWAP", "MIDSWAP"]}
PAIRS = {
    "envelope_mle_vs_average_mle": ("medium_error_rate", MLE, (3, 5, 7, 9)),
    "envelope_matching_vs_marginal_matching": ("large_distance", MATCHING, (3, 5, 7, 9, 11, 13)),
}


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    from atomloss import plotting as qp

    ed_rows, rel_rows = [], []
    for name, (campaign, types, wanted) in PAIRS.items():
        sweep = load(args.results_root, campaign, decoder_type=list(types), **MEMORY)
        if not require(sweep, name):
            continue
        distances = distances_in(sweep, wanted)
        pure = load(
            args.results_root,
            "small_error_rate",
            compositions=["p0.0_l1.0"],
            decoder_type=list(types),
            d=[d for d in (11, 13) if d not in wanted],
            **MEMORY,
        )
        both = sweep + pure
        results = qp.effective_distances(both)
        grid = [r for r in results if r.key["series"] in set(sweep.unique("series"))]
        rel = qp.relative_distances(sweep, distances=distances, results=grid)
        with style(args):
            fig = qp.effective_distance_vs_composition(sweep, d=distances, results=grid)
            save(fig, args, f"{name}_distance")
            fig = qp.relative_distance_vs_composition(sweep, distances=distances, results=grid)
            save(fig, args, f"{name}_distance_avg")
            fig = qp.effective_distance_vs_distance(both, composition="p0.0_l1.0", results=results)
            save(fig, args, f"{name}_distance_all_loss")
        ed_rows += tagged(qp.result_rows(both, results), pair=name)
        rel_rows += tagged(qp.result_rows(sweep, rel), pair=name)
    if ed_rows:
        table(args, "effective_distance", ed_rows)
        table(args, "relative_distance", rel_rows)
    return 0


if __name__ == "__main__":
    run(main)
