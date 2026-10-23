"""Combined decoder-pair figures, plus the error-rate ratios of the pair.

Paper: the comparison of Envelope-MLE and Average-MLE on Mid-SWAP and Swap (four panels:
threshold, effective distance up to d = 11, effective distance at d = 9, distance scaling) and the
comparison of Envelope-Matching and Marginal-Matching (three panels: threshold, effective distance
up to d = 13, effective distance at d = 13).

``--pair envelope_mle,average_mle`` (Envelope-MLE vs Average-MLE), 2 × 2: a) threshold against
the loss contribution (near_threshold), b) pure-loss effective distance against d
(medium_error_rate with the ``_d9`` runs, d = 11 from small_error_rate), c) effective distance at
d = 9 against the loss contribution, d) distance scaling at η = 0.9 with the Average-MLE / Swap
-> Envelope-MLE / Mid-SWAP ratio.

``--pair envelope_matching,marginal_matching`` (Envelope-Matching vs Marginal-Matching), 1 × 3:
a) threshold, b) pure-loss effective distance against d (large_distance, d = 3 ... 13), c)
effective distance at d = 13 against the loss contribution.

``<pair>_ratios``: the rate ratio of the pair at the middle point of every p grid against the
loss contribution, a panel per distance (medium_error_rate / large_distance; 95 % intervals).
Numbers: ``<pair>_combined.csv`` (panels a–d) and ``<pair>_ratios.csv`` (every matched point).

    uv run --offline python figures/combined_decoders.py [--pair PAIR] [--out DIR]
"""

from __future__ import annotations

from typing import Any

from _common import (
    MATCHING,
    MLE,
    fit_thresholds,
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
PAIRS: dict[str, dict[str, Any]] = {
    "envelope_mle,average_mle": {
        "name": "envelope_mle_vs_average_mle",
        "types": MLE,
        "sweep": "medium_error_rate",
        "extra_d": [11],  # pure-loss runs of small_error_rate
        "d": 9,
        "scaling": "p0.1_l0.9",
    },
    "envelope_matching,marginal_matching": {
        "name": "envelope_matching_vs_marginal_matching",
        "types": MATCHING,
        "sweep": "large_distance",
        "extra_d": [],
        "d": 13,
        "scaling": None,
    },
}
RATIO = (
    {"decoder_type": "average_mle", "variant": "SWAP"},
    {"decoder_type": "envelope_mle", "variant": "MIDSWAP"},
)


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__, thresholds=True)
    p.add_argument("--pair", action="append", choices=list(PAIRS), help="default: both")
    args = p.parse_args(argv)
    for pair in args.pair or list(PAIRS):
        _combined(args, pair, PAIRS[pair])
    return 0


def _combined(args: Any, pair: str, spec: dict[str, Any]) -> None:
    from atomloss import analysis as qa, plotting as qp
    from atomloss.plotting.common import new_figure, panel_label

    a, b = spec["types"]
    name = spec["name"]
    root = args.results_root
    near = load(root, "near_threshold", decoder_type=list(spec["types"]), **MEMORY)
    sweep = load(root, spec["sweep"], decoder_type=list(spec["types"]), **MEMORY)
    pure = load(
        root,
        "small_error_rate",
        compositions=["p0.0_l1.0"],
        decoder_type=list(spec["types"]),
        d=spec["extra_d"],
        **MEMORY,
    )
    if not (require(near, f"{name} thresholds") and require(sweep, f"{name} sweep")):
        return
    fits = fit_thresholds(near, args)
    both = sweep + pure
    ed = qp.effective_distances(both)
    sweep_series = set(sweep.unique("series"))
    at_d = [r for r in ed if r.key["series"] in sweep_series and r.fit is not None]
    d_panel = spec["d"] if any(r.d == spec["d"] for r in at_d) else max(r.d or 0 for r in at_d)
    at_d = [r for r in at_d if r.d == d_panel]
    scaling = qa.Dataset()
    if spec["scaling"]:
        scaling = load(
            root,
            "distance_scaling",
            compositions=[spec["scaling"]],
            decoder_type=list(spec["types"]),
            **MEMORY,
        )
    rows = tagged(qp.threshold_rows(near, fits), panel="a")
    rows += tagged(qp.result_rows(both, [r for r in ed if r.d is not None]), panel="b,c")
    with style(args):
        n = 4 if len(scaling) else 3
        fig, axes = new_figure(2, 2) if n == 4 else new_figure(1, 3)
        ax = list(axes.flat)
        qp.threshold_vs_composition(near, fits=fits, ax=ax[0])
        qp.effective_distance_vs_distance(
            both, composition="p0.0_l1.0", results=ed, ax=ax[1], legend=False
        )
        qp.effective_distance_vs_composition(sweep, d=d_panel, results=at_d, ax=ax[2], legend=False)
        ax[2].set_title(f"$d={d_panel}$", fontsize="medium")
        if n == 4:
            scaling_fits = qa.distance_scaling(scaling, ("series", "p"))
            qp.distance_scaling(scaling, results=scaling_fits, ratio=RATIO, ax=ax[3], legend=False)
            rows += tagged(qp.result_rows(scaling, scaling_fits), panel="d")
        for axis, tag in zip(ax, "abcd", strict=False):
            panel_label(axis, f"{tag})")
        save(fig, args, f"{name}_combined")
        cmps = qa.compare(sweep, {"decoder_type": a}, {"decoder_type": b})
        save(
            qp.decoder_ratios(sweep, a, b, comparisons=cmps, x="composition"),
            args,
            f"{name}_ratios",
        )
    table(args, f"{name}_combined", rows)
    table(args, f"{name}_ratios", [{"p_index": c.a.p_index, **c.row()} for c in cmps])


if __name__ == "__main__":
    run(main)
