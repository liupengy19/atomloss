"""Teleportation-based syndrome extraction against Mid-SWAP.

Paper: the performance comparison of the teleportation circuit and Mid-SWAP (a: threshold, b:
effective distance at d = 7), appendix on the teleportation-based syndrome extraction circuit.

Logical teleportation on three rotated patches (d cycles), with and without idling noise, next
to Mid-SWAP memory, for Envelope-MLE and Average-MLE:

- thresholds (near_threshold, d = 5, 7);
- effective distance at d = 7 (small_error_rate teleportation, medium_error_rate Mid-SWAP).

Figures: ``teleportation_combined`` (a: thresholds, b: effective distance, without idling and
Mid-SWAP), ``teleportation_threshold`` (all three), ``teleportation_distance`` (with idling and
Mid-SWAP). Numbers: ``teleportation.csv``.

    uv run --offline python figures/teleportation.py [--out DIR]
"""

from __future__ import annotations

from _common import (
    MLE,
    distances_in,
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

D_EFF = 7


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__, thresholds=True).parse_args(argv)
    from atomloss import plotting as qp
    from atomloss.plotting.common import hollow_note, new_figure, panel_label

    root = args.results_root
    near = load(
        root,
        "near_threshold",
        decoder_type=list(MLE),
        experiment=["TELEPORTATION", "MEMORY"],
        variant=["ROTATED", "MIDSWAP"],
    )
    small = load(root, "small_error_rate", decoder_type=list(MLE), experiment="TELEPORTATION")
    small += load(
        root, "medium_error_rate", decoder_type=list(MLE), experiment="MEMORY", variant="MIDSWAP"
    )
    if not (require(near, "teleportation thresholds") and require(small, "teleportation")):
        return 0
    fits = fit_thresholds(near, args, distances=(5, 7))
    d_eff = distances_in(small, (D_EFF,))[-1]  # 7 unless the runs stop earlier
    ed = [r for r in qp.effective_distances(small) if r.d == d_eff]
    no_idling = ("TELEPORTATION_NO_IDLING", "MIDSWAP")
    with_idling = ("TELEPORTATION", "MIDSWAP")

    def only(ds, results, codes):  # the records and results of some codes
        infos = qp.series_info(ds)
        keep = {s for s, i in infos.items() if i.code in codes}
        return ds.select(series=sorted(keep)), [r for r in results if r.key["series"] in keep]

    with style(args):
        fig, axes = new_figure(1, 2)
        sub, sub_fits = only(near, fits, no_idling)
        qp.threshold_vs_composition(sub, fits=sub_fits, ax=axes[0, 0], legend=False)
        if any(f.fit is not None and f.fit.at_bound for f in sub_fits):  # explain the rings
            axes[0, 0].legend(handles=[hollow_note()], loc="upper left", fontsize="small")
        sub, sub_ed = only(small, ed, no_idling)
        qp.effective_distance_vs_composition(sub, d=d_eff, results=sub_ed, ax=axes[0, 1])
        for axis, tag in zip(axes.flat, "ab", strict=True):
            panel_label(axis, f"{tag})")
        save(fig, args, "teleportation_combined")
        save(qp.threshold_vs_composition(near, fits=fits), args, "teleportation_threshold")
        sub, sub_ed = only(small, ed, with_idling)
        fig = qp.effective_distance_vs_composition(sub, d=d_eff, results=sub_ed)
        save(fig, args, "teleportation_distance")
    rows = tagged(qp.threshold_rows(near, fits), quantity="threshold")
    rows += tagged(qp.result_rows(small, ed), quantity="effective_distance")
    table(args, "teleportation", rows)
    return 0


if __name__ == "__main__":
    run(main)
