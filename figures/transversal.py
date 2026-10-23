"""Transversal CNOT: Envelope-Matching against Marginal-Matching on a logical circuit.

Paper: the comparison of Envelope-Matching and Marginal-Matching for transversal logical
circuits with Mid-SWAP (a: threshold versus loss contribution, b: effective distance at d = 7).

Two Mid-SWAP patches with a transversal CNOT, decoded on patch 1 (Z_1 detectors and observable)
by Envelope-Matching and Marginal-Matching:

- thresholds (near_threshold, d = 5, 7, 9);
- effective distances (small_error_rate, d = 3, 5, 7).

Figures: ``transversal_combined`` (a: thresholds, b: effective distance at d = 7),
``transversal_threshold``, ``transversal_distance`` (a panel per d) and
``transversal_distance_all_loss`` (pure loss, against d). Numbers: ``transversal.csv``.

    uv run --offline python figures/transversal.py [--out DIR]
"""

from __future__ import annotations

from _common import (
    MATCHING,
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
    from atomloss.plotting.common import new_figure, panel_label

    cnot = {"decoder_type": list(MATCHING), "experiment": "TRANSVERSAL_CNOT"}
    near = load(args.results_root, "near_threshold", **cnot)
    small = load(args.results_root, "small_error_rate", **cnot)
    if not (require(near, "transversal thresholds") and require(small, "transversal")):
        return 0
    fits = fit_thresholds(near, args, distances=(5, 7, 9))
    ed = qp.effective_distances(small)
    d_eff = distances_in(small, (D_EFF,))[-1]  # 7 unless the runs stop earlier
    with style(args):
        fig, axes = new_figure(1, 2)
        qp.threshold_vs_composition(near, fits=fits, ax=axes[0, 0])
        qp.effective_distance_vs_composition(
            small, d=d_eff, results=ed, ax=axes[0, 1], legend=False
        )
        for axis, tag in zip(axes.flat, "ab", strict=True):
            panel_label(axis, f"{tag})")
        save(fig, args, "transversal_combined")
        save(qp.threshold_vs_composition(near, fits=fits), args, "transversal_threshold")
        save(qp.effective_distance_vs_composition(small, results=ed), args, "transversal_distance")
        fig = qp.effective_distance_vs_distance(small, composition="p0.0_l1.0", results=ed)
        save(fig, args, "transversal_distance_all_loss")
    rows = tagged(qp.threshold_rows(near, fits), quantity="threshold")
    rows += tagged(qp.result_rows(small, ed), quantity="effective_distance")
    table(args, "transversal", rows)
    return 0


if __name__ == "__main__":
    run(main)
