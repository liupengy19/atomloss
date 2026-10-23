"""Configuration panels: effective distance of the order/boundary settings.

Paper: no figure of its own; the effective-distance view of the stabilizer-order axis of the
configuration cube (attribution appendix) across distances and loss contributions.

Effective distance of the two order/boundary settings (N0/N3 Swap / Mid-SWAP against the Meteor
boundary Meteor-Swap / Meteor) in a decoder (rows) × schedule (columns) grid, medium_error_rate
with the ``_d9`` runs: ``configuration_panels_all_loss`` (pure loss, d_eff against d) and
``configuration_panels_relative_distance`` (mean d_eff / d over d = 3, 5, 7, 9 against the loss
contribution). Numbers: ``configuration_panels.csv``.

    uv run --offline python figures/configuration_panels.py [--out DIR]
"""

from __future__ import annotations

from _common import MLE, distances_in, load, parser, require, run, save, style, table, tagged

DISTANCES = (3, 5, 7, 9)


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    from atomloss import plotting as qp

    ds = load(
        args.results_root,
        "medium_error_rate",
        decoder_type=list(MLE),
        experiment="MEMORY",
        variant=["SWAP", "MIDSWAP", "METEOR", "METEORSWAP"],
    )
    if not require(ds, "configuration_panels"):
        return 0
    distances = distances_in(ds, DISTANCES)
    results = qp.effective_distances(ds)
    rel = qp.relative_distances(ds, distances=distances, results=results)
    with style(args):
        fig = qp.configuration_panels(ds, kind="all-loss", results=results)
        save(fig, args, "configuration_panels_all_loss")
        fig = qp.configuration_panels(ds, kind="relative", distances=distances, results=results)
        save(fig, args, "configuration_panels_relative_distance")
    rows = tagged(qp.result_rows(ds, results), quantity="effective_distance")
    rows += tagged(qp.result_rows(ds, rel), quantity="relative_distance")
    table(args, "configuration_panels", rows)
    return 0


if __name__ == "__main__":
    run(main)
