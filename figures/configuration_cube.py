"""Configuration cube: decoder × schedule × stabilizer order at one point.

Paper: the logical error rate of eight configurations at pure loss and p = 2 % for d = 9 and
d = 11 (attribution appendix, stabilizer order), and its factors quoted there (1.2 to 2.3 at
d = 9, 1.2 to 3.5 at d = 11).

The eight decoder (Average-MLE -> Envelope-MLE) × schedule (Swap -> Mid-SWAP) × order/boundary
(fixed order with Meteor boundary -> alternating N0/N3) configurations at one point, with the
error-rate ratio of every edge and its 95 % interval:

- ``configuration_cube``: the configuration_cube campaign at p = 0.02, pure loss, a) d = 9,
  b) d = 11;
- ``configuration_cube_d9_pure_loss``: medium_error_rate p0.0_l1.0 (Meteor runs, Swap / Mid-SWAP
  ``_d9`` runs) at d = 9, third point of the p grid;
- ``configuration_cube_d11_pure_loss``: small_error_rate ``p0.0_l1.0_d11`` runs, third point.

A figure whose result files are missing is skipped. Numbers: ``configuration_cube.csv``.

    uv run --offline python figures/configuration_cube.py [--out DIR]
"""

from __future__ import annotations

import sys
from typing import Any

from _common import MLE, load, parser, require, run, save, style, table, tagged

CUBE = {"decoder_type": list(MLE), "experiment": "MEMORY"}
# figure -> (campaign, d); third point of the p grid
SINGLE = {
    "configuration_cube_d9_pure_loss": ("medium_error_rate", 9),
    "configuration_cube_d11_pure_loss": ("small_error_rate", 11),
}


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    from atomloss import plotting as qp
    from atomloss.plotting.common import new_figure

    rows: list[dict[str, Any]] = []
    cube = load(args.results_root, "configuration_cube", compositions=None, **CUBE)
    if require(cube, "configuration_cube (configuration_cube campaign)"):
        try:
            panel_rows = []
            with style(args):
                fig, axes = new_figure(1, 2, panel=(8.0, 6.4))
                for ax, d, tag in zip(axes.flat, (9, 11), "ab", strict=True):
                    qp.configuration_cube(cube, d=d, p=0.02, ax=ax, label=f"{tag})")
                    panel_rows += _rows(cube, d, 0.02, None, figure="configuration_cube")
                save(fig, args, "configuration_cube")
            rows += panel_rows
        except ValueError as exc:  # a vertex without (exactly one) record
            print(f"skipped configuration_cube: {exc}", file=sys.stderr)
    for name, (campaign, d) in SINGLE.items():
        ds = load(args.results_root, campaign, compositions=["p0.0_l1.0"], d=d, **CUBE)
        if not require(ds, name):
            continue
        try:
            with style(args):
                save(qp.configuration_cube(ds, d=d, p_index=2), args, name)
            rows += _rows(ds, d, None, 2, figure=name)
        except ValueError as exc:
            print(f"skipped {name}: {exc}", file=sys.stderr)
    if rows:
        table(args, "configuration_cube", rows)
    return 0


def _rows(ds: Any, d: int, p: float | None, p_index: int | None, **tags: Any) -> list[dict]:
    from atomloss import plotting as qp

    records = qp.cube_records(ds, d=d, p=p, p_index=p_index)
    return tagged(qp.cube_rows(records, qp.cube_edges(records)), **tags)


if __name__ == "__main__":
    run(main)
