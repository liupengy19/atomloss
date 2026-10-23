"""Decoder × schedule ablation at pure loss.

Paper: the logical error rate of the four decoder-circuit combinations at pure loss and p = 2 %
for d = 9 and d = 11 (introduction figure), and the factors quoted in the introduction (3.0 to
8.4 for one change, 13.7x at d = 9 and 26.3x at d = 11 for both).

The alternating-order face of the configuration cube: Average-MLE / Envelope-MLE × Swap /
Mid-SWAP on the configuration_cube campaign at p = 0.02, a) d = 9, b) d = 11, with the four edge
ratios and the diagonal (both changes), each with its 95 % interval. Skipped when the
configuration_cube results are missing. Numbers: ``decoder_schedule_ablation.csv``.

    uv run --offline python figures/decoder_schedule_ablation.py [--out DIR]
"""

from __future__ import annotations

import sys
from typing import Any

from _common import load, parser, require, run, save, style, table, tagged


def main(argv: list[str] | None = None) -> int:
    args = parser(__doc__).parse_args(argv)
    ds = load(args.results_root, "configuration_cube", compositions=None, experiment="MEMORY")
    if not require(ds, "decoder_schedule_ablation (configuration_cube campaign)"):
        return 0
    rows = []
    try:
        _draw(args, ds, rows)
    except ValueError as exc:  # a vertex without (exactly one) record
        print(f"skipped decoder_schedule_ablation: {exc}", file=sys.stderr)
        return 0
    table(args, "decoder_schedule_ablation", rows)
    return 0


def _draw(args: Any, ds: Any, rows: list[dict[str, Any]]) -> None:
    from atomloss import analysis as qa, plotting as qp
    from atomloss.plotting.common import new_figure

    with style(args):
        fig, axes = new_figure(1, 2, panel=(5.6, 4.4))
        for ax, d, tag in zip(axes.flat, (9, 11), "ab", strict=True):
            qp.decoder_schedule_ablation(ds, d=d, p=0.02, ax=ax, label=f"{tag})")
            face = {v: c for v, c in qp.PAPER_VERTICES.items() if v.protocol == 1}
            records = qp.cube_records(ds, d=d, p=0.02, vertices=face)
            edges = qp.cube_edges(records)
            v00, v11 = qp.Vertex(0, 0, 1), qp.Vertex(1, 1, 1)
            both = qa.compare_records(records[v00], records[v11])
            rows += tagged(qp.cube_rows(records, edges), d=d)
            rows.append(
                {
                    "d": d,
                    "kind": "edge",
                    "axis": "both",
                    "start": "001",
                    "end": "111",
                    "ratio": both.value,
                    "ratio_lo": both.ci[0],
                    "ratio_hi": both.ci[1],
                }
            )
        save(fig, args, "decoder_schedule_ablation_pure_loss")


if __name__ == "__main__":
    run(main)
