"""Share of MILP decodes that reached the solver time limit.

Paper: the time-limit hits of the MILP decoders at d = 9 (appendix on solver timeouts: fewer
than 0.02 % of the shots except near threshold for Envelope-MLE on Mid-SWAP).

For every campaign with Envelope-MLE or Average-MLE runs, the shots at ``--distance`` (default 9)
and the time-limited decodes among them (solver plus hard timeouts), per campaign, decoder (type
and label), variant and experiment. Numbers: ``timeouts.csv``.

    uv run --offline python figures/timeouts.py [--distance D] [--out DIR]
"""

from __future__ import annotations

from typing import Any

from _common import MLE, load, parser, require, run, table

CAMPAIGNS = (
    "near_threshold",
    "medium_error_rate",
    "small_error_rate",
    "distance_scaling",
    "configuration_cube",
    "order_ablation",
    "envelope_ablation",
    "solver_sensitivity",
)
GROUP = ("decoder_type", "decoder", "variant", "experiment")


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__)
    p.add_argument("--distance", type=int, default=9, help="code distance (default: 9)")
    args = p.parse_args(argv)
    rows: list[dict[str, Any]] = []
    for campaign in CAMPAIGNS:
        ds = load(
            args.results_root,
            campaign,
            compositions=None,
            decoder_type=list(MLE),
            d=args.distance,
        )
        for key, sub in ds.group_by(*GROUP).items():
            shots = sum(r.N for r in sub)
            hits = sum(r.timeouts for r in sub)
            rows.append(
                {
                    "campaign": campaign,
                    **dict(zip(GROUP, key, strict=True)),
                    "d": args.distance,
                    "points": len(sub),
                    "shots": shots,
                    "solver_timeouts": sum(r.solver_timeouts for r in sub),
                    "hard_timeouts": sum(r.hard_timeouts for r in sub),
                    "time_limited": hits,
                    "fraction": hits / shots if shots else None,
                }
            )
    if require(rows, f"timeouts at d={args.distance}"):
        table(args, "timeouts", rows)
    return 0


if __name__ == "__main__":
    run(main)
