"""Solver sensitivity: Envelope-MLE with two Gurobi time limits on the same near-threshold shots.

Paper: the table re-decoding the near-threshold d = 9 Envelope-MLE / Mid-SWAP shots under two
solver settings (appendix on solver timeouts).

Sums over the points of the solver_sensitivity campaign (four loss-dominated compositions, five p
each) per solver setting (decoder labels ``--a`` and ``--b``, default ``envelope_mle_60s`` and
``envelope_mle_300s``): shots, time-limit hits (solver plus hard timeouts), logical failures and,
from the paired statistics of the two settings (both decoders in one result file), the changed
corrections ``Σ (a_only + b_only)`` (shots that fail under one setting only) and their net effect
``Σ (b_only − a_only)``; ``--`` when the points carry no pair statistics. Only the points both
settings have (same setup, d and p) are summed; the others are named in a note on stderr.
Without points of either setting the table is skipped. Numbers: ``solver_sensitivity.csv`` and
the LaTeX table ``solver_sensitivity.tex``.

    uv run --offline python figures/solver_sensitivity.py [--a LABEL] [--b LABEL] [--out DIR]
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from _common import load, parser, require, run, table, text

if TYPE_CHECKING:
    from atomloss.analysis import Record


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__)
    p.add_argument("--a", default="envelope_mle_60s", help="baseline setting (decoder label)")
    p.add_argument("--b", default="envelope_mle_300s", help="setting compared (decoder label)")
    args = p.parse_args(argv)
    from atomloss.analysis import match

    ds = load(args.results_root, "solver_sensitivity", decoder=[args.a, args.b])
    if not require(ds, "solver_sensitivity"):
        return 0
    have = [
        require(ds.select(decoder=label), f"solver_sensitivity ({label})")
        for label in (args.a, args.b)
    ]
    if not all(have):
        return 0
    pairs, only_a, only_b = match(ds, args.a, args.b)
    if not pairs:
        print("skipped solver_sensitivity: no point has both settings", file=sys.stderr)
        return 0
    if only_a or only_b:
        print(
            f"note: solver_sensitivity sums the {len(pairs)} points of both settings and leaves out"
            f" {only_a} points of {args.a} only and {only_b} of {args.b} only",
            file=sys.stderr,
        )
    rows = [
        _setting([ra for _, ra, _ in pairs], args.a),
        _setting([rb for _, _, rb in pairs], args.b),
    ]
    changed, net, paired = _pairs([(ra, rb) for _, ra, rb in pairs])
    rows[1].update(paired_points=paired, changed=changed, net=net)
    rows[0].update(paired_points=paired, changed=None, net=None)
    table(args, "solver_sensitivity", rows)
    text(args, "solver_sensitivity.tex", _latex(rows))
    return 0


def _setting(records: Sequence[Record], label: str) -> dict[str, Any]:
    from atomloss.results import load_result

    settings: dict[str, set[Any]] = {"time_limit": set(), "mip_gap": set()}
    for file in sorted({r.file for r in records}):
        decoder = load_result(file).config["decoders"][label]
        for key, values in settings.items():
            values.add(decoder.get(key))
    return {
        "decoder": label,
        **{k: v.pop() if len(v) == 1 else None for k, v in settings.items()},
        "points": len(records),
        "shots": sum(r.N for r in records),
        "time_limit_hits": sum(r.timeouts for r in records),
        "failures": sum(r.E for r in records),
    }


def _pairs(pairs: Sequence[tuple[Record, Record]]) -> tuple[int | None, int | None, int]:
    """``(Σ a_only + b_only, Σ b_only − a_only, paired points)`` over the point pairs ``(a, b)``;
    None unless every pair has pair statistics."""
    from atomloss.analysis import pair_stats

    changed = net = paired = 0
    for ra, rb in pairs:
        pair = pair_stats(ra, rb)
        if pair is None:
            continue
        changed += pair.a_only + pair.b_only
        net += pair.b_only - pair.a_only
        paired += 1
    if paired < len(pairs):
        return None, None, paired
    return changed, net, paired


def _latex(rows: list[dict[str, Any]]) -> str:
    def number(value: Any) -> str:
        return "--" if value is None else f"${value:,}$".replace(",", "{,}")

    def limit(value: Any) -> str:
        return "--" if value is None else f"${value:g}$~s"

    def gap(value: Any) -> str:
        return "--" if value is None else f"${100 * value:g}\\%$"

    a, b = rows
    lines = [
        "% Written by figures/solver_sensitivity.py: sums over the solver_sensitivity points.",
        r"\begin{tabular}{lcc}",
        r"  \hline\hline",
        f"  Time limit & {limit(a['time_limit'])} & {limit(b['time_limit'])} \\\\",
        f"  Relative MIP gap & {gap(a['mip_gap'])} & {gap(b['mip_gap'])} \\\\",
        r"  \hline",
        f"  Shots & {number(a['shots'])} & {number(b['shots'])} \\\\",
        f"  Time-limit hits & {number(a['time_limit_hits'])} & {number(b['time_limit_hits'])} \\\\",
        f"  Logical failures & {number(a['failures'])} & {number(b['failures'])} \\\\",
        f"  Changed corrections & -- & {number(b['changed'])} \\\\",
        r"  \hline\hline",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    run(main)
