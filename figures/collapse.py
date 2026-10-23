"""Threshold crossing and scaling collapse of one threshold fit (also ``atomloss plot collapse``).

Paper: the threshold crossing of Envelope-MLE on Mid-SWAP at η = 1, d = 5, 7, 9 (appendix on
solver timeouts and threshold crossings).

Per-round rates of the near_threshold campaign at d = 5, 7, 9 (a separate ``_d9`` run joins its
d = 5, 7 sibling: same series), the fitted curves and ``p_c`` with its 95 % bootstrap interval,
and the collapse onto ``(p − p_c) d^{1/ν}``. Arguments are ``DECODER CODE COMPOSITION`` triples
(decoder types ``envelope_mle``, ``average_mle``, ``envelope_matching``, ``marginal_matching``;
codes ``swap``, ``mid_swap``, ...); the default draws the paper's figure, Envelope-MLE on Mid-SWAP
at pure loss. Figures ``collapse_<decoder>_<code>_<composition>``; numbers ``collapse.csv``.

    uv run --offline python figures/collapse.py [envelope_mle mid_swap p0.0_l1.0 ...] [--out DIR]
"""

from __future__ import annotations

from _common import fit_thresholds, load, parser, require, run, save, style, table, tagged

DEFAULT = (("envelope_mle", "mid_swap", "p0.0_l1.0"),)


def main(argv: list[str] | None = None) -> int:
    p = parser(__doc__, thresholds=True)
    p.add_argument("cases", nargs="*", metavar="DECODER CODE COMPOSITION")
    args = p.parse_args(argv)
    if len(args.cases) % 3:
        p.error("cases are DECODER CODE COMPOSITION triples")
    cases = [tuple(args.cases[i : i + 3]) for i in range(0, len(args.cases), 3)] or DEFAULT
    from atomloss import plotting as qp

    variants = {v: k for k, v in qp.names.CODE_DIRS.items()}
    rows = []
    for decoder, code, composition in cases:
        name = f"collapse_{decoder}_{code}_{composition}"
        ds = load(
            args.results_root,
            "near_threshold",
            compositions=[composition],
            decoder_type=decoder,
            variant=variants.get(code, code.upper()),
            experiment="MEMORY",
        )
        if not require(ds, name):
            continue
        fits = fit_thresholds(ds, args)
        with style(args):
            save(qp.collapse(ds, fits=fits), args, name)
        rows += tagged(qp.threshold_rows(ds, fits), figure=name)
    if rows:
        table(args, "collapse", rows)
    return 0


if __name__ == "__main__":
    run(main)
