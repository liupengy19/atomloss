"""atomloss plot: Paper-style figures from result files.

Loads result files, keeps the records matching every --select and draws one figure
(atomloss.plotting) to -o FIG (.pdf, .png, .svg, ...).
Colours follow the decoder, markers the code; error bars are 95 % intervals.

  ler                       logical error rate against p, one curve per distance (per series)
  per-round                 the same for per-round rates, with effective-distance fits
  threshold-vs-composition  collapse threshold p_c of every series against the loss contribution
  collapse                  per-round rates and their scaling collapse with the fitted p_c
  effective-distance        d_eff against the loss contribution (--x composition, per --d),
                            against d (--x distance) or mean d_eff/d (--x relative)
  distance-scaling          per-round rates against d with ln(eps) = alpha + beta d, Lambda
  compare                   error-rate ratio of two decoder selections
  cube                      configuration cube (decoder x schedule x order/boundary) at one point
  square                    its decoder x schedule face
  panels                    effective distance of the two order/boundary settings, 2 x 2 grid

Selectors: --select key=value (any record column or meta tag; 'a,b' means either), e.g.
--select campaign=near_threshold --select decoder_type=envelope_mle,average_mle.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from atomloss.analysis import Dataset

KINDS: dict[str, str] = {
    "ler": "logical error rate against p per distance",
    "per-round": "per-round rate against p per distance, with effective-distance fits",
    "threshold-vs-composition": "collapse threshold against the loss contribution",
    "collapse": "scaling-collapse plot of the threshold fit",
    "effective-distance": "effective distance against composition or distance",
    "distance-scaling": "per-round rate against d, with Lambda",
    "compare": "error-rate ratio of two decoder selections",
    "cube": "configuration cube with edge ratios",
    "square": "decoder x schedule square with edge ratios",
    "panels": "effective distance of the order/boundary settings in a 2 x 2 grid",
}


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        name,
        help="Paper-style figures from result files",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--results",
        nargs="+",
        required=True,
        metavar="GLOB",
        help="result files, directories or glob patterns ('**' recursive)",
    )
    common.add_argument(
        "--select",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="keep records whose column KEY equals VALUE ('a,b': either); repeatable",
    )
    common.add_argument(
        "-o", "--output", required=True, metavar="FIG", help="figure file (.pdf, .png, .svg, ...)"
    )
    common.add_argument(
        "--style", choices=("paper", "default"), default="default", help="default: default"
    )
    common.add_argument("--dpi", type=int, default=None, help="raster resolution")
    common.add_argument("--title", default=None, help="figure title")
    fit = argparse.ArgumentParser(add_help=False)
    fit.add_argument("--method", choices=("wls", "glm"), default="wls", help="default: wls")
    fit.add_argument(
        "--min-errors",
        type=int,
        default=None,
        metavar="N",
        help="leave out points with fewer errors (default: 10 for wls, 0 for glm)",
    )
    collapse = argparse.ArgumentParser(add_help=False)
    collapse.add_argument("--distances", default=None, metavar="D,D,...", help="fit only these")
    collapse.add_argument("--bootstrap", type=int, default=200, metavar="N", help="default: 200")
    collapse.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    collapse.add_argument(
        "--min-errors", type=int, default=1, metavar="N", help="default: 1 (as analyze)"
    )
    point = argparse.ArgumentParser(add_help=False)
    point.add_argument("--d", type=int, required=True, help="code distance")
    where = point.add_mutually_exclusive_group()
    where.add_argument("--p", type=float, default=None, help="physical error rate")
    where.add_argument("--p-index", type=int, default=None, help="index into the p grid")
    point.add_argument("--per-round", action="store_true", help="per-round rates")

    kinds = parser.add_subparsers(dest="kind", metavar="KIND", required=True)
    parents: dict[str, list[argparse.ArgumentParser]] = {
        "ler": [common, fit],
        "per-round": [common, fit],
        "threshold-vs-composition": [common, collapse],
        "collapse": [common, collapse],
        "effective-distance": [common, fit],
        "distance-scaling": [common, fit],
        "compare": [common],
        "cube": [common, point],
        "square": [common, point],
        "panels": [common],
    }
    subs = {
        key: kinds.add_parser(key, help=text, description=text, parents=parents[key])
        for key, text in KINDS.items()
    }
    for key in ("ler", "per-round"):
        subs[key].add_argument(
            "--by", action="append", default=None, metavar="KEY", help="panel per value (series)"
        )
        subs[key].add_argument("--no-fit", action="store_true", help="no effective-distance fits")
    thr = subs["threshold-vs-composition"]
    thr.add_argument("--jobs", type=int, default=1, metavar="N", help="fit in N processes")
    thr.add_argument(
        "--table",
        default=None,
        metavar="FILE",
        help="also write the fits (.toml: atomloss.thresholds/1 lookup table; .csv, .json: rows)",
    )
    ed = subs["effective-distance"]
    ed.add_argument(
        "--x",
        choices=("composition", "distance", "relative"),
        default="composition",
        help="x axis (default: composition)",
    )
    ed.add_argument("--d", default=None, metavar="D,D,...", help="--x composition: distances")
    ed.add_argument("--composition", default=None, help="--x distance: composition (pX_lY)")
    ed.add_argument(
        "--distances", default=None, metavar="D,D,...", help="--x relative: average over these"
    )
    ds_ = subs["distance-scaling"]
    ds_.add_argument("--ratio-a", nargs="+", default=None, metavar="K=V", help="arrow from")
    ds_.add_argument("--ratio-b", nargs="+", default=None, metavar="K=V", help="arrow to")
    cmp = subs["compare"]
    cmp.add_argument("--a", nargs="+", required=True, metavar="SEL", help="numerator selection")
    cmp.add_argument("--b", nargs="+", required=True, metavar="SEL", help="denominator selection")
    cmp.add_argument(
        "--on", action="append", default=None, metavar="KEY", help="match columns (setup, d, p)"
    )
    cmp.add_argument("--per-round", action="store_true", help="ratio of per-round rates")
    cmp.add_argument("--x", choices=("p", "composition"), default="p", help="default: p")
    cmp.add_argument("--d", default=None, metavar="D,D,...", help="only these distances")
    cmp.add_argument("--p-index", type=int, default=None, help="--x composition: grid point")
    subs["square"].add_argument(
        "--protocol", type=int, choices=(0, 1), default=1, help="0: Meteor, 1: N0/N3 (default)"
    )
    panels = subs["panels"]
    panels.add_argument(
        "--kind",
        dest="panel_kind",
        choices=("all-loss", "relative"),
        default="all-loss",
        help="default: all-loss",
    )
    panels.add_argument("--composition", default="p0.0_l1.0", help="all-loss: composition")
    panels.add_argument("--distances", default=None, metavar="D,D,...", help="relative: average")
    return parser


def _ints(text: str | None) -> list[int] | None:
    if text is None:
        return None
    try:
        return [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"expected comma-separated integers, got {text!r}") from None


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------


def _ler(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.plotting.rates import ler_vs_p

    return ler_vs_p(
        ds,
        per_round=args.kind == "per-round",
        fit=not args.no_fit,
        by=tuple(args.by or ("series",)),
        method=args.method,
        min_errors=args.min_errors,
    )


def _threshold(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.plotting.threshold import (
        fit_thresholds,
        threshold_vs_composition,
        write_thresholds,
    )

    if args.jobs < 1:
        raise ValueError(f"--jobs must be >= 1, got {args.jobs}")
    kwargs: dict[str, Any] = {
        "distances": _ints(args.distances),
        "min_errors": args.min_errors,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
    }
    if args.jobs == 1:
        fits = fit_thresholds(ds, **kwargs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        import scipy.optimize  # noqa: F401  (imported once, inherited by the forked workers)

        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
            fits = fit_thresholds(ds, **kwargs, map_fn=pool.map)
    if args.table:
        write_thresholds(args.table, ds, fits, source=" ".join(args.results))
        print(f"wrote {args.table}", file=sys.stderr)
    return threshold_vs_composition(ds, fits=fits)


def _collapse(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.plotting.threshold import collapse

    return collapse(
        ds,
        distances=_ints(args.distances),
        min_errors=args.min_errors,
        bootstrap=args.bootstrap,
        seed=args.seed,
    )


def _effective_distance(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.plotting import distance

    fit = {"method": args.method, "min_errors": args.min_errors}
    if args.x == "composition":
        return distance.effective_distance_vs_composition(ds, d=_ints(args.d), **fit)
    if args.x == "distance":
        return distance.effective_distance_vs_distance(ds, composition=args.composition, **fit)
    return distance.relative_distance_vs_composition(ds, distances=_ints(args.distances), **fit)


def _distance_scaling(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.cli.analyze import parse_criteria
    from atomloss.plotting.distance import distance_scaling

    ratio = None
    if args.ratio_a or args.ratio_b:
        if not (args.ratio_a and args.ratio_b):
            raise ValueError("--ratio-a and --ratio-b go together")
        ratio = (parse_criteria(args.ratio_a), parse_criteria(args.ratio_b))
    return distance_scaling(ds, ratio=ratio, method=args.method, min_errors=args.min_errors)


def _compare(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.cli.analyze import parse_criteria
    from atomloss.plotting.compare import decoder_ratios

    return decoder_ratios(
        ds,
        parse_criteria(args.a, bare="decoder"),
        parse_criteria(args.b, bare="decoder"),
        on=tuple(args.on or ("setup", "d", "p")),
        per_round=args.per_round,
        x=args.x,
        d=_ints(args.d),
        p_index=args.p_index,
    )


def _cube(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.plotting import cube

    point = {"d": args.d, "p": args.p, "p_index": args.p_index, "per_round": args.per_round}
    if args.kind == "cube":
        return cube.configuration_cube(ds, **point)
    return cube.decoder_schedule_ablation(ds, **point, protocol=args.protocol)


def _panels(ds: Dataset, args: argparse.Namespace) -> Figure:
    from atomloss.plotting.cube import configuration_panels

    return configuration_panels(
        ds,
        kind=args.panel_kind,
        composition=args.composition,
        distances=_ints(args.distances),
    )


HANDLERS: dict[str, Callable[[Dataset, argparse.Namespace], Figure]] = {
    "ler": _ler,
    "per-round": _ler,
    "threshold-vs-composition": _threshold,
    "collapse": _collapse,
    "effective-distance": _effective_distance,
    "distance-scaling": _distance_scaling,
    "compare": _compare,
    "cube": _cube,
    "square": _cube,
    "panels": _panels,
}


def run(args: argparse.Namespace) -> int:
    from atomloss.analysis.dataset import load_results
    from atomloss.cli.analyze import parse_criteria
    from atomloss.plotting.common import save_figure
    from atomloss.plotting.style import paper_style
    from atomloss.results import ResultFormatError

    try:
        criteria = parse_criteria(args.select)
        ds = load_results(args.results)
    except (ValueError, FileNotFoundError, ResultFormatError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    if not len(ds):
        print(f"error: no result records in {' '.join(args.results)}", file=sys.stderr)
        return 3
    style = paper_style() if args.style == "paper" else contextlib.nullcontext()
    try:
        ds = ds.select(**criteria)
        if not len(ds):
            print("error: no records match the selection", file=sys.stderr)
            return 3
        with style:
            fig = HANDLERS[args.kind](ds, args)
            if args.title:
                fig.suptitle(args.title)
            save_figure(fig, args.output, dpi=args.dpi)
    except (KeyError, ValueError, OSError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {message}", file=sys.stderr)
        return 3
    print(f"wrote {args.output}", file=sys.stderr)
    return 0
