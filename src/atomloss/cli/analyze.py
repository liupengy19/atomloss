"""atomloss analyze: Per-round rates, effective distance, thresholds, scaling, comparisons.

Loads result files (see atomloss.analysis.dataset), keeps the records matching every --select,
groups them (--by; default per analysis, normally by 'series': one config family, merged across
files such as a separate _d9 run) and prints one table row per group. --out writes the full rows
as .csv, .toml or .json.

  per-round           per-round rate of every record (rounds from the result, fold P > 1/2)
  effective-distance  slope of ln(eps) vs ln(p) per series and distance (WLS or binomial GLM)
  threshold           scaling-collapse fit eps = a + b x + c x^2, x = (p - pc) d^(1/nu)
  crossing            pairwise crossings of the ln(eps) vs ln(p) curves of two distances
  distance-scaling    ln(eps) = alpha + beta d per p, Lambda = exp(-2 beta)
  compare             ratio of two decoders (paired errors when they decoded the same shots)
  timeouts            LER bounds from timed-out shots

Selectors: --select key=value (any record column or meta tag; 'a,b' means either; numbers and
true/false are parsed), e.g. --select campaign=near_threshold --select d=5,7.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from atomloss.analysis.dataset import Dataset

ANALYSES: dict[str, str] = {
    "per-round": "per-round rate of every record",
    "effective-distance": "slope of ln(eps) against ln(p) per series and distance",
    "threshold": "scaling-collapse threshold fit per series",
    "crossing": "pairwise curve crossings per series",
    "distance-scaling": "ln(eps) = alpha + beta d per series and p; Lambda = exp(-2 beta)",
    "compare": "error-rate ratio of two decoder selections",
    "timeouts": "LER bounds from timed-out shots",
}
# Order of columns used to sort and print group descriptions.
LEAD = ("campaign", "decoder", "variant", "experiment", "composition", "dir")


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        name,
        help="Analyses: per-round, effective distance, threshold, scaling, compare",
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
        "--out", default=None, metavar="FILE", help="also write the rows to FILE (.csv/.toml/.json)"
    )
    grouped = argparse.ArgumentParser(add_help=False)
    grouped.add_argument(
        "--by",
        action="append",
        default=None,
        metavar="KEY",
        help="group by column KEY (repeatable; default depends on the analysis)",
    )
    boot = argparse.ArgumentParser(add_help=False)
    boot.add_argument("--bootstrap", type=int, default=200, metavar="N", help="default: 200")
    boot.add_argument("--seed", type=int, default=0, help="bootstrap seed (default: 0)")
    fit = argparse.ArgumentParser(add_help=False)
    fit.add_argument("--method", choices=("wls", "glm"), default="wls", help="default: wls")
    fit.add_argument(
        "--min-errors",
        type=int,
        default=None,
        metavar="N",
        help="leave out points with fewer errors (default: 10 for wls, 0 for glm)",
    )

    analyses = parser.add_subparsers(dest="analysis", metavar="ANALYSIS", required=True)
    parents: dict[str, list[argparse.ArgumentParser]] = {
        "per-round": [common],
        "effective-distance": [common, grouped, fit],
        "threshold": [common, grouped, boot],
        "crossing": [common, grouped, boot],
        "distance-scaling": [common, grouped, fit],
        "compare": [common],
        "timeouts": [common],
    }
    subs = {
        key: analyses.add_parser(key, help=text, description=text, parents=parents[key])
        for key, text in ANALYSES.items()
    }
    subs["effective-distance"].add_argument(
        "--mean-over-d",
        action="store_true",
        help="average slope/d over the distances of each group (the relative distance)",
    )
    for key in ("threshold", "crossing"):
        subs[key].add_argument(
            "--min-errors",
            type=int,
            default=1,
            metavar="N",
            help="leave out points with fewer errors (default: 1)",
        )
    subs["threshold"].add_argument(
        "--distances", default=None, metavar="D,D,...", help="fit only these distances"
    )
    subs["threshold"].add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="fit groups in N worker processes (default: 1; results do not depend on N)",
    )
    subs["crossing"].add_argument(
        "--pairs",
        nargs="+",
        default=None,
        metavar="D1,D2",
        help="distance pairs (default: consecutive distances of each group)",
    )
    cmp = subs["compare"]
    cmp.add_argument(
        "--a",
        nargs="+",
        required=True,
        metavar="SEL",
        help="decoder label, or KEY=VALUE criteria, of the numerator",
    )
    cmp.add_argument("--b", nargs="+", required=True, metavar="SEL", help="the denominator")
    cmp.add_argument(
        "--on",
        action="append",
        default=None,
        metavar="KEY",
        help="columns that must match (repeatable; default: setup, d, p)",
    )
    cmp.add_argument("--per-round", action="store_true", help="ratio of per-round rates")
    subs["timeouts"].add_argument(
        "--all", action="store_true", help="also list records without timeouts"
    )
    return parser


# ------------------------------------------------------------------------------------------------
# Argument parsing helpers (no heavy imports)
# ------------------------------------------------------------------------------------------------


def parse_value(text: str) -> Any:
    """``true``/``false``, int, float, else the string itself."""
    low = text.strip().lower()
    if low in ("true", "false"):
        return low == "true"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def parse_criteria(items: Sequence[str], *, bare: str | None = None) -> dict[str, Any]:
    """``["k=v", "k2=a,b"]`` -> ``{"k": v, "k2": [a, b]}``; a bare word maps to ``bare``."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            if bare is None:
                raise ValueError(f"expected KEY=VALUE, got {item!r}")
            key, value = bare, item
        key = key.strip()
        if not key:
            raise ValueError(f"empty key in {item!r}")
        parts = [parse_value(v) for v in value.split(",")]
        out[key] = parts[0] if len(parts) == 1 else parts
    return out


def _ints(text: str) -> list[int]:
    try:
        return [int(v) for v in text.split(",") if v.strip()]
    except ValueError:
        raise ValueError(f"expected comma-separated integers, got {text!r}") from None


# ------------------------------------------------------------------------------------------------
# Analyses
# ------------------------------------------------------------------------------------------------


def _sort_rows(rows: list[dict[str, Any]], keys: Sequence[str]) -> list[dict[str, Any]]:
    from atomloss.analysis.dataset import sort_key

    order = [k for k in (*LEAD, *keys) if any(k in r for r in rows)]
    return sorted(rows, key=lambda r: sort_key(tuple(r.get(k) for k in order)))


def _lead(rows: Sequence[Mapping[str, Any]], extra: Sequence[str]) -> list[str]:
    """Descriptive and key columns present in the rows, in print order."""
    present: dict[str, None] = {}
    for row in rows:
        present.update(dict.fromkeys(row))
    cols = [c for c in (*LEAD, *extra) if c in present]
    return list(dict.fromkeys(cols))


def _key_columns(by: Sequence[str]) -> list[str]:
    return [k for k in by if k not in LEAD]


def _per_round(ds: Dataset, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.per_round import per_round

    pr = per_round(ds)
    rows = []
    for i, r in enumerate(ds):
        rows.append(
            {
                **{k: r.get(k) for k in LEAD},
                "name": r.name,
                "d": r.d,
                "p": r.p,
                "rounds": r.rounds,
                "N": r.N,
                "E": r.E,
                "ler": r.ler,
                "ler_se": r.se,
                "eps": float(pr.eps[i]),
                "eps_se": float(pr.se[i]),
                "eps_lo": float(pr.lo[i]),
                "eps_hi": float(pr.hi[i]),
                "file": r.file,
            }
        )
    rows = _sort_rows(rows, ("name", "d", "p"))
    cols = [*_lead(rows, ("name",)), "d", "p", "rounds", "N", "E", "ler±", "eps±", "eps_lo"]
    return rows, [*cols, "eps_hi"]


def _effective_distance(
    ds: Dataset, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.effective_distance import (
        DEFAULT_BY,
        effective_distance,
        mean_relative_distance,
    )

    by = tuple(args.by or DEFAULT_BY)
    results = effective_distance(ds, by, method=args.method, min_errors=args.min_errors)
    if args.mean_over_d:
        rows = _sort_rows([r.row() for r in mean_relative_distance(results)], by)
        return rows, [*_lead(rows, _key_columns(by)), "distances", "relative±"]
    rows = _sort_rows([r.row() for r in results], (*by, "d"))
    cols = [*_lead(rows, _key_columns(by)), "d", "slope±", "relative±", "chi2", "dof", "points"]
    return rows, [*cols, "note"]


def _threshold(ds: Dataset, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.threshold import DEFAULT_BY, threshold

    by = tuple(args.by or DEFAULT_BY)
    distances = _ints(args.distances) if args.distances else None
    if args.jobs < 1:
        raise ValueError(f"--jobs must be >= 1, got {args.jobs}")
    kwargs: dict[str, Any] = {
        "distances": distances,
        "min_errors": args.min_errors,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
    }
    if args.jobs == 1:
        results = threshold(ds, by, **kwargs)
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        import scipy.optimize  # noqa: F401  (imported once, inherited by the forked workers)

        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=context) as pool:
            results = threshold(ds, by, **kwargs, map_fn=pool.map)
    rows = _sort_rows([r.row() for r in results], by)
    cols = [*_lead(rows, _key_columns(by)), "distances", "pc±", "pc_lo", "pc_hi", "nu±"]
    return rows, [*cols, "chi2_red", "points", "note"]


def _crossing(ds: Dataset, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.threshold import DEFAULT_BY, crossings

    by = tuple(args.by or DEFAULT_BY)
    pairs = None
    if args.pairs:
        pairs = []
        for text in args.pairs:
            values = _ints(text)
            if len(values) != 2:
                raise ValueError(f"a pair is two distances 'D1,D2', got {text!r}")
            pairs.append((values[0], values[1]))
    results = crossings(
        ds, pairs, by, min_errors=args.min_errors, bootstrap=args.bootstrap, seed=args.seed
    )
    rows = _sort_rows([r.row() for r in results], (*by, "d1", "d2"))
    cols = [*_lead(rows, _key_columns(by)), "d1", "d2", "pc±", "pc_lo", "pc_hi", "roots"]
    return rows, [*cols, "note"]


def _distance_scaling(
    ds: Dataset, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.distance_scaling import DEFAULT_BY, distance_scaling

    by = tuple(args.by or DEFAULT_BY)
    results = distance_scaling(ds, by, method=args.method, min_errors=args.min_errors)
    rows = _sort_rows([r.row() for r in results], by)
    cols = [*_lead(rows, _key_columns(by)), "p", "distances", "lam±", "lam_lo", "lam_hi"]
    return rows, [*cols, "beta±", "chi2", "dof", "note"]


def _compare(ds: Dataset, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.compare import DEFAULT_ON, compare, match

    a = parse_criteria(args.a, bare="decoder")
    b = parse_criteria(args.b, bare="decoder")
    on = tuple(args.on or DEFAULT_ON)
    _, missing_a, missing_b = match(ds, a, b, on)
    results = compare(ds, a, b, on=on, per_round=args.per_round)
    if missing_a or missing_b:
        print(
            f"note: {missing_a} record(s) of --a and {missing_b} of --b have no partner",
            file=sys.stderr,
        )
    rows = _sort_rows([r.row() for r in results], on)
    cols = [*_lead(rows, [c for c in on if c not in LEAD]), "a", "b", "rate_a", "rate_b"]
    cols += ["ratio", "ratio_lo", "ratio_hi", "paired", "a_only", "b_only", "mcnemar_p"]
    return rows, cols


def _timeouts(ds: Dataset, args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    from atomloss.analysis.timeouts import timeouts

    rows = []
    for t in timeouts(ds, only_nonzero=not args.all):
        r = t.record
        rows.append({**{k: r.get(k) for k in LEAD}, **t.row()})
    rows = _sort_rows(rows, ("d", "p"))
    cols = [*_lead(rows, ()), "d", "p", "N", "E", "timeouts", "hard_timeouts", "fraction"]
    return rows, [*cols, "ler", "ler_lo", "ler_hi", "eps_lo", "eps_hi"]


HANDLERS: dict[
    str, Callable[[Dataset, argparse.Namespace], tuple[list[dict[str, Any]], list[str]]]
] = {
    "per-round": _per_round,
    "effective-distance": _effective_distance,
    "threshold": _threshold,
    "crossing": _crossing,
    "distance-scaling": _distance_scaling,
    "compare": _compare,
    "timeouts": _timeouts,
}


def run(args: argparse.Namespace) -> int:
    from atomloss.analysis.dataset import load_results
    from atomloss.analysis.table import format_table, write_rows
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
    try:
        ds = ds.select(**criteria)
        if not len(ds):
            print("error: no records match the selection", file=sys.stderr)
            return 3
        rows, columns = HANDLERS[args.analysis](ds, args)
    except (KeyError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"error: {message}", file=sys.stderr)
        return 3
    print(format_table(rows, columns))
    if args.out:
        try:
            write_rows(args.out, rows)
        except (ValueError, OSError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 3
        print(f"wrote {len(rows)} rows to {args.out}", file=sys.stderr)
    return 0
