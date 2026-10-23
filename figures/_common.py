"""Shared command line, data loading and output of the figure scripts (not a figure itself).

Every script reads the campaign directories it needs below ``--results-root`` (default
``results``, where ``atomloss batch`` writes the runs of the ``specs/`` campaigns), selects
records by their columns (decoder type, variant, experiment, composition, distance), so any
directory layout below a campaign works, and writes its figures and a CSV of the plotted numbers
to ``--out`` (default ``figures/out``). A figure whose data is missing is skipped with a note.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import os
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence, Sized
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from atomloss.analysis import Dataset, ThresholdFit

ROOT = Path(__file__).resolve().parents[1]
# The eleven Pauli/loss mixes of the paper: p{X}_l{Y}, X = 0.0, 0.1, ..., 1.0, Y = 1 - X.
COMPOSITIONS = tuple(f"p{x / 10}_l{(10 - x) / 10}" for x in range(11))


def parser(description: str | None, *, thresholds: bool = False) -> argparse.ArgumentParser:
    """The common options (``thresholds``: also ``--bootstrap``, ``--seed``, ``--jobs``)."""
    p = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--results-root",
        type=Path,
        default=ROOT / "results",
        help="directory holding the campaign directories (default: results)",
    )
    p.add_argument(
        "--out", type=Path, default=ROOT / "figures" / "out", help="default: figures/out"
    )
    p.add_argument("--format", default="pdf", help="figure format (default: pdf)")
    p.add_argument("--plain", action="store_true", help="matplotlib defaults, not the paper style")
    if thresholds:
        p.add_argument("--bootstrap", type=int, default=200, help="threshold bootstrap samples")
        p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
        p.add_argument(
            "--jobs",
            type=int,
            default=min(16, os.process_cpu_count() or 1),
            help="processes for the threshold fits (default: min(16, CPUs))",
        )
    return p


MLE = ("envelope_mle", "average_mle")
MATCHING = ("envelope_matching", "marginal_matching")


@functools.cache
def _campaign(root: Path, campaign: str) -> Dataset:
    from atomloss.analysis import load_results

    directory = root / campaign
    if not directory.is_dir():
        from atomloss.analysis import Dataset

        return Dataset()
    return load_results(directory)


def load(
    root: Path,
    campaign: str,
    *,
    compositions: Sequence[str] | None = COMPOSITIONS,
    **criteria: Any,
) -> Dataset:
    """Records of the result files below ``root/campaign`` (any layout, e.g.
    ``<family>/<variant>/<composition>.json`` with several decoders per file, or one decoder per
    file below a directory per decoder label) that match ``criteria`` (``Dataset.select``) and
    lie in ``compositions`` (None: any)."""
    ds = _campaign(root, campaign)
    if not len(ds):
        return ds
    if compositions is not None:
        ds = ds.where(lambda r: r.get("composition") in compositions)
    return ds.select(**criteria) if criteria and len(ds) else ds


def distances_in(ds: Dataset, wanted: Sequence[int]) -> tuple[int, ...]:
    """The distances of ``wanted`` that every series of ``ds`` has (all common ones when none of
    ``wanted`` is), so a figure adapts to smaller runs."""
    from atomloss.plotting import series_info

    have = [set(info.distances) for info in series_info(ds).values()]
    common = set.intersection(*have) if have else set()
    return tuple(d for d in wanted if d in common) or tuple(sorted(common))


def require(ds: Sized, what: str) -> bool:
    """False (and a note on stderr) when ``ds`` (records or rows) is empty: the output is
    skipped."""
    if len(ds):
        return True
    print(f"skipped {what}: no result files", file=sys.stderr)
    return False


@contextlib.contextmanager
def style(args: argparse.Namespace) -> Iterator[None]:
    from atomloss.plotting.style import paper_style

    with paper_style() if not args.plain else contextlib.nullcontext():
        yield


def save(fig: Figure, args: argparse.Namespace, name: str) -> Path:
    from atomloss.plotting import save_figure

    path = args.out / f"{name}.{args.format}"
    save_figure(fig, path)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def table(args: argparse.Namespace, name: str, rows: Sequence[Mapping[str, Any]]) -> Path:
    from atomloss.analysis import write_rows

    path = args.out / f"{name}.csv"
    write_rows(path, rows)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def text(args: argparse.Namespace, filename: str, content: str) -> Path:
    """Write a text output (e.g. a LaTeX table) to ``--out``."""
    from atomloss.util.atomic import write_text_atomic

    path = args.out / filename
    write_text_atomic(path, content)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return path


def tagged(rows: Iterable[Mapping[str, Any]], **tags: Any) -> list[dict[str, Any]]:
    """Rows with extra leading columns."""
    return [{**tags, **row} for row in rows]


def fit_thresholds(
    ds: Dataset,
    args: argparse.Namespace,
    *,
    distances: Sequence[int] | None = None,
) -> list[ThresholdFit]:
    """Collapse fits per series, in ``args.jobs`` processes (results do not depend on it)."""
    from atomloss.plotting import fit_thresholds as fit

    kwargs: dict[str, Any] = {
        "distances": distances,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
    }
    if args.jobs <= 1:
        return fit(ds, **kwargs)
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    import scipy.optimize  # noqa: F401  (imported once, inherited by the forked workers)

    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("fork")) as pool:
        return fit(ds, **kwargs, map_fn=pool.map)


def run(main: Callable[[list[str] | None], int]) -> None:
    """Script entry point: exit with ``main``'s status."""
    raise SystemExit(main(None))
