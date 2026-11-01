"""atomloss batch: Run many configs in one worker pool on this machine."""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from atomloss.config.schema import LOG_LEVELS

if TYPE_CHECKING:
    from atomloss.config import Config, Point
    from atomloss.results import ResultFile
    from atomloss.sim.batch import BatchItem
    from atomloss.sim.engine import EngineOptions, Preparer, RunJob

log = logging.getLogger("atomloss.cli.batch")

EXIT_OK = 0
EXIT_FAILED = 2
EXIT_CONFIG = 3
EXIT_INTERRUPTED = 130

DEFAULT_ESTIMATE_SHOTS = 200

type PreparerFactory = Callable[[Config], Preparer | None]


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Run many configs in one worker pool on this machine",
        description=(
            "Run every point (or the --points subset) of every listed config on one pool of "
            "worker processes, longest points first. INPUT is a config, a glob ('**' recurses), a directory (all *.toml "
            "below) or a manifest .txt (one path/glob per line, relative to the manifest, '#' "
            "comments). Every config is loaded and checked before anything starts; results go "
            "to --results-root mirroring --configs-root, each with its own resumable ledger. "
            "Exit codes: 0 done, 2 some point failed, 3 config error (also after a --keep-going "
            "run that skipped invalid configs), 130 interrupted."
        ),
    )
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="config, glob, directory or manifest")
    p.add_argument(
        "--workers",
        metavar="N|physical",
        default="auto",
        help="worker processes: N, 'physical' (physical cores - 2) or 'auto' (CPUs - 2; default)",
    )
    p.add_argument(
        "--max-active-points",
        type=int,
        default=64,
        metavar="N",
        help="points with tasks at a time (more only when workers would idle; default 64)",
    )
    p.add_argument(
        "--points",
        nargs="+",
        metavar="SEL",
        help="run only these points of every config, as in atomloss run: d=5,7 and/or p=0:2 "
        "(p index slice, half-open), p=1,3 or p=0.0103 (p indices and values must exist in every "
        "config); configs without such points are skipped, a later run without --points resumes "
        "the rest; not with --no-skip-existing",
    )
    p.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip configs whose result is complete and of the same config_hash (default); "
        "--no-skip-existing reruns them from scratch (old result and ledger kept as .bak)",
    )
    p.add_argument(
        "--on-stale",
        choices=("error", "rerun", "skip"),
        default="error",
        help="configs whose existing result or ledger has another config_hash (or another "
        "sample layout, rng_layout): refuse to start and list them (default), rerun them from "
        "scratch, or skip them",
    )
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="rerun failed points (a point with a failed decoder is redone from scratch)",
    )
    p.add_argument(
        "--estimate",
        nargs="?",
        type=int,
        const=DEFAULT_ESTIMATE_SHOTS,
        metavar="SHOTS",
        help="decode SHOTS (default 200) calibration shots per point in the pool and print the "
        "estimated core-hours and wall time per config; writes no result",
    )
    p.add_argument(
        "--configs-root",
        type=Path,
        default=Path("configs"),
        metavar="DIR",
        help="root of the config tree mirrored under --results-root (default: configs)",
    )
    p.add_argument(
        "--results-root",
        type=Path,
        default=Path("results"),
        metavar="DIR",
        help="root of the result tree (default: results)",
    )
    p.add_argument(
        "--keep-going",
        action="store_true",
        help="skip invalid configs (with a message) instead of refusing to start",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="print what would be done with each config and exit"
    )
    p.add_argument("--log-level", choices=LOG_LEVELS, default="INFO")
    p.add_argument(
        "--log-dir",
        type=Path,
        default=Path("logs"),
        metavar="DIR",
        help="directory of the log file atomloss-<time>-<pid>.log (default: logs)",
    )
    return p


def run(args: argparse.Namespace) -> int:
    return execute(args)


def execute(
    args: argparse.Namespace,
    *,
    preparers: PreparerFactory | None = None,
    options: EngineOptions | None = None,
) -> int:
    """``atomloss batch`` with optional per-config decoder preparers and engine options (tests)."""
    import dataclasses

    from atomloss.cli.run import exit_code, setup_logging
    from atomloss.config import ConfigError
    from atomloss.results import LedgerError
    from atomloss.sim.batch import expand_inputs, plan_batch
    from atomloss.sim.engine import EngineOptions, RunInterrupted, run_configs
    from atomloss.sim.pool import resolve_workers

    try:
        workers = resolve_workers(args.workers)
        base = options or EngineOptions()
        options = dataclasses.replace(base, max_active_points=args.max_active_points)
        if args.estimate is not None and args.estimate < 1:
            raise ValueError(f"--estimate needs a positive number of shots, got {args.estimate}")
        if args.points and not args.skip_existing:
            raise ValueError(
                "--points cannot be combined with --no-skip-existing (a rerun from scratch would "
                "keep only the selected points)"
            )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    paths, input_errors = expand_inputs(args.inputs)
    items = plan_batch(
        paths,
        configs_root=args.configs_root,
        results_root=args.results_root,
        skip_existing=args.skip_existing,
        on_stale=args.on_stale,
        retry_failed=args.retry_failed,
        input_errors=input_errors,
    )
    try:
        selections = _selections(items, args.points)
    except ValueError as exc:
        print(f"error: --points: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    _print_plan(items, selections, verbose=args.dry_run)
    invalid = [item for item in items if item.action == "invalid"]
    stale = [item for item in items if item.action == "stale"]
    if stale:
        print(
            f"error: {len(stale)} config(s) have a result or ledger that this run cannot "
            "continue (of another config, or of another sample layout); use --on-stale rerun, "
            "--on-stale skip or another --results-root",
            file=sys.stderr,
        )
    if invalid and not args.keep_going:
        print(
            f"error: {len(invalid)} invalid input(s); use --keep-going to skip them",
            file=sys.stderr,
        )
    if stale or (invalid and not args.keep_going):
        return EXIT_CONFIG
    base_code = EXIT_CONFIG if invalid else EXIT_OK
    unselected = sum(1 for item in items if item.runs and selections.get(item.path) == ())
    if unselected:
        print(f"batch: --points selects no point of {unselected} config(s); they are skipped")
    if args.dry_run:
        return base_code

    planned = _jobs(items, preparers, args.retry_failed, selections)
    jobs = [job for _, job in planned]
    if args.estimate is not None:
        setup_logging("WARNING" if args.log_level == "INFO" else args.log_level, None)
        if jobs:
            _estimate(planned, workers, args.estimate, options)
        return base_code

    skipped_failed = any(item.action == "skip_failed" for item in items)
    if not jobs:
        print("nothing to run")
        return max(base_code, EXIT_FAILED if skipped_failed else EXIT_OK)
    log_file = setup_logging(args.log_level, args.log_dir)
    if log_file is not None:
        log.info("log file %s", log_file)
    log.info("batch: %d configs to run with %d workers", len(jobs), workers)
    try:
        results = run_configs(jobs, workers=workers, command=sys.argv, options=options)
    except RunInterrupted:
        log.warning("interrupted; rerun the same command to resume")
        return EXIT_INTERRUPTED
    except (ConfigError, LedgerError) as exc:
        log.error("%s", exc)
        return EXIT_CONFIG
    failed = skipped_failed or any(exit_code(r) == EXIT_FAILED for r in results)
    _print_results(jobs, results)
    return max(base_code, EXIT_FAILED if failed else EXIT_OK)


def _selections(
    items: Sequence[BatchItem], tokens: Sequence[str] | None
) -> dict[Path, tuple[Point, ...]]:
    """``--points`` subset of every config that runs (empty without ``--points``)."""
    from atomloss.sim.plan import PointSelection

    if not tokens:
        return {}
    selections: dict[Path, tuple[Point, ...]] = {}
    for item in items:
        if item.runs and item.cfg is not None:
            selection = PointSelection.parse(tokens, item.cfg.sweep.p)
            selections[item.path] = selection.select(item.cfg.points())
    return selections


def _jobs(
    items: Sequence[BatchItem],
    preparers: PreparerFactory | None,
    retry_failed: bool,
    selections: Mapping[Path, tuple[Point, ...]],
) -> list[tuple[BatchItem, RunJob]]:
    from atomloss.sim.engine import RunJob

    jobs: list[tuple[BatchItem, RunJob]] = []
    for item in items:
        if not item.runs or item.cfg is None or item.out is None:
            continue
        points = selections.get(item.path)
        if points == ():
            continue
        jobs.append(
            (
                item,
                RunJob(
                    cfg=item.cfg,
                    out=item.out,
                    config_path=item.path,
                    points=points,
                    resume=item.action != "rerun",
                    force=item.action == "rerun",
                    retry_failed=retry_failed or item.action == "retry",
                    preparer=preparers(item.cfg) if preparers is not None else None,
                ),
            )
        )
    return jobs


def _print_plan(
    items: Sequence[BatchItem], selections: Mapping[Path, tuple[Point, ...]], *, verbose: bool
) -> None:
    counts = Counter(item.action for item in items)
    order = ("new", "resume", "retry", "rerun", "skip_done", "skip_failed", "skip_stale")
    summary = ", ".join(f"{counts[a]} {a}" for a in (*order, "stale", "invalid") if counts[a])
    print(f"batch: {len(items)} inputs: {summary or 'nothing'}")
    for item in items:
        for note in item.notes:
            print(f"  note: {item.path}: {note}")
        if verbose or item.action in ("invalid", "stale"):
            points = 0
            if item.cfg is not None:
                points = len(selections.get(item.path, item.cfg.points()))
            target = f" -> {item.out}" if item.out is not None else ""
            reason = f": {item.reason}" if item.reason else ""
            print(f"  {item.action:<11} {item.path}{target} ({points} points){reason}")
    sys.stdout.flush()  # before errors on stderr


def _print_results(jobs: Sequence[RunJob], results: Sequence[ResultFile]) -> None:
    statuses = Counter(result.status for result in results)
    print("batch: " + ", ".join(f"{n} {status}" for status, n in sorted(statuses.items())))
    for job, result in zip(jobs, results, strict=True):
        if result.status != "done":
            print(f"  {result.status:<9} {job.out}")


def _estimate(
    planned: Sequence[tuple[BatchItem, RunJob]],
    workers: int,
    shots: int,
    options: EngineOptions,
) -> None:
    import dataclasses
    import time

    from atomloss.sim.engine import calibrate
    from atomloss.sim.estimate import estimate_config

    selected: list[tuple[BatchItem, RunJob]] = []
    for item, job in planned:
        done = {}
        if item.existing is not None and item.action in ("resume", "retry"):
            done = {pt.key: pt.status for pt in item.existing.points}
        finished = {"done", "max_shots", "max_time"} | (set() if job.retry_failed else {"failed"})
        candidates = job.cfg.points() if job.points is None else job.points
        points = tuple(pt for pt in candidates if done.get((pt.d, pt.p_index)) not in finished)
        if points:
            selected.append((item, dataclasses.replace(job, points=points)))
    t0 = time.monotonic()
    todo = [job for _, job in selected]
    calibration = calibrate(todo, shots=shots, workers=workers, options=options)
    elapsed = time.monotonic() - t0
    rows: list[tuple[str, str, str, str, str, str]] = []
    total = 0.0
    flagged = False
    for (item, job), cal in zip(selected, calibration, strict=True):
        resumed = item.existing is not None and item.action in ("resume", "retry")
        earlier = item.existing.points if resumed and item.existing is not None else ()
        est = estimate_config(job.cfg, cal.points, earlier)
        total += est.core_seconds
        flagged = flagged or est.low_confidence
        failed = [pt for pt in cal.points if pt.status == "failed"]
        rows.append(
            (
                str(job.config_path),
                str(len(est.points)),
                f"{est.shots:,}",
                f"{est.core_seconds / 3600:.3g}",
                _hours(est.core_seconds / workers),
                ("*" if est.low_confidence else "") + (" failed" if failed else ""),
            )
        )
    rows.append(("total", "", "", f"{total / 3600:.3g}", _hours(total / workers), ""))
    header = ("config", "points", "shots", "core-h", f"wall@{workers}", "")
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        cells = [row[0].ljust(widths[0])]
        cells += [v.rjust(w) for v, w in zip(row[1:], widths[1:], strict=True)]
        print("  ".join(cells).rstrip())
    print(
        f"calibration: {shots} shots per point, {sum(len(j.points or ()) for j in todo)} points, "
        f"{elapsed:.1f} s; wall times assume the whole pool works on the config (no tail)"
    )
    if flagged:
        print("* fewer than 10 calibration errors for some decoder: its shots are a rough guess")
    if any(job.cfg.stopping.max_seconds > 0 for job in todo):
        print("note: max_seconds guards are not modelled")


def _hours(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.1f}h"
