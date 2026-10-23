"""atomloss run: Run a config: sample, decode, write results (resumable)."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atomloss.config.schema import LOG_LEVELS

if TYPE_CHECKING:
    from atomloss.config import Config, Point
    from atomloss.results import ResultFile
    from atomloss.sim.engine import EngineOptions, Preparer

log = logging.getLogger("atomloss.cli.run")

EXIT_OK = 0
EXIT_FAILED = 2
EXIT_CONFIG = 3
EXIT_INTERRUPTED = 130


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Run a config: sample, decode, write results (resumable)",
        description=(
            "Sample and decode every point of CONFIG on this machine and write the result JSON "
            "(results/ mirrors configs/). Completed work is kept in a ledger next to the result, "
            "so an interrupted run resumes where it stopped. Exit codes: 0 done, 2 some point "
            "failed, 3 config error, 130 interrupted."
        ),
    )
    p.add_argument("config", type=Path, metavar="CONFIG", help="atomloss/1 TOML config")
    p.add_argument(
        "--workers",
        metavar="N|physical",
        help="worker processes: N, 'physical' (physical cores - 2) or 'auto' (CPUs - 2); "
        "default: [runtime].workers (0 = auto)",
    )
    p.add_argument(
        "--points",
        nargs="+",
        action="extend",
        metavar="SEL",
        help="run a subset of points: d=5,7 and/or p=0:2 (p index slice, half-open), p=1,3 "
        "or p=0.0103 (a value of [sweep].p)",
    )
    p.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="resume from the ledger (default); --no-resume starts fresh (old ledger kept as .bak)",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="start fresh, also when the ledger belongs to another config or the result file "
        "has another sample layout (rng_layout; both kept as .bak)",
    )
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="rerun failed points (they stay failed on resume otherwise; a point with a failed "
        "decoder is redone from scratch)",
    )
    p.add_argument("--max-shots", type=int, metavar="N", help="override [stopping].max_shots")
    p.add_argument("--max-seconds", type=float, metavar="S", help="override [stopping].max_seconds")
    p.add_argument(
        "--save-shots", action="store_true", help="also write per-shot data (<stem>.shots/*.npz)"
    )
    p.add_argument(
        "--save-syndromes",
        action="store_true",
        help="also write the sampled detection events and heralds (<stem>.shots/*.syndromes.npz)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print the points, circuit sizes and the first loop, then exit",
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
    p.add_argument("--log-level", choices=LOG_LEVELS, help="default: [runtime].log_level")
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
    preparer: Preparer | None = None,
    options: EngineOptions | None = None,
) -> int:
    """``atomloss run`` with an optional decoder ``preparer`` and engine ``options`` (tests)."""
    from atomloss.config import ConfigError, load_config

    try:
        with warnings.catch_warnings(record=True) as config_warnings:  # logged below
            warnings.simplefilter("always")
            cfg = _apply_overrides(load_config(args.config), args)
    except ConfigError as exc:
        print(f"error: {args.config}: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except OSError as exc:
        print(f"error: cannot read {args.config}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_CONFIG

    from atomloss.results import LedgerError, LedgerLocked, result_path
    from atomloss.sim.engine import LayoutMismatch, RunInterrupted, run_config
    from atomloss.sim.plan import PointSelection
    from atomloss.sim.pool import resolve_workers

    try:
        workers = resolve_workers(args.workers if args.workers else cfg.runtime.workers)
        points = cfg.points()
        if args.points:
            points = PointSelection.parse(args.points, cfg.sweep.p).select(points)
            if not points:
                raise ValueError(f"--points {' '.join(args.points)} selects no point")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    level = args.log_level or cfg.runtime.log_level
    log_file = None if args.dry_run else setup_logging(level, args.log_dir)
    for w in config_warnings:
        log.warning("%s: %s", args.config, w.message)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = result_path(args.config, args.configs_root, args.results_root)
    for w in caught:
        log.warning("%s", w.message)

    if args.dry_run:
        _dry_run(cfg, args.config, out, workers, points)
        return EXIT_OK

    if log_file is not None:
        log.info("log file %s", log_file)
    log.info("config %s -> %s (%d points, %d workers)", args.config, out, len(points), workers)
    try:
        result = run_config(
            cfg,
            config_path=args.config,
            out=out,
            workers=workers,
            resume=args.resume,
            force=args.force,
            retry_failed=args.retry_failed,
            points=points,
            command=sys.argv,
            preparer=preparer,
            options=options,
        )
    except RunInterrupted:
        log.warning("interrupted; rerun the same command to resume")
        return EXIT_INTERRUPTED
    except (ConfigError, LedgerError) as exc:
        log.error("%s", exc)
        if isinstance(exc, LedgerError) and not isinstance(exc, LedgerLocked | LayoutMismatch):
            log.error("use --force to discard the ledger and start fresh")
        return EXIT_CONFIG
    failed = [pt for pt in result.points if pt.status == "failed"]
    if failed and not args.retry_failed:
        log.warning(
            "%d point(s) failed (see 'atomloss status %s'); rerun with --retry-failed to retry",
            len(failed),
            out,
        )
    return exit_code(result)


def exit_code(result: ResultFile) -> int:
    """0 when no point failed, else 2."""
    return EXIT_FAILED if any(pt.status == "failed" for pt in result.points) else EXIT_OK


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> Config:
    stopping: dict[str, Any] = {}
    if args.max_shots is not None:
        stopping["max_shots"] = args.max_shots
    if args.max_seconds is not None:
        stopping["max_seconds"] = args.max_seconds
    changes: dict[str, Any] = {}
    if stopping:
        changes["stopping"] = dataclasses.replace(cfg.stopping, **stopping)
    runtime: dict[str, Any] = {}
    if args.save_shots:
        runtime["save_shots"] = True
    if args.save_syndromes:
        runtime["save_syndromes"] = True
    if runtime:
        changes["runtime"] = dataclasses.replace(cfg.runtime, **runtime)
    return dataclasses.replace(cfg, **changes) if changes else cfg


_HANDLER_NAME = "atomloss.cli"


def setup_logging(level: str, log_dir: Path | None) -> Path | None:
    """Log to stderr and to ``log_dir/atomloss-<time>-<pid>.log`` (replacing earlier handlers of
    this function; other handlers, e.g. pytest's, are kept). Returns the log file path."""
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-7s [%(processName)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
    )
    root = logging.getLogger()
    for handler in [h for h in root.handlers if h.get_name() == _HANDLER_NAME]:
        root.removeHandler(handler)
        with contextlib.suppress(Exception):
            handler.close()
    stream = logging.StreamHandler(sys.stderr)
    stream.set_name(_HANDLER_NAME)
    stream.setFormatter(fmt)
    root.addHandler(stream)
    path = None
    if log_dir is not None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = Path(log_dir) / f"atomloss-{stamp}-{os.getpid()}.log"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            file = logging.FileHandler(path, encoding="utf-8")
        except OSError as exc:
            log.warning("cannot open log file %s: %s", path, exc)
            path = None
        else:
            file.set_name(_HANDLER_NAME)
            file.setFormatter(fmt)
            root.addHandler(file)
    root.setLevel(level)
    logging.captureWarnings(True)
    return path


def _dry_run(
    cfg: Config, config_path: Path, out: Path, workers: int, points: tuple[Point, ...]
) -> None:
    from atomloss.circuits import build_circuit
    from atomloss.config import config_hash, physics_hash
    from atomloss.results import ledger_path
    from atomloss.sim.engine import circuit_stats
    from atomloss.sim.plan import LoopSchedule

    m = cfg.sampling.shots_per_pattern
    plan = LoopSchedule(cfg.stopping, m, cfg.sampling.block_patterns).plan(0)
    led = ledger_path(out)
    lines = [
        f"config   {config_path}",
        f"hashes   config {config_hash(cfg)}",
        f"         physics {physics_hash(cfg)}",
        f"result   {out}" + (f" (ledger {led.name} exists)" if led.exists() else ""),
        f"workers  {workers}",
        "decoders "
        + ", ".join(f"{label} ({dec.type.value})" for label, dec in cfg.decoders.items()),
    ]
    if plan is not None:
        lines.append(
            f"loop 0   {plan.shots} shots = {plan.patterns} patterns x m={m} in "
            f"{plan.num_blocks} blocks of <= {plan.block_patterns} patterns"
        )
    s = cfg.stopping
    lines.append(
        f"stopping min_errors={s.min_errors} min_loops={s.min_loops} growth={s.growth:g} "
        f"max_loop_shots={s.max_loop_shots} max_shots={s.max_shots} "
        f"max_seconds={s.max_seconds:g}"
    )
    header = ("d", "p_index", "p", "rounds", "qubits", "detectors", "meas", "loss_sites", "sha256")
    rows: list[tuple[str, ...]] = [header]
    spec = cfg.circuit_spec()
    for pt in points:
        bundle = build_circuit(spec, pt.d, pt.noise)
        c = circuit_stats(bundle)
        rows.append(
            (
                str(pt.d),
                str(pt.p_index),
                f"{pt.p:g}",
                str(bundle.rounds),
                str(c["num_qubits"]),
                str(c["num_detectors"]),
                str(c["num_measurements"]),
                str(c["num_loss_sites"]),
                c["sha256"][:12],
            )
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    lines.append(f"points   {len(points)}")
    lines += ["  " + "  ".join(v.rjust(w) for v, w in zip(r, widths, strict=True)) for r in rows]
    print("\n".join(lines))
