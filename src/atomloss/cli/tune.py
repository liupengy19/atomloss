"""atomloss tune: Tune Envelope-Matching weights (w_time, w_space) per distance."""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from atomloss.config.schema import LOG_LEVELS

if TYPE_CHECKING:
    from atomloss.config import Config, Point
    from atomloss.decoders.tune import NelderMead, TuneResult, ValuesPlan

EXIT_OK = 0
EXIT_FAILED = 2
EXIT_CONFIG = 3
DEFAULT_SHOTS = 20_000  # = atomloss.decoders.tune.DEFAULT_SHOTS (kept here: light import)
DEFAULT_MAXFEV = 100
DEFAULT_START = (0.1, 0.5)  # = NelderMead().x0
DEFAULT_STEP = (0.1, 0.1)  # = atomloss.decoders.tune.DEFAULT_STEP (NelderMead() = around(x0))
DEFAULT_BOUNDS = (0.0, 0.8)  # = NelderMead().bounds
MAX_WORKERS = 32  # = atomloss.decoders.tune.MAX_WORKERS
POLL_SECONDS = 0.2  # how often the --jobs runner checks its processes


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Tune Envelope-Matching weights (w_time, w_space) per distance",
        description=(
            "For every selected point (d, p) of a config, sample a fixed set of shots once and "
            "run Nelder-Mead over (w_time, w_space) of the Envelope-Matching decoder LABEL "
            "(--start, --step, --bounds, at most --maxfev evaluations), minimising its logical "
            "error rate on those shots. An optional grid prescan (--grid-time, --grid-space) is "
            "evaluated on the same shots first; its best point (or the start, if better) then "
            "starts Nelder-Mead. A point without loss is evaluated once at the start "
            "and gives no weights (they change nothing there). The tuning shots come from a "
            "stream that runs never use. The weights of a distance are the median of the best "
            "weights over its searched p. INPUT is a config, a glob, a directory or a manifest "
            ".txt, as for 'atomloss batch'. Without --values-dir, INPUT names one config, tuned "
            "in this process: the result is printed, and written with --write-config or "
            "--values-out. With --values-dir (needed for several configs), each config is tuned "
            "by its own 'atomloss tune --values-out' process (--jobs at a time), which writes the "
            "values file mirroring --configs-root and its log next to it. A values file of the "
            "same config and settings is resumed (its tuned points outside --points are kept), "
            "or skipped when it is complete; a file that is not a values file is never "
            "overwritten. --table collects the complete values files into one weights table for "
            "the specs. Exit codes: 0 done, 2 some tuning failed or some config has no complete "
            "values file for --table, 3 config error."
        ),
    )
    p.add_argument("inputs", nargs="+", metavar="INPUT", help="config, glob, directory or manifest")
    p.add_argument(
        "--decoder",
        required=True,
        metavar="LABEL",
        help="label of an envelope_matching decoder of every config ([decoders.LABEL])",
    )
    p.add_argument(
        "--points",
        nargs="+",
        action="extend",
        metavar="SEL",
        help="tune a subset of points: d=5,7 and/or p=0:2 (p index slice, half-open), p=1,3 "
        "or p=0.0103 (a value of [sweep].p); default: all points",
    )
    p.add_argument(
        "--shots",
        type=int,
        default=DEFAULT_SHOTS,
        metavar="N",
        help=f"shots per point (default: {DEFAULT_SHOTS})",
    )
    p.add_argument(
        "--workers",
        metavar="N|physical",
        help=f"decode processes per config: N, 'physical' or 'auto' (at most {MAX_WORKERS}); "
        f"default: [runtime].workers (0 = auto) for one config, min({MAX_WORKERS}, CPUs // "
        "--jobs) with --values-dir",
    )
    p.add_argument(
        "--seed", type=int, metavar="S", help="root seed of the shots (default: [sampling].seed)"
    )
    p.add_argument(
        "--maxfev",
        type=int,
        default=DEFAULT_MAXFEV,
        metavar="N",
        help="maximum Nelder-Mead objective evaluations per point (a grid prescan comes on top; "
        f"default: {DEFAULT_MAXFEV})",
    )
    p.add_argument(
        "--start",
        type=float,
        nargs=2,
        metavar=("W_TIME", "W_SPACE"),
        help=f"start point of the search (default: {DEFAULT_START[0]} {DEFAULT_START[1]})",
    )
    p.add_argument(
        "--step",
        type=float,
        nargs=2,
        metavar=("D_TIME", "D_SPACE"),
        help="initial simplex: the start and the start moved by D_TIME in w_time and by D_SPACE "
        "in w_space (a step past a bound goes the other way; default: "
        f"{DEFAULT_STEP[0]} {DEFAULT_STEP[1]})",
    )
    p.add_argument(
        "--bounds",
        type=float,
        nargs=2,
        metavar=("LO", "HI"),
        help=f"bounds of both weights (default: {DEFAULT_BOUNDS[0]:g} {DEFAULT_BOUNDS[1]:g})",
    )
    p.add_argument(
        "--grid-time",
        type=_floats,
        metavar="W,...",
        help="grid prescan: w_time values (with --grid-space: their grid; alone: at the start's "
        "w_space); default: no prescan",
    )
    p.add_argument(
        "--grid-space",
        type=_floats,
        metavar="W,...",
        help="grid prescan: w_space values (alone: at the start's w_time)",
    )
    out = p.add_mutually_exclusive_group()
    out.add_argument(
        "--write-config",
        action="store_true",
        help="write the tuned weights into the decoder's weights table of the config (the file "
        "is rewritten in normalized form: comments are lost)",
    )
    out.add_argument(
        "--values-out",
        type=Path,
        metavar="FILE",
        help="write the tuned weights and per-point results to a values TOML (after every "
        "point, so an interrupted tuning resumes)",
    )
    out.add_argument(
        "--values-dir",
        type=Path,
        metavar="DIR",
        help="tune every config into DIR/<path below --configs-root>.toml, one process per "
        "config, logging to the same path with suffix .log",
    )
    p.add_argument(
        "--configs-root",
        type=Path,
        metavar="DIR",
        help="root of the config tree mirrored under --values-dir (default: configs)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="configs tuned at a time with --values-dir (default: 1)",
    )
    p.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip configs whose values file is complete and of the same config_hash and "
        "settings (default); --no-skip-existing tunes them afresh. An incomplete values file of "
        "the same config and settings is resumed either way",
    )
    p.add_argument(
        "--table",
        type=Path,
        metavar="FILE",
        help="after tuning, write the weights table of the configs' complete values files to "
        "FILE (needs --table-keys and --values-dir or --values-out)",
    )
    p.add_argument(
        "--table-keys",
        metavar="TAG,...",
        help="meta.tags names that key the tables of --table, outermost first (e.g. "
        "search,variant,composition)",
    )
    p.add_argument(
        "--collect-only",
        action="store_true",
        help="tune nothing: only write --table from the existing values files",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="print what would be done with each config and exit"
    )
    p.add_argument("--log-level", choices=LOG_LEVELS, default="INFO", help="default: INFO")
    return p


def _floats(text: str) -> tuple[float, ...]:
    """A comma-separated list of numbers (argparse type)."""
    try:
        values = tuple(float(v) for v in text.split(",") if v.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected numbers separated by commas, got {text!r}"
        ) from None
    if not values:
        raise argparse.ArgumentTypeError(f"expected at least one number, got {text!r}")
    return values


def _method(args: argparse.Namespace) -> NelderMead:
    """The optimiser of the options (``NelderMead()`` with defaults); ValueError if invalid."""
    from atomloss.decoders.tune import NelderMead

    kw: dict[str, Any] = {"maxfev": args.maxfev}
    if args.bounds is not None:
        kw["bounds"] = (args.bounds[0], args.bounds[1])
    x0 = DEFAULT_START if args.start is None else (args.start[0], args.start[1])
    if args.grid_time or args.grid_space:
        kw["grid"] = (args.grid_time or (x0[0],), args.grid_space or (x0[1],))
    if args.start is None and args.step is None:
        return NelderMead(**kw)
    step = DEFAULT_STEP if args.step is None else (args.step[0], args.step[1])
    return NelderMead.around(x0, step, **kw)


@dataclass(frozen=True, slots=True)
class _Job:
    """One config to tune and its values file (None: print / --write-config only)."""

    path: Path
    cfg: Config
    points: tuple[Point, ...]
    values: Path | None
    plan: ValuesPlan


def run(args: argparse.Namespace) -> int:
    try:
        keys = _check_options(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG

    from atomloss.sim.batch import expand_inputs

    paths, input_errors = expand_inputs(args.inputs, base=Path())
    errors = [f"{where}: {reason}" for where, reason in input_errors]
    if not paths and not errors:
        errors.append(f"{' '.join(args.inputs)}: no config to tune")
    if len(paths) > 1 and args.values_dir is None:
        errors.append(f"{len(paths)} configs: tuning several configs needs --values-dir")
    jobs: list[_Job] = []
    if not errors:
        jobs, errors = _plan(paths, args, keys)
    for message in errors:
        print(f"error: {message}", file=sys.stderr)
    if errors:
        return EXIT_CONFIG

    if args.collect_only:
        if args.dry_run:
            print(f"tune: would collect the values files of {len(jobs)} configs into {args.table}")
    elif args.dry_run or args.values_dir is not None:
        _print_plan(jobs, verbose=args.dry_run)
    if args.dry_run:
        return EXIT_OK
    code = EXIT_OK
    if not args.collect_only:
        code = _tune_here(jobs[0], args) if args.values_dir is None else _tune_processes(jobs, args)
    if args.table is not None:
        code = max(code, _collect(jobs, args.table, keys, args.decoder))
    return code


def _check_options(args: argparse.Namespace) -> list[str]:
    """Option rules that need no config; returns the --table-keys."""
    if args.shots < 1 or args.maxfev < 1:
        raise ValueError("--shots and --maxfev must be >= 1")
    if args.jobs < 1:
        raise ValueError(f"--jobs must be >= 1, got {args.jobs}")
    if args.values_dir is None:
        if args.jobs > 1:
            raise ValueError("--jobs needs --values-dir")
        if args.configs_root is not None:
            raise ValueError("--configs-root needs --values-dir")
    if (args.table is None) != (args.table_keys is None):
        raise ValueError("--table and --table-keys go together")
    if args.table is not None and args.values_dir is None and args.values_out is None:
        raise ValueError("--table collects values files: use --values-dir or --values-out")
    if args.collect_only and args.table is None:
        raise ValueError("--collect-only needs --table")
    keys = [k.strip() for k in (args.table_keys or "").split(",") if k.strip()]
    if args.table_keys is not None and (not keys or len(set(keys)) != len(keys)):
        raise ValueError(f"--table-keys needs distinct tag names, got {args.table_keys!r}")
    if args.workers is not None:
        from atomloss.sim.pool import resolve_workers

        resolve_workers(args.workers)
    _method(args)
    return keys


def _plan(
    paths: Sequence[Path], args: argparse.Namespace, keys: Sequence[str]
) -> tuple[list[_Job], list[str]]:
    """Load and check every config and decide what to do with its values file."""
    import warnings

    from atomloss.config import ConfigError, EnvelopeMatchingConfig, load_config
    from atomloss.decoders.tune import (
        WEIGHTS_SCHEMA,
        ValuesPlan,
        plan_values,
        read_output,
        tune_settings,
    )
    from atomloss.results.io import ResultPathWarning, result_path
    from atomloss.sim.plan import PointSelection

    method = _method(args)
    configs_root = args.configs_root or Path("configs")
    label = args.decoder
    jobs: list[_Job] = []
    errors: list[str] = []
    configs = {path.resolve(): path for path in paths}
    owners: dict[Path, Path] = {}
    tables: dict[tuple[str, ...], Path] = {}
    for path in paths:
        try:
            cfg = load_config(path)
            dcfg = cfg.decoders.get(label)
            if not isinstance(dcfg, EnvelopeMatchingConfig):
                have = [k for k, v in cfg.decoders.items() if isinstance(v, EnvelopeMatchingConfig)]
                what = "no decoder" if dcfg is None else f"a {dcfg.type.value} decoder"
                raise ValueError(f"--decoder {label}: {what}; envelope_matching decoders: {have}")
            points = cfg.points()
            if args.points:
                points = PointSelection.parse(args.points, cfg.sweep.p).select(points)
                if not points:
                    raise ValueError(f"--points {' '.join(args.points)} selects no point")
            missing = [k for k in keys if k not in cfg.meta.tags]
            if missing:
                raise ValueError(f"--table-keys: no tag {missing[0]!r} in meta.tags")
        except ConfigError as exc:
            errors.append(f"{path}: {exc}")
            continue
        except OSError as exc:
            errors.append(f"cannot read {path}: {exc.strerror or exc}")
            continue
        except ValueError as exc:
            errors.append(f"{path}: {exc}")
            continue
        if keys:
            key = tuple(format(cfg.meta.tags[k]) for k in keys)
            if key in tables:
                errors.append(f"{path}: same --table-keys tags {list(key)} as {tables[key]}")
            tables.setdefault(key, path)
        values = args.values_out
        if args.values_dir is not None:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ResultPathWarning)
                values = result_path(path, configs_root, args.values_dir).with_suffix(".toml")
            if any(issubclass(w.category, ResultPathWarning) for w in caught):
                print(
                    f"note: config {path} is outside the configs root {configs_root}; "
                    f"writing its values file to {values}",
                    file=sys.stderr,
                )
        plan = ValuesPlan("new")
        if values is not None:
            key = values.resolve()
            if key in configs:
                what = (
                    "the config itself" if key == path.resolve() else f"the config {configs[key]}"
                )
                errors.append(f"{path}: the values file {values} is {what}")
                continue
            if key in owners:
                errors.append(f"{path}: same values file {values} as {owners[key]}")
                continue
            owners[key] = path
            if not args.collect_only:
                seed = cfg.sampling.seed if args.seed is None else args.seed
                settings = tune_settings(args.shots, seed, method)
                try:
                    plan = plan_values(
                        values, cfg, label, settings, points, skip_existing=args.skip_existing
                    )
                except ValueError as exc:
                    errors.append(f"{path}: {exc}")
                    continue
        jobs.append(_Job(path, cfg, points, values, plan))
    if args.table is not None:
        target = args.table.resolve()
        if target in configs or target in owners:
            what = "an input config" if target in configs else "a values file"
            errors.append(f"--table {args.table} is {what}")
        else:
            try:
                read_output(args.table, WEIGHTS_SCHEMA)
            except ValueError as exc:
                errors.append(f"--table: {exc}")
    return jobs, errors


def _print_plan(jobs: Sequence[_Job], *, verbose: bool) -> None:
    counts = Counter(job.plan.action for job in jobs)
    summary = ", ".join(
        f"{counts[a]} {a}" for a in ("new", "resume", "retune", "skip") if counts[a]
    )
    print(f"tune: {len(jobs)} configs: {summary}")
    if verbose:
        for job in jobs:
            target = f" -> {job.values}" if job.values is not None else ""
            reason = f": {job.plan.reason}" if job.plan.reason else ""
            print(f"  {job.plan.action:<7} {job.path}{target} ({len(job.points)} points){reason}")
    sys.stdout.flush()


def _tune_here(job: _Job, args: argparse.Namespace) -> int:
    """Tune one config in this process (a resumed values file is rewritten after every point)."""
    from atomloss.cli.run import setup_logging
    from atomloss.sim.pool import resolve_workers

    if job.plan.action == "skip":
        print(f"{job.values}: complete; nothing to tune (--no-skip-existing tunes afresh)")
        return EXIT_OK
    workers = min(resolve_workers(args.workers or job.cfg.runtime.workers), MAX_WORKERS)
    setup_logging(args.log_level, None)

    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.tune import (
        PointTuning,
        TuneResult,
        dump_values,
        tune,
        values_document,
    )
    from atomloss.util.atomic import write_text_atomic

    cfg, label, values = job.cfg, args.decoder, job.values
    method = _method(args)
    seed = cfg.sampling.seed if args.seed is None else args.seed
    order = {(pt.d, pt.p_index): i for i, pt in enumerate(cfg.points())}
    # The values file holds the selection and the file's tuned points outside it.
    tuned = {(pt.d, pt.p_index): pt for pt in (*job.plan.kept, *job.plan.done)}

    def save(points: Sequence[PointTuning], complete: bool) -> None:
        if values is not None:
            for pt in points:
                tuned[(pt.d, pt.p_index)] = pt
            ordered = sorted(tuned.values(), key=lambda q: order[(q.d, q.p_index)])
            result = TuneResult(label, seed, tuple(ordered), shots=args.shots, method=method)
            doc = values_document(result, cfg, config=str(job.path), complete=complete)
            write_text_atomic(values, dump_values(doc))

    def on_point(pt: PointTuning) -> None:
        save([pt], False)

    if job.plan.action in ("resume", "retune") and job.plan.reason:
        print(f"{values}: {job.plan.reason}", file=sys.stderr)
    result = tune(
        cfg,
        label,
        points=job.points,
        shots=args.shots,
        workers=workers,
        seed=args.seed,
        cache=PrepCache(),
        method=method,
        on_point=on_point,
        done=job.plan.done,
    )
    print(summary(result))
    if args.write_config:
        from atomloss.config import save_config
        from atomloss.decoders.tune import with_weights

        weights = result.weights()
        if not weights:
            print(f"{job.path}: no weights to write (no tuned point has loss)", file=sys.stderr)
            return EXIT_OK
        save_config(with_weights(cfg, label, weights), job.path)
        print(f"wrote [decoders.{label}].weights to {job.path}", file=sys.stderr)
    elif values is not None:
        save(result.points, True)
        print(f"wrote {values}", file=sys.stderr)
    return EXIT_OK


def _tune_processes(jobs: Sequence[_Job], args: argparse.Namespace) -> int:
    """Tune every config that is not skipped in its own ``atomloss tune`` process."""
    import shlex
    import subprocess
    import time

    todo = [job for job in jobs if job.plan.action != "skip"]
    if not todo:
        print("nothing to tune")
        return EXIT_OK
    cpus = os.process_cpu_count() or 1
    workers = args.workers or str(max(1, min(MAX_WORKERS, cpus // args.jobs)))
    print(f"tune: {len(todo)} configs, {args.jobs} at a time, {workers} workers each", flush=True)
    queue = list(todo)
    running: dict[subprocess.Popen[bytes], _Job] = {}
    failed: list[tuple[_Job, int]] = []
    try:
        while queue or running:
            while queue and len(running) < args.jobs:
                job = queue.pop(0)
                assert job.values is not None
                command = _command(job, args, workers)
                log = job.values.with_suffix(".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o666)
                try:
                    os.write(fd, f"$ {shlex.join(command)}\n".encode())
                    proc = subprocess.Popen(
                        command, stdin=subprocess.DEVNULL, stdout=fd, stderr=subprocess.STDOUT
                    )
                finally:
                    os.close(fd)
                running[proc] = job
                print(f"  started  {job.path} (log {log})", flush=True)
            for proc, job in list(running.items()):
                code = proc.poll()
                if code is None:
                    continue
                del running[proc]
                if code:
                    failed.append((job, code))
                status = "done" if code == 0 else f"failed (exit {code})"
                print(f"  {status}  {job.path}", flush=True)
            if running:
                time.sleep(POLL_SECONDS)
    finally:
        for proc in running:
            proc.terminate()
        for proc in running:
            proc.wait()
    print(f"tune: {len(todo) - len(failed)} done, {len(failed)} failed")
    for job, code in failed:
        assert job.values is not None
        print(f"  failed {job.path} (exit {code}; log {job.values.with_suffix('.log')})")
    return EXIT_FAILED if failed else EXIT_OK


def _command(job: _Job, args: argparse.Namespace, workers: str) -> list[str]:
    command = [sys.executable, "-m", "atomloss", "tune", str(job.path), "--decoder", args.decoder]
    command += ["--values-out", str(job.values), "--workers", workers]
    command += ["--shots", str(args.shots), "--maxfev", str(args.maxfev)]
    for option in ("start", "step", "bounds", "grid_time", "grid_space"):
        values = getattr(args, option)
        if values is not None:  # repr: the same floats in the child
            flag = "--" + option.replace("_", "-")
            if option.startswith("grid"):
                command += [flag, ",".join(map(repr, values))]
            else:
                command += [flag, *map(repr, values)]
    if args.seed is not None:
        command += ["--seed", str(args.seed)]
    if args.points:
        command += ["--points", *args.points]
    command += ["--skip-existing" if args.skip_existing else "--no-skip-existing"]
    return [*command, "--log-level", args.log_level]


def _collect(jobs: Sequence[_Job], table: Path, keys: Sequence[str], label: str) -> int:
    """Write the weights table of the complete values files of ``jobs`` (of their current
    config and ``label``), keyed by the configs' current tags (meta is not hashed); the others
    are listed and left out."""
    import tomllib

    from atomloss.config import config_hash
    from atomloss.decoders.tune import weights_table
    from atomloss.util.atomic import write_text_atomic

    docs = []
    left_out: list[tuple[_Job, str]] = []
    for job in jobs:
        assert job.values is not None
        try:
            doc = tomllib.loads(job.values.read_text(encoding="utf-8"))
        except FileNotFoundError:
            left_out.append((job, "no values file"))
            continue
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            left_out.append((job, f"unreadable values file: {exc}"))
            continue
        if doc.get("config_hash") != config_hash(job.cfg) or doc.get("decoder") != label:
            left_out.append((job, "the values file is of another config or decoder"))
        elif doc.get("complete") is not True:
            left_out.append((job, "incomplete values file"))
        else:
            docs.append({**doc, "tags": dict(job.cfg.meta.tags)})
    try:
        text = weights_table(docs, keys)
    except (KeyError, TypeError, ValueError) as exc:
        print(f"error: --table: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    write_text_atomic(table, text)
    print(f"wrote {table}: {len(docs)} of {len(jobs)} configs")
    for job, reason in left_out:
        print(f"  left out {job.path}: {reason}")
    return EXIT_FAILED if left_out else EXIT_OK


def summary(result: TuneResult) -> str:
    """Per-point table (with a note column when a point has a note) and the TOML ``weights``
    line of the distances with weights."""
    header = ("d", "p", "w_time", "w_space", "ler", "start_ler", "shots", "evals")
    rows: list[tuple[str, ...]] = [header]
    notes = ["note" if any(pt.note for pt in result.points) else ""]
    for pt in result.points:
        rows.append(
            (
                str(pt.d),
                f"{pt.p:g}",
                f"{pt.weights[0]:.4f}",
                f"{pt.weights[1]:.4f}",
                f"{pt.ler:.4g}",
                f"{pt.start_ler:.4g}",
                str(pt.shots),
                str(len(pt.evaluations)),
            )
        )
        notes.append(pt.note)
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    lines = [
        f"{'  '.join(v.rjust(w) for v, w in zip(r, widths, strict=True))}  {note}".rstrip()
        for r, note in zip(rows, notes, strict=True)
    ]
    pairs = ", ".join(f"d{d} = [{wt!r}, {ws!r}]" for d, (wt, ws) in result.weights().items())
    lines.append(f"[decoders.{result.label}] weights = " + (f"{{ {pairs} }}" if pairs else "{}"))
    return "\n".join(lines)
