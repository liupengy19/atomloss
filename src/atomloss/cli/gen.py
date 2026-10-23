"""atomloss gen: Generate configs and a manifest from declarative experiment specs.

Each SPEC.toml (schema atomloss.spec/1, see atomloss.config.spec and specs/README.md) expands into
atomloss/1 configs: the Cartesian product of its axes, minus [[exclude]] rules, with [[override]]
rules, lookups into tables and centred p grids applied; optionally combined into multi-decoder
configs. The spec's 'out' and 'manifest' paths are relative to --out-dir. Configs are compared
semantically with existing files: equal files are left alone, missing ones are written
(atomically), and differing ones are only overwritten with --force (they may hold weights written
by 'atomloss tune --write-config'). The manifest lists the configs, one path per line relative to
the manifest's directory.

Exit codes: 0 done (or --check: up to date), 1 --check found differences or an overwrite was
refused, 3 invalid spec or config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from atomloss.config.spec import GenReport, Spec

EXIT_OK = 0
EXIT_DIFFERENCES = 1
EXIT_CONFIG = 3


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    parser = sub.add_parser(
        name,
        help="Generate configs and a manifest from declarative experiment specs",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("specs", nargs="+", type=Path, metavar="SPEC.toml", help="spec files")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(),
        metavar="DIR",
        help="directory the specs' 'out' and 'manifest' paths are relative to (default: .)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="write nothing; exit 1 unless every planned config and manifest exists with the "
        "planned content and no unplanned *.toml lies under the specs' output roots",
    )
    mode.add_argument(
        "--list", action="store_true", help="print the planned config paths and write nothing"
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing configs that differ from the spec"
    )
    return parser


def run(args: argparse.Namespace) -> int:
    import warnings

    from atomloss.config import ConfigError, ConfigWarning
    from atomloss.config.spec import expand, load_spec, write

    specs: list[tuple[Path, Spec]] = []
    planned: dict[str, Path] = {}
    path = Path()
    try:
        for path in args.specs:
            spec = load_spec(path)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConfigWarning)
                plan = expand(spec)
            for w in dict.fromkeys(str(w.message) for w in caught):
                print(f"warning: {path}: {w}", file=sys.stderr)
            for rel, _ in plan:
                if rel in planned:
                    raise ConfigError(f"{rel} is planned by both {planned[rel]} and {path}")
                planned[rel] = path
            specs.append((path, spec))
            if args.list:
                for rel, _ in plan:
                    print(rel)
                print(f"{path}: {len(plan)} configs", file=sys.stderr)
    except ConfigError as exc:
        print(f"error: {path}: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except OSError as exc:
        print(f"error: {exc.filename or path}: {exc.strerror or exc}", file=sys.stderr)
        return EXIT_CONFIG
    if args.list:
        return EXIT_OK

    status = EXIT_OK
    for path, spec in specs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConfigWarning)  # already printed
            try:
                report = write(spec, args.out_dir, args.check, force=args.force)
            except ConfigError as exc:
                print(f"error: {path}: {exc}", file=sys.stderr)
                return EXIT_CONFIG
            except OSError as exc:
                print(f"error: {exc.filename or path}: {exc.strerror or exc}", file=sys.stderr)
                return EXIT_CONFIG
        stale = tuple(rel for rel in report.extra if rel not in planned)
        if not _print_report(path, report, stale, check=args.check):
            status = EXIT_DIFFERENCES
    return status


def _print_report(path: Path, report: GenReport, stale: tuple[str, ...], *, check: bool) -> bool:
    """Print one spec's outcome; False if it counts as a difference / refused write."""
    n = len(report.planned)
    manifest = f", manifest {report.manifest} {report.manifest_status}" if report.manifest else ""
    if check:
        bad = len(report.differs) + len(report.missing) + len(stale)
        bad += report.manifest_status in ("differs", "missing")
        verdict = "up to date" if not bad else f"{bad} difference(s)"
        print(f"{path}: {n} configs, {verdict}{manifest}")
    else:
        done = f"{len(report.written)} written, {len(report.unchanged)} unchanged"
        refused = f", {len(report.differs)} differ (not overwritten)" if report.differs else ""
        print(f"{path}: {n} configs ({done}{refused}){manifest}")
    for rel in report.missing:
        print(f"  missing: {rel}")
    for rel in report.differs:
        hint = "" if check else " (not overwritten; use --force)"
        print(f"  differs: {rel}{hint}")
    for rel in stale:
        print(f"  {'stale' if check else 'warning: stale'} (not planned by the spec): {rel}")
    if report.manifest_status in ("differs", "missing"):
        print(f"  manifest {report.manifest_status}: {report.manifest}")
    if check:
        return not (report.differs or report.missing or stale) and report.manifest_status in (
            "",
            "unchanged",
        )
    return not report.differs
