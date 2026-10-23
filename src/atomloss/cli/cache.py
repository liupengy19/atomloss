"""atomloss cache: Inspect or clean the decoder preparation cache."""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from atomloss.cli.circuit import table

if TYPE_CHECKING:
    from atomloss.decoders.cache import CacheFile, CacheScan, RemovalReport

EXIT_OK = 0
EXIT_FAILED = 2
EXIT_CONFIG = 3
DEFAULT_AGE = "30d"
_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
_AGE = re.compile(r"\s*(\d+(?:\.\d*)?|\.\d+)\s*([smhdw]?)\s*")


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Inspect or clean the decoder preparation cache",
        description=(
            "The preparation cache holds expensive decoder precomputations (e.g. Remove Gates "
            "event rows) under <root>/prep/<kind>/, root = $ATOMLOSS_CACHE_DIR, else "
            "$XDG_CACHE_HOME/atomloss, else ~/.cache/atomloss. Removing entries is always safe: "
            "they are rebuilt on demand. Products that a process is building are kept (their "
            "lock is held), and symlinks are never followed."
        ),
    )
    p.add_argument(
        "--root",
        type=Path,
        metavar="DIR",
        help="cache root (default: $ATOMLOSS_CACHE_DIR or ~/.cache/atomloss)",
    )
    actions = p.add_subparsers(dest="action", metavar="ACTION", required=True)
    ls = actions.add_parser("ls", help="sizes and ages per kind", description="Sizes per kind.")
    ls.add_argument("--kind", metavar="K", help="only kind K")
    ls.add_argument("-l", "--long", action="store_true", help="also list every file")
    gc = actions.add_parser(
        "gc",
        help="remove entries not used for some time",
        description=(
            "Remove products not loaded or written for --older-than (with their lock files), "
            "and temporary and orphan lock files left by interrupted builds (older than an hour)."
        ),
    )
    gc.add_argument(
        "--older-than",
        type=parse_age,
        default=parse_age(DEFAULT_AGE),
        metavar="AGE",
        help=f"age like 30d, 12h, 90m, 45s or 2w (default: {DEFAULT_AGE})",
    )
    clear = actions.add_parser(
        "clear",
        help="remove every entry",
        description="Remove every product (and leftovers of interrupted builds older than an hour).",
    )
    for action in (gc, clear):
        action.add_argument("--kind", metavar="K", help="only kind K")
        action.add_argument("--dry-run", action="store_true", help="show what would be removed")
        action.add_argument("-v", "--verbose", action="store_true", help="list every file")
    return p


def run(args: argparse.Namespace) -> int:
    from atomloss.decoders.cache import PrepCache

    cache = PrepCache(args.root)
    try:
        if args.action == "ls":
            print(ls_text(cache.scan(args.kind), long=args.long))
            return EXIT_OK
        older = args.older_than if args.action == "gc" else None
        report = cache.gc(older, args.kind, dry_run=args.dry_run)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    print(report_text(report, cache.directory, verbose=args.verbose))
    return EXIT_FAILED if report.failed else EXIT_OK


def parse_age(text: str) -> float:
    """Seconds of an age like ``30d`` (s, m, h, d, w; a bare number means days)."""
    match = _AGE.fullmatch(text)
    if match is None:
        raise argparse.ArgumentTypeError(f"expected an age like 30d, 12h or 90m, got {text!r}")
    return float(match.group(1)) * _UNITS[match.group(2) or "d"]


def ls_text(scan: CacheScan, *, long: bool = False) -> str:
    """Per kind: products, their size and last use; leftovers and skipped paths."""
    lines = [f"cache {scan.directory}"]
    if not scan.files and not scan.skipped:
        return lines[0] + " (empty)"
    rows: list[tuple[str, ...]] = [("kind", "entries", "size", "newest use", "oldest use", "other")]
    for kind in scan.kinds:
        files = [f for f in scan.files if f.kind == kind]
        entries = [f for f in files if f.role == "entry"]
        used = [f.last_used for f in entries]
        rows.append(
            (
                kind,
                str(len(entries)),
                size_text(sum(f.size for f in entries)),
                _when(max(used)) if used else "-",
                _when(min(used)) if used else "-",
                _others(files),
            )
        )
    entries = scan.of_role("entry")
    rows.append(("total", str(len(entries)), size_text(sum(f.size for f in entries)), "", "", ""))
    lines += table(rows, left=1, free_last=True)
    if long:
        lines += ["", *_file_lines(scan.files)]
    if scan.skipped:
        lines.append(f"skipped (symlinks or foreign files, never touched): {len(scan.skipped)}")
        lines += [f"  {p}" for p in scan.skipped] if long else []
    return "\n".join(lines)


def report_text(report: RemovalReport, directory: Path, *, verbose: bool = False) -> str:
    verb = "would remove" if report.dry_run else "removed"
    lines = [
        f"cache {directory}: {verb} {report.count('entry')} entries "
        f"({size_text(report.size('entry'))}), {report.count('temp')} temporary files, "
        f"{report.count('lock')} lock files"
    ]
    if report.busy:
        lines.append(f"kept {len(report.busy)} entries in use (lock held)")
    for f, reason in report.failed:
        lines.append(f"failed: {f.path}: {reason}")
    if verbose:
        lines += _file_lines(report.removed)
    return "\n".join(lines)


def size_text(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError


def _others(files: Sequence[CacheFile]) -> str:
    counts = {role: sum(f.role == role for f in files) for role in ("temp", "lock", "other")}
    return ", ".join(f"{n} {role}" for role, n in counts.items() if n)


def _file_lines(files: Sequence[CacheFile]) -> list[str]:
    return [f"  {_when(f.last_used)}  {size_text(f.size):>10}  {f.role:5}  {f.path}" for f in files]


def _when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))
