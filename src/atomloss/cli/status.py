"""atomloss status: Summarise result files (progress, LER, timeouts)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from atomloss.results import ResultFile
    from atomloss.sim.progress import LedgerProgress

EXIT_OK = 0
EXIT_ERROR = 3


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Summarise result files (progress, LER, timeouts)",
        description=(
            "Per result file and point: status, loops, shots, errors, LER +- SE, solver/hard "
            "timeouts, flags without candidate, unmatched syndromes and decode seconds. PATH is a "
            "result JSON, a directory (searched recursively) or a glob; default: results. Files "
            "that are not atomloss results are skipped when found by a directory or glob. Exit "
            "code 3 if a named file cannot be read."
        ),
    )
    p.add_argument("paths", nargs="*", metavar="PATH", help="result file, directory or glob")
    p.add_argument("--json", action="store_true", help="print JSON instead of tables")
    p.add_argument(
        "--ledger",
        action="store_true",
        help="also show the loop in progress from the ledger of a running or interrupted run",
    )
    return p


def run(args: argparse.Namespace) -> int:
    import json

    from atomloss.results import ResultFormatError, ledger_path, load_result
    from atomloss.sim.progress import ledger_progress

    files, missing = _find(args.paths or ["results"])
    code = EXIT_OK
    for path in missing:
        print(f"error: {path}: no such file or no result files", file=sys.stderr)
        code = EXIT_ERROR
    entries: list[dict[str, Any]] = []
    skipped = 0
    for path, named in files:
        try:
            result = load_result(path)
        except (OSError, ResultFormatError) as exc:
            if named:
                print(f"error: {path}: {str(exc).splitlines()[0]}", file=sys.stderr)
                code = EXIT_ERROR
            else:
                skipped += 1
            continue
        progress = None
        if args.ledger and ledger_path(path).exists():
            m = int(result.config.get("sampling", {}).get("shots_per_pattern", 1))
            try:
                progress = ledger_progress(ledger_path(path), m)
            except (OSError, ValueError) as exc:
                print(f"warning: {ledger_path(path)}: {exc}", file=sys.stderr)
        entries.append(_entry(path, result, progress))
    if args.json:
        json.dump(entries, sys.stdout, indent=1, allow_nan=False)
        print()
    else:
        for entry in entries:
            _print_entry(entry)
        if skipped:
            print(f"({skipped} JSON files that are not atomloss results skipped)")
    return code


def _find(paths: Sequence[str]) -> tuple[list[tuple[Path, bool]], list[str]]:
    """``(file, named explicitly)`` in input order, and inputs that found nothing."""
    import glob

    files: list[tuple[Path, bool]] = []
    missing: list[str] = []
    seen: set[Path] = set()

    def add(path: Path, named: bool) -> None:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            files.append((path, named))

    for text in paths:
        path = Path(text)
        if any(c in text for c in "*?["):
            found = sorted(Path(p) for p in glob.glob(text, recursive=True))
            found = [p for p in found if p.is_file() and _candidate(p)]
            for p in found:
                add(p, False)
            if not found:
                missing.append(text)
        elif path.is_dir():
            found = sorted(p for p in path.rglob("*.json") if _candidate(p))
            for p in found:
                add(p, False)
            if not found:
                missing.append(text)
        elif path.is_file():
            add(path, True)
        else:
            missing.append(text)
    return files, missing


def _candidate(path: Path) -> bool:
    """A JSON file that may be a result (not hidden, not inside per-shot output)."""
    return (
        path.suffix == ".json"
        and not path.name.startswith(".")
        and not any(part.endswith((".shots", ".bak")) for part in path.parts)
    )


def _entry(path: Path, result: ResultFile, progress: LedgerProgress | None) -> dict[str, Any]:
    prov = result.provenance
    live = progress.points if progress is not None else {}
    points: list[dict[str, Any]] = []
    for pt in result.points:
        decoders: dict[str, Any] = {}
        status = pt.extra.get("decoder_status", {})
        for label, s in pt.decoders.items():
            decoders[label] = {
                "status": status.get(label) if isinstance(status, dict) else None,
                "patterns": s.patterns,
                "m": s.m,
                "shots": s.shots,
                "errors": s.errors,
                "ler": s.ler if s.shots else None,
                "ler_se": s.ler_se if s.shots else None,
                "ci95": list(s.ci95),
                "solver_timeouts": s.solver_timeouts,
                "hard_timeouts": s.hard_timeouts,
                "flag_no_candidate": s.flag_no_candidate,
                "unmatched": s.unmatched,
                "decode_seconds": s.decode_seconds,
            }
        point: dict[str, Any] = {
            "d": pt.d,
            "p": pt.p,
            "p_index": pt.p_index,
            "rounds": pt.rounds,
            "status": pt.status,
            "loops": pt.loops,
            "shots": sum(pt.loop_shots),
            "decoders": decoders,
        }
        if "error" in pt.extra:
            point["error"] = pt.extra["error"]
        if pt.extra.get("decoder_errors"):
            point["decoder_errors"] = pt.extra["decoder_errors"]
        if pt.key in live:
            point["in_progress"] = live[pt.key].to_dict()
        points.append(point)
    entry: dict[str, Any] = {
        "path": str(path),
        "status": result.status,
        "config_hash": result.config_hash,
        "physics_hash": result.physics_hash,
        "rng_layout": result.rng_layout,
        "name": result.config.get("meta", {}).get("name", ""),
        "created": prov.get("created"),
        "updated": prov.get("updated"),
        "points": points,
    }
    if progress is not None:
        entry["ledger"] = {
            "path": str(progress.path),
            "running": progress.locked,
            "records": progress.records,
        }
    if "merged_from" in prov:
        entry["merged_from"] = [m.get("path") for m in prov["merged_from"]]
    return entry


def _print_entry(entry: dict[str, Any]) -> None:
    from atomloss.sim.seeds import RNG_LAYOUT

    points = entry["points"]
    counts: dict[str, int] = {}
    for pt in points:
        counts[pt["status"]] = counts.get(pt["status"], 0) + 1
    states = ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
    layout = "" if entry["rng_layout"] == RNG_LAYOUT else f", rng_layout {entry['rng_layout']}"
    print(
        f"{entry['path']}: {entry['status']}, {len(points)} points ({states or 'none'}), "
        f"config {entry['config_hash'][:19]}{layout}, updated {entry['updated']}"
    )
    ledger = entry.get("ledger")
    if ledger is not None:
        state = "a run is writing it" if ledger["running"] else "no run holds it"
        print(f"  ledger: {ledger['records']} records, {state}")
    header = (
        "d",
        "p_index",
        "p",
        "status",
        "loops",
        "decoder",
        "shots",
        "errors",
        "LER",
        "SE",
        "timeouts s/h/f",
        "unmatched",
        "decode_s",
    )
    rows: list[tuple[str, ...]] = []
    notes: list[str] = []
    for pt in points:
        lead = (str(pt["d"]), str(pt["p_index"]), f"{pt['p']:.4g}", pt["status"], str(pt["loops"]))
        if not pt["decoders"]:
            rows.append((*lead, "-", "0", "0", "-", "-", "-", "-", "-"))
        for i, (label, s) in enumerate(pt["decoders"].items()):
            cols = lead if i == 0 else ("",) * len(lead)
            dstatus = s["status"]
            name = label if dstatus in (None, "done", pt["status"]) else f"{label} ({dstatus})"
            rows.append(
                (
                    *cols,
                    name,
                    str(s["shots"]),
                    str(s["errors"]),
                    _num(s["ler"]),
                    _num(s["ler_se"]),
                    f"{s['solver_timeouts']}/{s['hard_timeouts']}/{s['flag_no_candidate']}",
                    str(s["unmatched"]),
                    f"{s['decode_seconds']:.4g}",
                )
            )
        where = f"d={pt['d']} p_index={pt['p_index']}"
        if "error" in pt:
            notes.append(f"{where}: failed: {_first_line(pt['error'])}")
        for label, error in pt.get("decoder_errors", {}).items():
            notes.append(f"{where}: decoder {label} failed: {_first_line(error)}")
        live = pt.get("in_progress")
        if live is not None and pt["status"] == "running" and live["patterns"]:
            parts = ", ".join(
                f"{label} {n} patterns, {live['errors'].get(label, 0)} errors"
                for label, n in live["patterns"].items()
            )
            notes.append(
                f"{where}: loop {live['loop']} in progress ({live['tasks']} tasks): {parts}"
            )
    _print_table(header, rows)
    for note in notes:
        print(f"  {note}")


def _print_table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> None:
    rows = list(rows)
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    for row in [header, *rows]:
        print("  " + "  ".join(v.rjust(w) for v, w in zip(row, widths, strict=True)).rstrip())


def _num(value: float | None) -> str:
    return "-" if value is None else f"{value:.4g}"


def _first_line(text: str) -> str:
    lines = [line for line in str(text).splitlines() if line.strip()]
    return lines[0] if lines else ""
