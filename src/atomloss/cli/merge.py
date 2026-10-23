"""atomloss merge: Merge result files of the same config exactly."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

EXIT_OK = 0
EXIT_ERROR = 3


def add_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], name: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(
        name,
        help="Merge result files of the same config exactly",
        description=(
            "Add up the sufficient statistics of result files whose sample streams are disjoint: "
            "the files must be results of the same config up to meta, runtime, stopping and "
            "sampling.seed and of the current sample layout (rng_layout 1); a point found in "
            "several files needs different seeds there (equal seeds give identical samples). "
            "Points found in one file only are copied. Exit code 3 if the files cannot be merged."
        ),
    )
    p.add_argument("inputs", nargs="+", type=Path, metavar="RESULT", help="result JSON files")
    p.add_argument("-o", "--out", type=Path, required=True, metavar="OUT", help="merged result")
    p.add_argument("--force", action="store_true", help="overwrite an existing OUT")
    return p


def run(args: argparse.Namespace) -> int:
    from atomloss.results import MergeError, ResultFormatError, load_result, merge_results

    if len(args.inputs) < 2:
        print("error: need at least two result files", file=sys.stderr)
        return EXIT_ERROR
    out: Path = args.out
    resolved = {p.resolve() for p in args.inputs}
    if out.resolve() in resolved:
        print(f"error: {out} is one of the inputs", file=sys.stderr)
        return EXIT_ERROR
    if len(resolved) != len(args.inputs):
        print("error: a file is listed twice (it would be merged with itself)", file=sys.stderr)
        return EXIT_ERROR
    if out.exists() and not args.force:
        print(f"error: {out} exists (use --force to overwrite)", file=sys.stderr)
        return EXIT_ERROR
    inputs = []
    for path in args.inputs:
        try:
            inputs.append((str(path), load_result(path)))
        except (OSError, ResultFormatError) as exc:
            print(f"error: {path}: {str(exc).splitlines()[0]}", file=sys.stderr)
            return EXIT_ERROR
    try:
        merged = merge_results(inputs, command=sys.argv)
    except MergeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR
    merged.save(out)
    shots = sum(s.shots for pt in merged.points for s in pt.decoders.values())
    print(
        f"merged {len(inputs)} files into {out}: {len(merged.points)} points, {shots} decoded "
        f"shots, status {merged.status}"
    )
    return EXIT_OK
