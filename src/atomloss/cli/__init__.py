"""Command-line interface. Each subcommand lives in its own module and imports heavy deps lazily."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import os
import sys

# Single-threaded numerics in every process; must happen before numpy/gurobipy are imported.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "GRB_THREADS"):
    os.environ.setdefault(_var, "1")

EXIT_SIGPIPE = 141  # what a shell reports for a process killed by SIGPIPE

# name -> module (relative to atomloss.cli). Modules expose add_parser(subparsers) and run(args) -> int.
COMMANDS: dict[str, str] = {
    "run": "run",
    "tune": "tune",
    "batch": "batch",
    "gen": "gen",
    "status": "status",
    "merge": "merge",
    "analyze": "analyze",
    "plot": "plot",
    "circuit": "circuit",
    "info": "info",
    "bench": "bench",
    "cache": "cache",
}


DESCRIPTION = (
    "Atom-loss quantum error correction with stim: loss circuits, fast loss sampling, the "
    "loss-aware decoders of the paper, resumable parallel runs, analysis and figures. "
    "Run 'atomloss COMMAND -h' for the options of a command."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atomloss", description=DESCRIPTION)
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name, module in COMMANDS.items():
        importlib.import_module(f"atomloss.cli.{module}").add_parser(sub, name)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    module = importlib.import_module(f"atomloss.cli.{COMMANDS[args.command]}")
    try:
        return int(module.run(args))
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except BrokenPipeError:  # the reader of stdout is gone (e.g. '| head'): stop quietly
        with contextlib.suppress(OSError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return EXIT_SIGPIPE
