"""The CLI top level stays light: building every subcommand parser (what ``atomloss --help`` does)
imports no numerics, circuits, solvers or plotting; commands import those inside ``run()``. The
loss package and the engine never import numba (only the opt-in ``atomloss.loss.frames`` does)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEAVY = ("numpy", "scipy", "stim", "pymatching", "gurobipy", "matplotlib", "tomli_w", "numba")


def test_parsers_are_light() -> None:
    code = (
        "import sys\n"
        "from atomloss.cli import COMMANDS, build_parser\n"
        "parser = build_parser()\n"
        "assert len(COMMANDS) == 12, COMMANDS\n"
        f"print(','.join(m for m in {HEAVY!r} if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_loss_package_and_engine_do_not_import_numba() -> None:
    code = (
        "import sys\n"
        "import atomloss.loss, atomloss.sim.engine, atomloss.cli.bench\n"
        "print(','.join(m for m in ('numba', 'llvmlite') if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_help_lists_every_command() -> None:
    from atomloss.cli import COMMANDS

    out = subprocess.run(
        [sys.executable, "-m", "atomloss", "--help"], capture_output=True, text=True, check=True
    ).stdout
    assert out.startswith("usage: atomloss")
    assert all(name in out for name in COMMANDS)


def test_closed_stdout_pipe_exits_quietly() -> None:
    """``atomloss ... | head`` must not print a BrokenPipeError traceback; it exits like a
    process killed by SIGPIPE (141)."""
    quick = "configs/examples/quick.toml"
    cmd = f"{sys.executable} -m atomloss circuit {quick} -d 7 -p 0.01 -f stim | head -c 10"
    proc = subprocess.run(
        ["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True, cwd=ROOT
    )
    assert proc.stdout == "QUBIT_COOR"
    assert "Traceback" not in proc.stderr and "BrokenPipeError" not in proc.stderr, proc.stderr
    assert proc.returncode == 141
