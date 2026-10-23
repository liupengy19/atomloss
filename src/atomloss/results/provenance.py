"""Provenance of a run: software versions, git state, host and command (stdlib only)."""

from __future__ import annotations

import contextlib
import os
import platform
import shlex
import socket
import subprocess
import sys
from collections.abc import MutableMapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import atomloss

__all__ = ["collect", "cpu_model", "git_info", "package_versions", "touch", "utc_now"]

PACKAGES: Final = ("stim", "numpy", "scipy", "pymatching", "gurobipy", "matplotlib")


def utc_now() -> str:
    """Current UTC time as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def package_versions(names: Sequence[str] = PACKAGES) -> dict[str, str]:
    """Installed versions (from package metadata, nothing is imported); missing ones are omitted."""
    from importlib import metadata  # ~20 ms; keep it off the import path of the CLI

    versions: dict[str, str] = {}
    for name in names:
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[name] = metadata.version(name)
    return versions


def _repo_root() -> Path | None:
    root = Path(atomloss.__file__).resolve().parents[2]  # src/atomloss/__init__.py -> repo
    return root if (root / ".git").exists() else None


def _git(root: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def git_info(root: str | os.PathLike[str] | None = None) -> dict[str, Any] | None:
    """``{"commit", "dirty"}`` of the atomloss checkout (None if not a git checkout).

    ``dirty`` ignores untracked files; either value is None when git is unavailable.
    """
    repo = Path(root) if root is not None else _repo_root()
    if repo is None:
        return None
    commit = _git(repo, "rev-parse", "HEAD")
    status = _git(repo, "status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def cpu_model() -> str | None:
    """CPU model name from ``/proc/cpuinfo`` (fallback: ``platform.processor()``)."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                key, sep, value = line.partition(":")
                if sep and key.strip() == "model name":
                    return value.strip()
    except OSError:
        pass
    return platform.processor() or None


def collect(
    *, workers: int | None = None, command: Sequence[str] | str | None = None
) -> dict[str, Any]:
    """Provenance dict for a result file (JSON-safe). ``command`` defaults to ``sys.argv``."""
    if command is None:
        command = sys.argv
    now = utc_now()
    return {
        "atomloss": atomloss.__version__,
        "git": git_info(),
        "python": platform.python_version(),
        "packages": package_versions(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "available_cpus": os.process_cpu_count(),
        "workers": workers,
        "command": command if isinstance(command, str) else shlex.join(command),
        "created": now,
        "updated": now,
    }


def touch(provenance: MutableMapping[str, Any]) -> None:
    """Set ``provenance["updated"]`` to the current UTC time."""
    provenance["updated"] = utc_now()
