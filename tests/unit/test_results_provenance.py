"""atomloss.results.provenance and the import lightness of atomloss.results."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import atomloss
from atomloss.results import provenance

REPO = Path(atomloss.__file__).resolve().parents[2]


def test_collect_fields() -> None:
    prov = provenance.collect(workers=8, command=["atomloss", "run", "a b.toml"])
    assert prov["atomloss"] == atomloss.__version__
    assert prov["python"] == ".".join(map(str, sys.version_info[:3]))
    assert {"numpy", "scipy", "stim", "pymatching"} <= set(prov["packages"])
    assert prov["workers"] == 8
    assert prov["command"] == "atomloss run 'a b.toml'"
    assert isinstance(prov["host"], str) and prov["host"]
    assert prov["logical_cpus"] >= 1 and prov["available_cpus"] >= 1
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", prov["created"])
    assert prov["updated"] == prov["created"]
    json.dumps(prov, allow_nan=False)
    assert provenance.collect(command="atomloss batch x")["command"] == "atomloss batch x"
    assert provenance.collect()["command"] == shlex.join(sys.argv)


@pytest.mark.skipif(
    shutil.which("git") is None or not (REPO / ".git").exists(), reason="no git checkout"
)
def test_git_info_of_checkout() -> None:
    info = provenance.git_info()
    assert info is not None
    expected = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if expected.returncode == 0:
        assert info["commit"] == expected.stdout.strip()
        assert re.fullmatch(r"[0-9a-f]{40}", info["commit"])
    assert info["dirty"] in (True, False)


def test_git_absent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert provenance.git_info(tmp_path) == {"commit": None, "dirty": None}  # not a repository

    def no_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert provenance.git_info(REPO) == {"commit": None, "dirty": None}
    json.dumps(provenance.collect())


def test_cpu_model_and_touch() -> None:
    model = provenance.cpu_model()
    if Path("/proc/cpuinfo").exists():
        assert isinstance(model, str) and model
    prov = {"updated": "1970-01-01T00:00:00Z"}
    provenance.touch(prov)
    assert prov["updated"] != "1970-01-01T00:00:00Z"


def test_import_is_light() -> None:
    heavy = ["numpy", "scipy", "stim", "gurobipy", "pymatching", "matplotlib"]
    code = f"import sys, atomloss.results; print([m for m in {heavy!r} if m in sys.modules])"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert out.strip() == "[]"
