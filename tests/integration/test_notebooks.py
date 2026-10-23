"""The notebooks in ``notebooks/`` are well-formed and run top to bottom without errors.

Structure (default suite): every notebook is nbformat 4 JSON with the ``python3`` kernel, cleared
outputs, unique cell ids and code cells that compile (IPython magics translated).

Execution (``slow``): the code cells of each notebook run in order in a fresh ipykernel started
with jupyter_client (skipped when it is not installed), with ``MPLBACKEND=Agg``, a temporary
decoder cache and one temporary working directory shared by the notebooks in file order. An error
output, a failed cell, any text on stderr or a notebook that takes longer than
``NOTEBOOK_SECONDS`` fails the test. 01_quickstart decodes with Gurobi (``gurobi`` marker; skipped
without a license). 03_analysis reads a small synthetic results root written by the test
(``ATOMLOSS_RESULTS``: the campaigns of ``write_root`` in ``tests/unit/test_plotting_scripts.py``),
so it does not depend on local results.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
UNIT_TESTS = REPO / "tests" / "unit"  # synthetic result files (test_plotting_scripts.write_root)
NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))
EXPECTED = ("01_quickstart.ipynb", "02_circuits_and_loss.ipynb", "03_analysis.ipynb")
GUROBI_NOTEBOOKS = frozenset({"01_quickstart"})
NOTEBOOK_SECONDS = 120.0  # budget of one notebook (kernel start-up excluded)
CELL_TIMEOUT = 600.0  # hang protection per cell
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def load_notebook(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def code_cells(notebook: dict[str, Any]) -> list[tuple[int, str]]:
    """(cell index, source) of every code cell, in order."""
    return [
        (i, cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"]))
        for i, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
    ]


# ------------------------------------------------------------------------------------------------
# Structure


def test_notebooks_present() -> None:
    assert tuple(p.name for p in NOTEBOOKS) == EXPECTED


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_structure(path: Path) -> None:
    notebook = load_notebook(path)
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 5  # cell ids
    assert notebook["metadata"]["kernelspec"]["name"] == "python3"
    assert notebook["metadata"]["language_info"]["name"] == "python"
    cells = notebook["cells"]
    ids = [cell["id"] for cell in cells]
    assert len(set(ids)) == len(ids), "cell ids must be unique"
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i) for i in ids)
    for i, cell in enumerate(cells):
        assert cell["cell_type"] in ("markdown", "code"), f"cell {i}"
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [], f"cell {i}: outputs must be cleared before committing"
            assert cell["execution_count"] is None, f"cell {i}: execution count must be cleared"
    assert cells[0]["cell_type"] == "markdown", "a notebook starts with its title"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_code_compiles(path: Path) -> None:
    pytest.importorskip("IPython")
    from IPython.core.inputtransformer2 import TransformerManager

    transform = TransformerManager().transform_cell
    for index, source in code_cells(load_notebook(path)):
        compile(transform(source), f"{path.name}[cell {index}]", "exec")


# ------------------------------------------------------------------------------------------------
# Execution


@pytest.fixture(scope="module")
def workdir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Working directory shared by the notebooks of one test run (cwd of every kernel)."""
    pytest.importorskip("jupyter_client")
    pytest.importorskip("ipykernel")
    root = tmp_path_factory.mktemp("notebooks")
    for sub in ("work", "kernels", "cache", "ipython", "tmp"):
        (root / sub).mkdir()
    yield root


@pytest.fixture(scope="module")
def synthetic_results(workdir: Path) -> Path:
    """A small results root of synthetic campaigns with several decoders per file and their pair
    statistics (the root the figure-script tests use)."""
    if str(UNIT_TESTS) not in sys.path:
        sys.path.insert(0, str(UNIT_TESTS))
    write_root = importlib.import_module("test_plotting_scripts").write_root

    root = workdir / "results"
    root.mkdir()
    return write_root(root)


def kernel_env(root: Path, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        MPLBACKEND="Agg",
        ATOMLOSS_CACHE_DIR=str(root / "cache"),  # decoder preparation cache
        IPYTHONDIR=str(root / "ipython"),  # IPython history and profile
        TMPDIR=str(root / "tmp"),  # ipykernel's cell files
        PYDEVD_DISABLE_FILE_VALIDATION="1",  # debugpy's frozen-modules note
    )
    env.update(extra or {})
    return env


def problem_collector(index: int, problems: list[str]) -> Callable[[dict[str, Any]], None]:
    """Output hook of cell ``index``: appends a description of every output that fails the test
    (an error, or any text on stderr) to ``problems``."""

    def hook(msg: dict[str, Any]) -> None:
        kind, content = msg["msg_type"], msg["content"]
        if kind == "error":
            trace = _ANSI.sub("", "\n".join(content.get("traceback", [])))
            problems.append(f"cell {index}: {content['ename']}: {content['evalue']}\n{trace}")
        elif kind == "stream" and content.get("name") == "stderr":
            problems.append(f"cell {index}: stderr: {content['text']}")

    return hook


def run_notebook(path: Path, root: Path, env: Mapping[str, str] | None = None) -> float:
    """Execute the code cells of ``path`` in a fresh kernel (``env``: extra environment
    variables); fail on the first problem.

    Returns the execution time of all cells (kernel start-up excluded).
    """
    from jupyter_client.manager import KernelManager

    manager = KernelManager(
        kernel_name="python3", connection_file=str(root / "kernels" / f"{path.stem}.json")
    )
    manager.start_kernel(cwd=str(root / "work"), env=kernel_env(root, env))
    client = manager.client()
    client.start_channels()
    elapsed = 0.0
    try:
        client.wait_for_ready(timeout=120)
        for index, source in code_cells(load_notebook(path)):
            problems: list[str] = []
            start = time.perf_counter()
            reply = client.execute_interactive(
                source,
                timeout=CELL_TIMEOUT,
                output_hook=problem_collector(index, problems),
                allow_stdin=False,
                stop_on_error=True,
            )
            elapsed += time.perf_counter() - start
            content = reply["content"]
            if content["status"] != "ok" and not problems:
                problems.append(f"cell {index}: {content.get('ename')}: {content.get('evalue')}")
            if problems:
                head = "\n".join(source.splitlines()[:8])
                pytest.fail(f"{path.name}:\n" + "\n".join(problems) + f"\n--- cell source:\n{head}")
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)
    return elapsed


@pytest.mark.slow
@pytest.mark.parametrize(
    "path",
    [
        pytest.param(p, id=p.stem, marks=[pytest.mark.gurobi] if p.stem in GUROBI_NOTEBOOKS else [])
        for p in NOTEBOOKS
    ],
)
def test_notebook_runs(path: Path, workdir: Path, request: pytest.FixtureRequest) -> None:
    if path.stem in GUROBI_NOTEBOOKS:
        request.getfixturevalue("gurobi_env")  # skips without a Gurobi license
    env: dict[str, str] = {}
    if path.stem == "03_analysis":
        env["ATOMLOSS_RESULTS"] = str(request.getfixturevalue("synthetic_results"))
    seconds = run_notebook(path, workdir, env)
    assert seconds < NOTEBOOK_SECONDS, f"{path.name} took {seconds:.0f} s"
