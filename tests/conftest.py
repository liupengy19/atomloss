from __future__ import annotations

from pathlib import Path

import pytest

GOLDEN_DIR = Path(__file__).parent / "fixtures" / "golden"


@pytest.fixture(scope="session")
def golden_dir() -> Path:
    if not (GOLDEN_DIR / "manifest.json").is_file():
        pytest.skip("golden fixtures missing; run tools/make_fixtures.py")
    return GOLDEN_DIR


@pytest.fixture(scope="session")
def gurobi_env():
    """A started Gurobi environment, or skip when gurobipy or a license is unavailable."""
    try:
        import gurobipy as gp

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.setParam("LogToConsole", 0)
        env.setParam("LogFile", "")
        env.start()
    except Exception as exc:  # ImportError or GurobiError
        pytest.skip(f"Gurobi unavailable: {exc}")
    yield env
    env.dispose()
