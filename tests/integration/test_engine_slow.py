"""Slow engine checks: worker utilisation with heavy-tailed MILP-like shot costs."""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes import FakePrepared, FakePreparer, make_config

from atomloss.sim.engine import EngineOptions, run_config


@pytest.mark.slow
def test_utilisation_with_random_shot_costs(tmp_path: Path) -> None:
    """32 workers, 0.05-0.5 s per shot, one point with two loops: >= 90 % busy."""
    shots = 1500
    cfg = make_config(
        sweep={"p": [0.01]},
        decoders={"mle": {"type": "average_mle"}},
        stopping={
            "min_errors": 10**6,
            "first_loop_shots": shots,
            "growth": 1.0,
            "max_loop_shots": shots,
            "max_shots": 2 * shots,
        },
        sampling={"block_patterns": 256},
        runtime={"chunk_seconds": 30.0},
    )
    preparer = FakePreparer(cfg, {"mle": FakePrepared("milp", q=0.01, sleep=(0.05, 0.5))})
    result = run_config(
        cfg,
        config_path=None,
        out=tmp_path / "u.json",
        workers=32,
        preparer=preparer,
        options=EngineOptions(progress_seconds=10.0),
    )
    engine = result.provenance["engine"]
    assert result.points[0].decoders["mle"].shots == 2 * shots
    assert engine["workers_spawned"] == 32
    assert engine["utilisation"] >= 0.90, engine
