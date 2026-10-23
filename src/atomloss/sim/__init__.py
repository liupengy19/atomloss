"""atomloss.sim: RNG layout, loop plans and stopping, and the single-machine engine.

- :mod:`atomloss.sim.seeds`: ``RNG_LAYOUT``, ``SALT``, ``block_seed`` (the sample layout's seeds).
- :mod:`atomloss.sim.plan`: ``loop_shots``, ``LoopSchedule``, ``decide`` (stopping rule).
- :mod:`atomloss.sim.engine`: ``run_configs`` / ``run_config`` (one fork pool for the points of
  any number of configs, watchdog, ledger resume, result files) and ``calibrate``.
- :mod:`atomloss.sim.estimate`: cost estimates (longest-first scheduling, ``batch --estimate``).
- :mod:`atomloss.sim.batch`: manifests and the planning of ``atomloss batch``.
- :mod:`atomloss.sim.progress`: the loop in progress from a ledger (``atomloss status --ledger``).

Entry points are loaded lazily so that ``import atomloss.sim`` stays cheap.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from atomloss.sim.engine import (
        EngineOptions,
        RunInterrupted,
        RunJob,
        calibrate,
        run_config,
        run_configs,
    )
    from atomloss.sim.plan import LoopPlan, LoopSchedule, PointSelection, decide, loop_shots
    from atomloss.sim.pool import resolve_workers
    from atomloss.sim.seeds import RNG_LAYOUT, SALT, block_seed

__all__ = [
    "RNG_LAYOUT",
    "SALT",
    "EngineOptions",
    "LoopPlan",
    "LoopSchedule",
    "PointSelection",
    "RunInterrupted",
    "RunJob",
    "block_seed",
    "calibrate",
    "decide",
    "loop_shots",
    "resolve_workers",
    "run_config",
    "run_configs",
]

_LAZY = {
    "RNG_LAYOUT": "atomloss.sim.seeds",
    "SALT": "atomloss.sim.seeds",
    "block_seed": "atomloss.sim.seeds",
    "LoopPlan": "atomloss.sim.plan",
    "LoopSchedule": "atomloss.sim.plan",
    "PointSelection": "atomloss.sim.plan",
    "decide": "atomloss.sim.plan",
    "loop_shots": "atomloss.sim.plan",
    "resolve_workers": "atomloss.sim.pool",
    "EngineOptions": "atomloss.sim.engine",
    "RunInterrupted": "atomloss.sim.engine",
    "RunJob": "atomloss.sim.engine",
    "calibrate": "atomloss.sim.engine",
    "run_config": "atomloss.sim.engine",
    "run_configs": "atomloss.sim.engine",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
