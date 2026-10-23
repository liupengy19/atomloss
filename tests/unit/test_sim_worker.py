"""atomloss.sim.worker / pool helpers: task execution in-process, caches, hard-timeout marks."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import pytest

from atomloss.circuits import build_circuit
from atomloss.config import PatternSpec, load_config
from atomloss.config.enums import PatternType
from atomloss.loss import LossSampler, ShotBatch
from atomloss.sim.pool import physical_cores, resolve_workers
from atomloss.sim.seeds import block_seed
from atomloss.sim.shots import unpack_bits
from atomloss.sim.tasks import HARD_TIMEOUT, PointContext, Task
from atomloss.sim.watchdog import Heartbeats, overdue
from atomloss.sim.worker import WorkerOptions, WorkerState

CONFIG = {
    "schema": "atomloss/1",
    "code": {"variant": "ROTATED"},
    "noise": dict.fromkeys(
        ("reset", "gate1", "gate2", "measure", "idle_pauli", "loss", "idle_loss"), 0.5
    )
    | {"herald_flip": 0.25},
    "sweep": {"distances": [3], "p": [0.01]},
    "sampling": {"seed": 7, "shots_per_pattern": 2, "block_patterns": 16},
    "decoders": {"a": {"type": "naive_matching"}, "b": {"type": "average_mle"}},
}


@dataclass
class _Result:
    pred: np.ndarray
    status: np.ndarray
    seconds: float


@dataclass
class _Session:
    calls: list[tuple[np.ndarray, tuple[int, ...]]]
    shape_bug: bool = False

    def decode(
        self,
        batch: ShotBatch,
        shots: slice | np.ndarray | None = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> _Result:
        idx = np.arange(batch.num_shots)
        idx = idx if shots is None else idx[shots]
        self.calls.append((idx, tuple(hard_timeout)))
        for k in range(len(idx)):
            if on_shot is not None:
                on_shot(k)
        pred = batch.det_bool()[idx, 0]  # predict detector 0: some failures
        if self.shape_bug:
            pred = pred[:-1]
        return _Result(pred, np.zeros(len(idx), dtype=np.uint8), 0.01)

    def close(self) -> None:
        pass


@dataclass
class _Prepared:
    kind: str = "milp"
    calls: list[tuple[np.ndarray, tuple[int, ...]]] = field(default_factory=list)
    opened: int = 0
    shape_bug: bool = False

    def open(self) -> _Session:
        self.opened += 1
        return _Session(self.calls, self.shape_bug)


def context(patterns: PatternSpec | None = None) -> tuple[PointContext, dict[str, _Prepared]]:
    cfg = load_config(CONFIG)
    pt = cfg.points()[0]
    bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
    decoders = {"a": _Prepared("matching"), "b": _Prepared("milp")}
    ctx = PointContext(
        pid=0,
        d=pt.d,
        p=pt.p,
        p_index=0,
        bundle=bundle,
        seed=7,
        m=2,
        patterns=patterns or cfg.sampling.patterns,
        herald_flip=pt.noise.herald_flip,
        pauli_free=False,
        decoders=decoders,  # type: ignore[arg-type]
        obs_index={"a": 0, "b": 0},
        kinds={"a": "matching", "b": "milp"},
    )
    return ctx, decoders


def fails(result, label: str, shots: int) -> np.ndarray:
    return unpack_bits(result.decoders[label].fail, shots)


def test_whole_block_and_sub_ranges_agree() -> None:
    ctx, decoders = context()
    state = WorkerState(0, {0: ctx}, None, WorkerOptions())
    whole = state.run(Task(1, 0, 0, 3, 16, 0, 16, ("a", "b"), want_obs=True))
    assert whole.sample_seconds > 0
    # The block equals a direct sample with the block seed.
    batch = LossSampler(ctx.bundle.circuit, ctx.herald_flip).sample(
        16, 2, block_seed(7, 3, 0.01, 0, 3)
    )
    expected = batch.det_bool()[:, 0] != batch.obs_bool()[:, 0]
    np.testing.assert_array_equal(fails(whole, "a", 32), expected)
    assert whole.obs is not None
    np.testing.assert_array_equal(unpack_bits(whole.obs, 32, 1)[0], batch.obs_bool()[:, 0])
    part = state.run(Task(2, 0, 0, 3, 16, 5, 9, ("b",)))
    assert part.sample_seconds == 0.0  # cached block
    sel = np.concatenate([np.arange(5, 9), 16 + np.arange(5, 9)])
    np.testing.assert_array_equal(fails(part, "b", 8), expected[sel])
    np.testing.assert_array_equal(decoders["b"].calls[-1][0], sel)
    assert decoders["a"].opened == decoders["b"].opened == 1  # sessions are kept


def test_hard_timeout_positions_are_forced() -> None:
    ctx, decoders = context()
    state = WorkerState(0, {0: ctx}, None, WorkerOptions())
    res = state.run(Task(1, 0, 0, 0, 16, 2, 4, ("b",), hard_timeout=(("b", (1, 3)),)))
    assert decoders["b"].calls[-1][1] == (1, 3)
    np.testing.assert_array_equal(res.decoders["b"].status, [0, HARD_TIMEOUT, 0, HARD_TIMEOUT])


def test_finished_task_is_never_overdue() -> None:
    """Between the end of a task and the arrival of its result the watchdog must not kill: the
    slot keeps the task's sequence number (a reset slot looks like a task not yet picked up, whose
    age is measured from the dispatch, i.e. the whole task)."""
    ctx, _ = context()
    hb = Heartbeats(2)
    state = WorkerState(1, {0: ctx}, hb, WorkerOptions())
    task = Task(7, 0, 0, 0, 16, 0, 4, ("a", "b"))
    state.run(task)
    beat = hb.read(1)
    assert beat.seq == 7
    later = beat.t0 + 1e4  # far beyond every limit, as for a long task
    assert overdue(beat, 7, task.labels, {"b": 1.0}, 1.0, beat.t0 - 1e4, later) is None


def test_lru_caches() -> None:
    ctx, _ = context()
    state = WorkerState(0, {0: ctx}, None, WorkerOptions(points=1, blocks=2))
    for block in (0, 1, 2):
        assert state.run(Task(block, 0, 0, block, 16, 0, 1, ("b",))).sample_seconds > 0
    assert state.run(Task(9, 0, 0, 2, 16, 1, 2, ("b",))).sample_seconds == 0
    assert state.run(Task(10, 0, 0, 0, 16, 1, 2, ("b",))).sample_seconds > 0  # evicted
    state.drop(0)
    assert state.run(Task(11, 0, 0, 0, 16, 2, 3, ("b",))).sample_seconds > 0
    state.close()


def test_fixed_count_patterns_use_the_derived_generator() -> None:
    ctx, _ = context(PatternSpec(type=PatternType.FIXED_COUNT, count=3))
    state = WorkerState(0, {0: ctx}, None, WorkerOptions())
    a = state.run(Task(1, 0, 0, 0, 16, 0, 16, ("a",)))
    state2 = WorkerState(0, {0: ctx}, None, WorkerOptions())
    b = state2.run(Task(1, 0, 0, 0, 16, 0, 16, ("a",)))
    assert a.decoders["a"].fail == b.decoders["a"].fail


def test_wrong_result_shape_raises() -> None:
    ctx, decoders = context()
    decoders["b"].shape_bug = True
    state = WorkerState(0, {0: ctx}, None, WorkerOptions())
    with pytest.raises(RuntimeError, match="returned pred"):
        state.run(Task(1, 0, 0, 0, 16, 0, 4, ("b",)))


def test_resolve_workers() -> None:
    assert resolve_workers(3) == 3
    assert resolve_workers("5") == 5
    assert resolve_workers(0) == max(1, (os.process_cpu_count() or 1) - 2)
    assert resolve_workers("auto") == resolve_workers(0) == resolve_workers("0")
    assert resolve_workers("physical") == max(1, physical_cores() - 2)
    assert 1 <= physical_cores() <= len(os.sched_getaffinity(0))
    for bad in (-1, "x", "0.5"):
        with pytest.raises(ValueError):
            resolve_workers(bad)
