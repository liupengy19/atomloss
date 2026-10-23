"""Point selection of the engine's scheduler (LPT activation and dispatch, fairness) on stub
points, and the cost estimates it relies on."""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

import pytest

from atomloss.config import StoppingSpec
from atomloss.results import DecoderStats, PointResult
from atomloss.sim.engine import EngineOptions, _Job, _Scheduler
from atomloss.sim.estimate import (
    PRIOR_LER,
    Calibration,
    calibration_stopping,
    estimate_config,
    expected_shots,
    ler_estimate,
    model_shot_seconds,
    remaining_work,
)
from atomloss.sim.plan import LoopSchedule, shots_until


@dataclass
class Owner:
    index: int


@dataclass(eq=False)
class StubRun:
    """What the scheduler's point selection uses of a ``_PointRun``."""

    pid: int
    owner: Owner
    work: float
    jobs: int = 100
    activated: bool = False
    runnable: bool = True
    inflight: int = 0
    taken: list[int] = field(default_factory=list)

    def estimate(self, calib: Calibration) -> float:
        return self.work

    def has_work(self) -> bool:
        return self.runnable and self.jobs > 0

    def take(self, held: object, workers: int, opts: EngineOptions) -> _Job | None:
        if self.jobs <= 0:
            return None
        self.jobs -= 1
        return _Job(self.pid, 0, 0, 1, 0, 1, ("a",))


def scheduler(
    runs: list[StubRun], configs: int, workers: int = 8, **options: float | int
) -> _Scheduler:
    sched = _Scheduler([Owner(i) for i in range(configs)], workers, EngineOptions(**options))  # pyright: ignore[reportArgumentType]
    sched.runs = {run.pid: run for run in runs}  # pyright: ignore[reportAttributeAccessIssue]
    sched._waiting = list(runs)  # pyright: ignore[reportAttributeAccessIssue]
    sched._waiting_count = len(runs)
    return sched


def activation_order(sched: _Scheduler) -> list[int]:
    order: list[int] = []
    while sched._waiting_count:
        before = len(sched.active)
        assert sched._activate(0.0, overflow=True)
        order += [run.pid for run in sched.active[before:]]
    return order


def test_lpt_activation_and_cap() -> None:
    works = [1.0, 5.0, 3.0, 10.0, 2.0, 5.0]
    runs = [StubRun(pid, Owner(0), w) for pid, w in enumerate(works)]
    sched = scheduler(runs, 1, max_active_points=2)
    sched._activate(0.0)
    assert [run.pid for run in sched.active] == [3, 1]  # largest first; ties: earlier point
    assert not sched._activate(0.0)  # the cap holds ...
    assert sched._activate(0.0, overflow=True)  # ... unless a worker would idle
    assert [run.pid for run in sched.active] == [3, 1, 5]
    runs[3].runnable = False
    sched._prune_active()
    assert [run.pid for run in sched.active] == [1, 5]
    assert activation_order(sched) == [2, 4, 0]


def test_round_robin_activations_reach_every_config() -> None:
    big = [StubRun(pid, Owner(0), 100.0 - pid) for pid in range(6)]
    small = [StubRun(6, Owner(1), 1.0), StubRun(7, Owner(2), 2.0)]
    lpt = scheduler(big + small, 3, fair_share=0.0)
    assert activation_order(lpt) == [0, 1, 2, 3, 4, 5, 7, 6]
    for run in big + small:
        run.activated = False
    fair = scheduler(big + small, 3, fair_share=0.5)  # every second activation round robin
    assert activation_order(fair) == [0, 1, 2, 6, 3, 7, 4, 5]


def test_dispatch_lpt_with_a_fair_share_of_workers() -> None:
    a = StubRun(0, Owner(0), 100.0, activated=True)
    b = StubRun(1, Owner(1), 1.0, activated=True)
    sched = scheduler([a, b], 2, workers=8, fair_share=0.25)  # 2 workers for fairness
    sched.active = [a, b]  # pyright: ignore[reportAttributeAccessIssue]
    sched._waiting_count = 0
    picks = []
    for _ in range(8):
        job = sched._next_job(None, 0.0)
        assert job is not None
        sched._account(job, 1)
        picks.append((job.pid, job.fair))
    # the largest point first, then the config without a running task, then LPT again
    assert picks == [(0, True), (1, True)] + [(0, False)] * 6
    assert sched._fair_inflight == 2 and sched._busy_cfg == {0: 7, 1: 1}
    a.jobs = 0
    job = sched._next_job(None, 0.0)
    assert job is not None and job.pid == 1  # work conserving
    single = scheduler([StubRun(0, Owner(0), 1.0), StubRun(1, Owner(0), 2.0)], 1)
    single._activate(0.0)
    job = single._next_job(None, 0.0)
    assert job is not None and job.pid == 1 and not job.fair  # one config: no fairness picks


@dataclass
class Handle:
    """What dispatch reads of a ``WorkerHandle``: the points and blocks the worker holds."""

    points: OrderedDict[int, None] = field(default_factory=OrderedDict)
    blocks: OrderedDict[tuple[int, int, int], None] = field(default_factory=OrderedDict)


def test_affinity_keeps_a_worker_on_a_comparable_point() -> None:
    top = StubRun(0, Owner(0), 100.0, activated=True)
    held = StubRun(1, Owner(0), 60.0, activated=True)
    sched = scheduler([top, held], 1, affinity=0.5)
    sched.active = [top, held]  # pyright: ignore[reportAttributeAccessIssue]
    sched._waiting_count = 0
    handle = Handle(OrderedDict([(1, None)]))
    job = sched._next_job(handle, 0.0)  # pyright: ignore[reportArgumentType]
    assert job is not None and job.pid == 1  # 60 >= 0.5 * 100: stay
    assert sched._next_job(Handle(), 0.0).pid == 0  # pyright: ignore[reportArgumentType, reportOptionalMemberAccess]
    held.work = 40.0
    sched._order_dirty = True
    job = sched._next_job(handle, 0.0)  # pyright: ignore[reportArgumentType]
    assert job is not None and job.pid == 0  # 40 < 50: the longest point first
    strict = scheduler([top, held], 1, affinity=0.0)
    strict.active = [top, held]  # pyright: ignore[reportAttributeAccessIssue]
    held.work = 99.0
    job = strict._next_job(handle, 0.0)  # pyright: ignore[reportArgumentType]
    assert job is not None and job.pid == 0


def test_waiting_estimates_are_refreshed() -> None:
    runs = [StubRun(0, Owner(0), 1.0), StubRun(1, Owner(0), 2.0), StubRun(2, Owner(0), 3.0)]
    sched = scheduler(runs, 1, max_active_points=1, estimate_seconds=10.0)
    sched._activate(0.0)
    assert [run.pid for run in sched.active] == [2]
    runs[0].work = 50.0  # calibration says point 0 is long after all
    runs[2].runnable = False
    sched._prune_active()
    sched._activate(5.0)  # estimates younger than estimate_seconds: old order
    assert sched.active[-1].pid == 1
    runs[1].runnable = False
    sched._prune_active()
    sched._activate(20.0)
    assert sched.active[-1].pid == 0


# ------------------------------------------------------------------------------------------------
# Estimates
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stopping",
    [
        StoppingSpec(),
        StoppingSpec(first_loop_shots=300, growth=2.0, max_loop_shots=1000, max_shots=2600),
        StoppingSpec(first_loop_shots=1000, growth=1.0, max_loop_shots=500, max_shots=10**6),
        StoppingSpec(first_loop_shots=7, growth=1.3, max_loop_shots=100, min_loops=4),
        StoppingSpec(first_loop_shots=50, max_loop_shots=50, max_shots=333),
    ],
)
@pytest.mark.parametrize("m", [1, 3])
def test_shots_until_matches_the_loop_schedule(stopping: StoppingSpec, m: int) -> None:
    schedule = LoopSchedule(stopping, m, 64)
    totals = []
    k = 0
    while (plan := schedule.plan(k)) is not None and k < 2000:
        totals.append(plan.shots_before + plan.shots)
        k += 1
    for target in (0, 1, 299, 300, 301, 1234, 5000, 77_777, 10**9, math.inf):
        want = next(
            (t for i, t in enumerate(totals) if t >= target and i + 1 >= stopping.min_loops),
            totals[-1],
        )
        if len(totals) == 2000 and target > totals[-1]:
            continue  # beyond the brute force
        assert shots_until(target, stopping, m) == want, target


def test_ler_and_expected_shots() -> None:
    assert ler_estimate(0, 0) == pytest.approx(PRIOR_LER)
    assert ler_estimate(500, 10_000) == pytest.approx(501 / 10_100)
    assert ler_estimate(0, 0, prior=0.2) == pytest.approx(0.2)
    s = StoppingSpec(min_errors=100, first_loop_shots=1000, growth=2.0, max_loop_shots=4000)
    assert expected_shots(0.1, s, 1) == 1000
    assert expected_shots(0.01, s, 1) == 1000 + 2000 + 4000 + 4000  # 11000 >= 10000
    assert expected_shots(1e-9, s, 1) == s.max_shots
    assert expected_shots(0.0, s, 1) == s.max_shots
    assert remaining_work({"a": 0.5, "b": 1.0}, {"a": 10, "b": 4}, 0.1) == 5 + 4 + 1


def test_calibration_fallbacks() -> None:
    calib = Calibration()
    kind = ("envelope_mle", "pauli")
    assert calib.shot_seconds(0, "mle", kind, 5) == model_shot_seconds("envelope_mle", 5)
    calib.add_cost(1, "mle", kind, 5, 3.0, 100)  # another config, same decoder type and d
    assert calib.shot_seconds(0, "mle", kind, 5) == pytest.approx(0.03)
    calib.add_cost(0, "mle", kind, 5, 1.0, 100)
    assert calib.shot_seconds(0, "mle", kind, 5) == pytest.approx(0.01)
    assert calib.prior_ler(0, "mle", 5, 0.01) == PRIOR_LER
    calib.set_rate(0, "mle", 5, 0.02, 199, 10_000)
    calib.set_rate(0, "mle", 5, 0.005, 0, 10_000)
    assert calib.prior_ler(0, "mle", 5, 0.015) == pytest.approx(ler_estimate(199, 10_000))
    assert calib.prior_ler(0, "mle", 5, 0.02) == pytest.approx(ler_estimate(0, 10_000))
    assert model_shot_seconds("envelope_mle", 7) > model_shot_seconds("naive_matching", 13)


def test_estimate_config_uses_calibration_and_earlier_progress() -> None:
    from atomloss.config import load_config

    cfg = load_config(
        {
            "schema": "atomloss/1",
            "code": {"variant": "ROTATED"},
            "noise": dict.fromkeys(
                ("reset", "gate1", "gate2", "measure", "idle_pauli", "loss", "idle_loss"), 0.5
            )
            | {"herald_flip": 0.0},
            "sweep": {"distances": [3], "p": [0.01]},
            "sampling": {"seed": 1},
            "stopping": {"min_errors": 50, "first_loop_shots": 1000, "max_loop_shots": 1000},
            "decoders": {"a": {"type": "naive_matching"}, "b": {"type": "marginal_matching"}},
        }
    )
    assert calibration_stopping(200, 3).first_loop_shots == 201
    cal = PointResult(
        d=3,
        p=0.01,
        p_index=0,
        rounds=9,
        loops=1,
        loop_shots=[200],
        seconds={"sample": 0.2},
        decoders={
            "a": DecoderStats(patterns=200, shots=200, errors=19, sum_sq=19, decode_seconds=2.0),
            "b": DecoderStats(patterns=200, shots=200, errors=1, sum_sq=1, decode_seconds=4.0),
        },
    )
    est = estimate_config(cfg, [cal])
    [pt] = est.points
    a, b = pt.decoders
    assert a.ler == pytest.approx(20 / 300) and a.total == 1000 and a.remaining == 1000
    assert b.total == 1000 * math.ceil(50 / (2 / 300) / 1000) and b.low_confidence
    assert pt.shots == b.remaining and est.low_confidence
    assert est.core_seconds == pytest.approx(0.01 * 1000 + 0.02 * b.remaining + 0.001 * b.remaining)
    earlier = PointResult(
        d=3,
        p=0.01,
        p_index=0,
        rounds=9,
        loops=1,
        loop_shots=[1000],
        decoders={
            "a": DecoderStats(patterns=1000, shots=1000, errors=80, sum_sq=80),
            "b": DecoderStats(patterns=1000, shots=1000, errors=5, sum_sq=5),
        },
        extra={"decoder_status": {"a": "done", "b": "running"}},
    )
    [pt] = estimate_config(cfg, [cal], [earlier]).points
    a, b = pt.decoders
    assert a.remaining == 0 and a.done == 1000
    assert b.errors == 6 and b.shots == 1200 and b.remaining == b.total - 1000
