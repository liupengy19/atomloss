"""atomloss.sim.plan: loop sizes, max_shots truncation, stopping decisions, point selection."""

from __future__ import annotations

import pytest

from atomloss.config import StoppingSpec, load_config
from atomloss.sim.plan import LoopSchedule, PointSelection, combine_status, decide, loop_shots


def stopping(**kw: object) -> StoppingSpec:
    return StoppingSpec(**kw)  # type: ignore[arg-type]


def test_loop_shots_table() -> None:
    s = stopping(first_loop_shots=20000, growth=1.5, max_loop_shots=40000)
    assert [loop_shots(k, s) for k in range(5)] == [20000, 30000, 40000, 40000, 40000]
    s = stopping(first_loop_shots=1000, growth=1.3, max_loop_shots=10**9)
    # int() after every step: 1000, 1300, 1690, 2197, 2856, 3712.
    assert [loop_shots(k, s) for k in range(6)] == [1000, 1300, 1690, 2197, 2856, 3712]
    s = stopping(first_loop_shots=50000, growth=2.0, max_loop_shots=40000)
    assert [loop_shots(k, s) for k in range(3)] == [50000, 40000, 40000]  # loop 0 uncapped
    s = stopping(first_loop_shots=7, growth=1.0, max_loop_shots=40000)
    assert [loop_shots(k, s) for k in range(3)] == [7, 7, 7]
    with pytest.raises(ValueError):
        loop_shots(-1, s)


def test_schedule_blocks_and_truncation() -> None:
    s = stopping(first_loop_shots=1000, growth=2.0, max_loop_shots=3000, max_shots=5500)
    sched = LoopSchedule(s, 1, 256)
    plans = [sched.plan(k) for k in range(5)]
    assert [p.patterns if p else None for p in plans] == [1000, 2000, 2500, None, None]
    first = plans[0]
    assert first is not None
    assert first.num_blocks == 4
    assert first.block_sizes() == (256, 256, 256, 232)
    assert [first.block_start(b) for b in range(4)] == [0, 256, 512, 768]
    assert [p.shots_before for p in plans if p] == [0, 1000, 3000]
    with pytest.raises(IndexError):
        first.block_size(4)


def test_schedule_with_several_shots_per_pattern() -> None:
    s = stopping(first_loop_shots=1000, growth=1.5, max_loop_shots=4000, max_shots=3100)
    sched = LoopSchedule(s, 3, 100)
    p0, p1, p2 = sched.plan(0), sched.plan(1), sched.plan(2)
    assert p0 is not None and p1 is not None
    assert (p0.patterns, p0.shots) == (334, 1002)  # ceil(1000 / 3)
    assert (p1.patterns, p1.shots) == (500, 1500)
    assert p2 is not None and p2.patterns == (3100 - 2502) // 3  # never exceeds max_shots
    assert p2.shots_before + p2.shots <= 3100
    assert sched.plan(3) is None
    with pytest.raises(ValueError):
        LoopSchedule(stopping(max_shots=2), 3, 10)


@pytest.mark.parametrize(
    ("errors", "loops", "shots", "elapsed", "kw", "expected"),
    [
        (300, 1, 20000, 0.0, {}, "done"),
        (299, 1, 20000, 0.0, {}, None),
        (500, 1, 20000, 0.0, {"min_loops": 2}, None),  # min_loops not reached
        (500, 2, 40000, 0.0, {"min_loops": 2}, "done"),
        (10, 3, 100_000_000, 0.0, {}, "max_shots"),
        (10, 3, 99_999_999, 0.0, {}, None),
        (400, 1, 100_000_000, 0.0, {"min_loops": 5}, "done"),  # guard + enough errors
        (10, 1, 20000, 99.0, {"max_seconds": 100.0}, None),
        (10, 1, 20000, 100.0, {"max_seconds": 100.0}, "max_time"),
        (10, 1, 20000, 1e9, {}, None),  # max_seconds = 0: off
        (10, 1, 20000, 100.0, {"max_seconds": 100.0, "min_loops": 9}, "max_time"),
        (0, 1, 2000, 0.0, {"min_errors": 0}, "done"),
    ],
)
def test_decide_table(
    errors: int,
    loops: int,
    shots: int,
    elapsed: float,
    kw: dict[str, object],
    expected: str | None,
) -> None:
    assert decide(errors, loops, shots, elapsed, stopping(**kw), 1) == expected


def test_decide_max_shots_respects_m() -> None:
    s = stopping(max_shots=1000)
    assert decide(0, 1, 998, 0.0, s, 3) == "max_shots"  # no room for another pattern of 3
    assert decide(0, 1, 997, 0.0, s, 3) is None


def test_combine_status() -> None:
    assert combine_status([]) == "done"
    assert combine_status(["done", "done"]) == "done"
    assert combine_status(["done", "max_shots"]) == "max_shots"
    assert combine_status(["max_shots", "max_time", "done"]) == "max_time"
    assert combine_status(["max_time", "failed"]) == "failed"
    assert combine_status(["failed", "running"]) == "running"
    with pytest.raises(ValueError):
        combine_status(["bogus"])


@pytest.fixture
def cfg():
    return load_config(
        {
            "schema": "atomloss/1",
            "code": {"variant": "ROTATED"},
            "noise": dict.fromkeys(
                ("reset", "gate1", "gate2", "measure", "idle_pauli", "loss", "idle_loss"), 0.5
            )
            | {"herald_flip": 0.25},
            "sweep": {"distances": [3, 5, 7], "p": [0.001, 0.002, 0.003, 0.004]},
            "sampling": {"seed": 1},
            "decoders": {"naive": {"type": "naive_matching"}},
        }
    )


def keys(points: tuple) -> list[tuple[int, int]]:
    return [(pt.d, pt.p_index) for pt in points]


def test_point_selection(cfg) -> None:
    ps = cfg.sweep.p
    pts = cfg.points()
    assert keys(PointSelection.parse([], ps).select(pts)) == keys(pts)
    assert keys(PointSelection.parse(["d=5"], ps).select(pts)) == [(5, i) for i in range(4)]
    sel = PointSelection.parse(["d=3,7", "p=0:2"], ps)
    assert keys(sel.select(pts)) == [(3, 0), (3, 1), (7, 0), (7, 1)]
    assert keys(PointSelection.parse(["p=2:"], ps).select(pts)) == [
        (d, i) for d in (3, 5, 7) for i in (2, 3)
    ]
    assert keys(PointSelection.parse(["p=-1", "d=3"], ps).select(pts)) == [(3, 3)]
    assert keys(PointSelection.parse(["p=1,3", "d=3"], ps).select(pts)) == [(3, 1), (3, 3)]
    assert keys(PointSelection.parse(["p=0.002", "d=5"], ps).select(pts)) == [(5, 1)]
    assert keys(PointSelection.parse(["d=9"], ps).select(pts)) == []


@pytest.mark.parametrize("token", ["x=1", "d", "d=", "d=five", "p=9", "p=0.5", "p=a:b"])
def test_point_selection_errors(cfg, token: str) -> None:
    with pytest.raises(ValueError):
        PointSelection.parse([token], cfg.sweep.p)
