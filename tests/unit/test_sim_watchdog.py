"""atomloss.sim.watchdog: shared-memory heartbeats across fork and the kill rule."""

from __future__ import annotations

import multiprocessing
import time

from atomloss.sim.watchdog import FINISHED, Beat, Heartbeats, overdue


def _child(hb: Heartbeats) -> None:
    hb.start(1, 42)
    hb.phase(1, 2)
    hb.shot(1, 7)


def test_heartbeats_are_shared_with_forked_children() -> None:
    hb = Heartbeats(3)
    assert hb.read(1).seq == -1
    t0 = time.monotonic()
    proc = multiprocessing.get_context("fork").Process(target=_child, args=(hb,))
    proc.start()
    proc.join(10)
    assert proc.exitcode == 0
    beat = hb.read(1)
    assert (beat.seq, beat.label, beat.pos) == (42, 2, 7)
    assert t0 <= beat.t0 <= time.monotonic()
    assert hb.read(0).seq == -1 and hb.read(2).seq == -1
    hb.reset(1)
    assert hb.read(1).seq == -1


def test_overdue_rule() -> None:
    labels = ("naive", "mle")
    limits = {"mle": 130.0}
    now = 1000.0
    # MILP shot: per-shot limit from the shot's heartbeat.
    assert overdue(Beat(5, 1, 3, now - 129), 5, labels, limits, 600.0, 0.0, now) is None
    late = overdue(Beat(5, 1, 3, now - 131), 5, labels, limits, 600.0, 0.0, now)
    assert late is not None and late.shot_timeout and (late.label, late.pos) == ("mle", 3)
    assert late.limit == 130.0
    # Matching decoder / setup / sampling: the task limit.
    assert overdue(Beat(5, 0, -1, now - 500), 5, labels, limits, 600.0, 0.0, now) is None
    late = overdue(Beat(5, 0, -1, now - 601), 5, labels, limits, 600.0, 0.0, now)
    assert late is not None and not late.shot_timeout
    late = overdue(Beat(5, -1, -1, now - 601), 5, labels, limits, 600.0, 0.0, now)
    assert late is not None and not late.shot_timeout
    # MILP decoder before its first shot: task limit.
    assert overdue(Beat(5, 1, -1, now - 200), 5, labels, limits, 600.0, 0.0, now) is None
    # Heartbeat of an older task: measured from the dispatch time.
    assert overdue(Beat(4, 1, 3, now - 1e5), 5, labels, limits, 600.0, now - 10, now) is None
    late = overdue(Beat(4, 1, 3, now - 1e5), 5, labels, limits, 600.0, now - 700, now)
    assert late is not None and not late.shot_timeout
    # A finished task (result on its way) is never overdue; an older finished one is.
    assert (
        overdue(Beat(5, FINISHED, -1, now - 1e5), 5, labels, limits, 600.0, now - 1e5, now) is None
    )
    late = overdue(Beat(4, FINISHED, -1, now - 1e5), 5, labels, limits, 600.0, now - 700, now)
    assert late is not None and not late.shot_timeout


def test_finish_keeps_the_sequence_number() -> None:
    hb = Heartbeats(1)
    hb.start(0, 9)
    hb.phase(0, 1)
    hb.shot(0, 4)
    hb.finish(0)
    beat = hb.read(0)
    assert (beat.seq, beat.label, beat.pos) == (9, FINISHED, -1)
