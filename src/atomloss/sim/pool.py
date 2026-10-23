"""Persistent fork pool of the scheduler: worker processes, their pipes and heartbeat slots.

Workers are forked on demand (up to ``size``) from the scheduler process after decoder preparation,
so they inherit the prepared state copy-on-write; a killed or crashed worker's slot is reused by a
fresh fork. The scheduler must not run threads when it forks: all communication is through one
duplex pipe per worker, multiplexed with one persistent selector (epoll) together with the process
sentinels (which become ready when a worker dies).
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import select
import selectors
import signal
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from pathlib import Path
from typing import Any, cast

from atomloss.sim.tasks import PointContext, Task
from atomloss.sim.watchdog import Heartbeats, Overdue
from atomloss.sim.worker import WorkerOptions, worker_main

__all__ = ["WorkerHandle", "WorkerPool", "physical_cores", "resolve_workers"]

log = logging.getLogger(__name__)

_DRAIN = 64  # messages read from a live worker per wait() call
_DRAIN_DEAD = 10_000  # bound on the messages read from a dead worker's pipe


def physical_cores() -> int:
    """Physical cores available to this process (SMT siblings counted once)."""
    cpus = sorted(os.sched_getaffinity(0))
    cores: set[tuple[str, str]] = set()
    for cpu in cpus:
        topo = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            package = (topo / "physical_package_id").read_text().strip()
            core = (topo / "core_id").read_text().strip()
        except OSError:
            return max(1, len(cpus) // 2)
        cores.add((package, core))
    return max(1, len(cores))


def resolve_workers(value: int | str) -> int:
    """Worker count: ``0`` / ``"0"`` / ``"auto"`` -> CPUs available minus 2, ``"physical"`` ->
    physical cores minus 2, else the given positive number."""
    if value in (0, "0", "auto"):
        return max(1, (os.process_cpu_count() or 1) - 2)
    if value == "physical":
        return max(1, physical_cores() - 2)
    try:
        count = int(value)
    except ValueError:
        msg = f"workers must be a positive integer, 'physical' or 'auto', got {value!r}"
        raise ValueError(msg) from None
    if count < 1:
        raise ValueError(f"workers must be >= 1, got {count}")
    return count


def _readable(conn: Connection) -> bool:
    """Whether ``conn`` has data (or EOF) right now; cheaper than ``Connection.poll``."""
    poller = select.poll()
    poller.register(conn.fileno(), select.POLLIN)
    return bool(poller.poll(0))


@dataclass(eq=False)
class WorkerHandle:
    """Scheduler-side view of one worker process."""

    slot: int
    process: BaseProcess
    conn: Connection
    spawned: float
    task: Task | None = None  # in-flight task
    job: Any = None  # the scheduler's bookkeeping object of ``task``
    busy_since: float = 0.0
    busy: float = 0.0  # completed busy seconds
    kill: Overdue | None = None  # why the watchdog killed it
    # Mirrors of the worker's LRU caches (affinity): point ids and (pid, loop, block).
    points: OrderedDict[int, None] = field(default_factory=OrderedDict)
    blocks: OrderedDict[tuple[int, int, int], None] = field(default_factory=OrderedDict)

    @property
    def pid(self) -> int | None:
        return self.process.pid

    @property
    def idle(self) -> bool:
        return self.task is None and self.kill is None


class WorkerPool:
    """Up to ``size`` forked workers; see the module docstring."""

    def __init__(
        self, size: int, contexts: Mapping[int, PointContext], options: WorkerOptions
    ) -> None:
        if size < 1:
            raise ValueError(f"need at least one worker, got {size}")
        self.size = size
        self.contexts: dict[int, PointContext] = dict(contexts)
        self.options = options
        self.heartbeats = Heartbeats(size)
        self.slots: list[WorkerHandle | None] = [None] * size
        self.spawned = 0
        self._mp = multiprocessing.get_context("fork")
        self._selector = selectors.DefaultSelector()
        self._retired_alive = 0.0
        self._retired_busy = 0.0
        self._t0 = time.monotonic()

    # -- processes -----------------------------------------------------------------------------

    def live(self) -> list[WorkerHandle]:
        return [h for h in self.slots if h is not None]

    def idle(self) -> list[WorkerHandle]:
        return [h for h in self.slots if h is not None and h.idle]

    def busy(self) -> list[WorkerHandle]:
        return [h for h in self.slots if h is not None and h.task is not None]

    def has_free_slot(self) -> bool:
        return any(h is None for h in self.slots)

    def spawn(self) -> WorkerHandle:
        """Fork a worker into the first free slot."""
        slot = next(i for i, h in enumerate(self.slots) if h is None)
        if threading.active_count() > 1:
            log.warning("forking a worker while %d threads run", threading.active_count())
        parent_conn, child_conn = self._mp.Pipe(duplex=True)
        inherited = [h.conn for h in self.live()] + [parent_conn]
        self.heartbeats.reset(slot)
        process = self._mp.Process(
            target=worker_main,
            args=(
                slot,
                child_conn,
                os.getpid(),
                self.contexts,
                self.heartbeats,
                self.options,
                inherited,
            ),
            name=f"atomloss-worker-{slot}",
            daemon=True,
        )
        process.start()
        child_conn.close()
        handle = WorkerHandle(slot, process, cast(Connection, parent_conn), time.monotonic())
        self._selector.register(handle.conn, selectors.EVENT_READ, (handle, False))
        self._selector.register(process.sentinel, selectors.EVENT_READ, (handle, True))
        self.slots[slot] = handle
        self.spawned += 1
        return handle

    def register(self, ctx: PointContext) -> None:
        """Make a point known to current and future workers (pickled to the live ones)."""
        self.contexts[ctx.pid] = ctx
        for h in self.live():
            self.send(h, ("ctx", ctx))

    def send(self, handle: WorkerHandle, msg: object) -> bool:
        """Send a message; False if the worker is gone (its sentinel reports the death)."""
        try:
            handle.conn.send(msg)
        except OSError:
            return False
        return True

    def wait(self, timeout: float) -> tuple[list[tuple[WorkerHandle, Any]], list[WorkerHandle]]:
        """Messages that arrived within ``timeout`` and the workers that died (in that order).

        A dead worker's pipe is drained before its death is reported.
        """
        if not self.live():
            time.sleep(timeout)
            return [], []
        handles: dict[int, WorkerHandle] = {}
        exited: set[int] = set()
        for key, _ in self._selector.select(timeout):
            h, is_sentinel = key.data
            handles[h.slot] = h
            if is_sentinel:
                exited.add(h.slot)
        messages: list[tuple[WorkerHandle, Any]] = []
        deaths: list[WorkerHandle] = []
        for slot, h in handles.items():
            eof = False
            dead = slot in exited
            for i in range(_DRAIN_DEAD if dead else _DRAIN):
                try:
                    if (i or dead) and not _readable(h.conn):
                        break
                    messages.append((h, h.conn.recv()))
                except (EOFError, OSError):
                    eof = True
                    break
            if slot in exited or eof:
                if eof and slot not in exited:
                    h.process.join(5.0)
                    if h.process.is_alive():  # closed its pipe but lingers
                        self._signal(h, signal.SIGKILL)
                        h.process.join(5.0)
                deaths.append(h)
        return messages, deaths

    def kill(self, handle: WorkerHandle, reason: Overdue) -> None:
        handle.kill = reason
        self._signal(handle, signal.SIGKILL)

    def _signal(self, handle: WorkerHandle, sig: int) -> None:
        pid = handle.process.pid
        if pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, sig)

    def retire(self, handle: WorkerHandle, now: float | None = None) -> int | None:
        """Reap a dead worker and free its slot; returns its exit code."""
        now = time.monotonic() if now is None else now
        for obj in (handle.conn, handle.process.sentinel):
            with contextlib.suppress(KeyError, ValueError):
                self._selector.unregister(obj)
        handle.process.join(5.0)
        with contextlib.suppress(OSError):
            handle.conn.close()
        if self.slots[handle.slot] is handle:
            self.slots[handle.slot] = None
        self.heartbeats.reset(handle.slot)
        self._retired_alive += now - handle.spawned
        self._retired_busy += handle.busy + (now - handle.busy_since if handle.task else 0.0)
        return handle.process.exitcode

    def kill_all(self) -> None:
        for h in self.live():
            self._signal(h, signal.SIGKILL)
        for h in self.live():
            self.retire(h)

    def shutdown(self, timeout: float) -> None:
        """Ask every worker to exit, then kill the ones that did not within ``timeout``; the pool
        cannot be used afterwards."""
        live = self.live()
        for h in live:
            if h.task is None:
                self.send(h, None)
            else:
                self._signal(h, signal.SIGKILL)
        deadline = time.monotonic() + timeout
        for h in live:
            h.process.join(max(0.0, deadline - time.monotonic()))
            if h.process.is_alive():
                self._signal(h, signal.SIGKILL)
            self.retire(h)
        self._selector.close()

    # -- accounting ----------------------------------------------------------------------------

    def busy_seconds(self, now: float) -> float:
        total = self._retired_busy
        for h in self.live():
            total += h.busy + (now - h.busy_since if h.task is not None else 0.0)
        return total

    def alive_seconds(self, now: float) -> float:
        return self._retired_alive + sum(now - h.spawned for h in self.live())
