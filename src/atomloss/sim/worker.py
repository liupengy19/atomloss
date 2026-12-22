"""Worker process: samples RNG blocks and runs decoder sessions for the scheduler's tasks.

A worker is forked from the scheduler after decoder preparation and inherits every
``PointContext`` (bundles and prepared decoders, copy-on-write). It builds the ``LossSampler`` of a
point and opens its decoder sessions lazily, keeping the most recently used points (LRU) and the
most recently sampled blocks, so pattern sub-ranges of one block do not re-sample it.

Messages on the worker's pipe: from the scheduler a ``Task``, ``("ctx", PointContext)`` (a point
registered after the fork) or ``None`` (exit); to the scheduler ``("done", TaskResult)``,
``("error", seq, traceback)`` and ``("log", record_dict)``. Workers die with the scheduler
(``PR_SET_PDEATHSIG`` and pipe EOF) and leave its session: Ctrl-C in a terminal signals the whole
foreground process group, and Gurobi turns a SIGINT into an interrupted solve even when the process
ignores it, so only the scheduler, which owns interrupt handling, may receive terminal signals.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import logging
import os
import signal
import time
import traceback
from collections import OrderedDict
from collections.abc import Iterable, MutableMapping
from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any

import numpy as np

from atomloss.config.enums import PatternType
from atomloss.sim.seeds import block_seed, pattern_generator
from atomloss.sim.shots import syndromes_file, write_block_syndromes
from atomloss.sim.tasks import (
    HARD_TIMEOUT,
    LabelResult,
    PointContext,
    SessionLike,
    Task,
    TaskResult,
    selection,
)
from atomloss.sim.watchdog import Heartbeats

if TYPE_CHECKING:
    from atomloss.loss.batch import ShotBatch
    from atomloss.loss.sampler import LossSampler

__all__ = ["WorkerOptions", "WorkerState", "init_helper", "worker_main"]

log = logging.getLogger(__name__)

_PR_SET_PDEATHSIG = 1


@dataclass(frozen=True, slots=True)
class WorkerOptions:
    points: int = 2  # LRU of points (sampler + decoder sessions) per worker
    blocks: int = 8  # LRU of sampled blocks per worker
    log_level: int = logging.INFO


class _PointState:
    """A point's sampler and open decoder sessions inside one worker."""

    def __init__(self, ctx: PointContext) -> None:
        self.ctx = ctx
        self._sampler: LossSampler | None = None
        self.sessions: dict[str, SessionLike] = {}

    @property
    def sampler(self) -> LossSampler:
        if self._sampler is None:
            from atomloss.loss.sampler import LossSampler

            ctx = self.ctx
            self._sampler = LossSampler(
                ctx.bundle.circuit, ctx.herald_flip, pauli_free=ctx.pauli_free
            )
        return self._sampler

    def session(self, label: str) -> SessionLike:
        session = self.sessions.get(label)
        if session is None:
            session = self.ctx.decoders[label].open()
            self.sessions[label] = session
        return session

    def close(self) -> None:
        sessions, self.sessions = self.sessions, {}
        for label, session in sessions.items():
            try:
                session.close()
            except Exception:
                log.exception("closing decoder %r of point %d failed", label, self.ctx.pid)
        self._sampler = None


class WorkerState:
    """Caches and task execution of one worker (usable in-process, e.g. for tests)."""

    def __init__(
        self,
        slot: int,
        contexts: MutableMapping[int, PointContext],
        heartbeats: Heartbeats | None,
        options: WorkerOptions,
    ) -> None:
        self.slot = slot
        self.contexts = contexts
        self.heartbeats = heartbeats
        self.options = options
        self._points: OrderedDict[int, _PointState] = OrderedDict()
        self._blocks: OrderedDict[tuple[int, int, int], ShotBatch] = OrderedDict()

    def _point(self, pid: int) -> _PointState:
        state = self._points.get(pid)
        if state is None:
            state = _PointState(self.contexts[pid])
            self._points[pid] = state
            while len(self._points) > self.options.points:
                _, old = self._points.popitem(last=False)
                old.close()
        self._points.move_to_end(pid)
        return state

    def _block(self, state: _PointState, task: Task) -> tuple[ShotBatch, float]:
        """The task's block and the seconds spent sampling it (0 when cached; the one-off
        compilation of the point's sampler is not included)."""
        key = (task.pid, task.loop, task.block)
        batch = self._blocks.get(key)
        if batch is not None:
            self._blocks.move_to_end(key)
            return batch, 0.0
        ctx = state.ctx
        sampler = state.sampler
        t0 = time.perf_counter()
        seed = block_seed(ctx.seed, ctx.d, ctx.p, task.loop, task.block)
        forced = None
        if ctx.patterns.type is not PatternType.BERNOULLI:
            from atomloss.loss.patterns import draw_patterns

            rng = pattern_generator(ctx.seed, ctx.d, ctx.p, task.loop, task.block)
            forced = draw_patterns(sampler, task.n_block, rng, ctx.patterns)
        batch = sampler.sample(
            task.n_block, ctx.m, seed, forced=forced, return_patterns=ctx.loss_patterns
        )
        if ctx.syndromes is not None:
            path = syndromes_file(ctx.syndromes, ctx.d, ctx.p_index, task.loop, task.block)
            if not path.exists():
                write_block_syndromes(path, batch)
        self._blocks[key] = batch
        while len(self._blocks) > self.options.blocks:
            self._blocks.popitem(last=False)
        return batch, time.perf_counter() - t0

    def run(self, task: Task) -> TaskResult:
        """Sample (or reuse) the task's block and decode its shots with every listed decoder."""
        t_start = time.perf_counter()
        hb, slot = self.heartbeats, self.slot
        if hb is not None:
            hb.start(slot, task.seq)
        state = self._point(task.pid)
        ctx = state.ctx
        batch, sample_seconds = self._block(state, task)
        if batch.n_patterns != task.n_block or batch.m != ctx.m:
            raise RuntimeError(f"cached block has layout {batch.n_patterns}x{batch.m}")
        sel = selection(task.n_block, ctx.m, task.lo, task.hi)
        shots = task.patterns * ctx.m
        obs_bits = np.unpackbits(batch.obs, axis=1, count=batch.num_shots, bitorder="little")
        obs_bits = obs_bits.astype(np.bool_)
        if sel is not None:
            obs_bits = obs_bits[:, sel]
        on_shot = None if hb is None else functools.partial(hb.shot, slot)
        results: dict[str, LabelResult] = {}
        for i, label in enumerate(task.labels):
            if hb is not None:
                hb.phase(slot, i)
            session = state.session(label)
            skip = task.hard_timeouts(label)
            res = session.decode(batch, sel, hard_timeout=skip, on_shot=on_shot)
            pred = np.asarray(res.pred, dtype=np.bool_)
            status = np.array(res.status, dtype=np.uint8)
            if pred.shape != (shots,) or status.shape != (shots,):
                raise RuntimeError(
                    f"decoder {label!r} returned pred{pred.shape} / status{status.shape} for "
                    f"{shots} shots"
                )
            if skip:
                status[list(skip)] = HARD_TIMEOUT
            fail = pred != obs_bits[ctx.obs_index[label]]
            packed = np.packbits(fail, bitorder="little").tobytes()
            results[label] = LabelResult(packed, status, float(res.seconds))
        obs = None
        if task.want_obs:
            obs = np.packbits(obs_bits, axis=1, bitorder="little").tobytes()
        if hb is not None:
            hb.finish(slot)
        return TaskResult(
            seq=task.seq,
            sample_seconds=sample_seconds,
            busy_seconds=time.perf_counter() - t_start,
            decoders=results,
            obs=obs,
        )

    def drop(self, pid: int) -> None:
        """Forget a point's sessions, sampler and blocks (after an error)."""
        state = self._points.pop(pid, None)
        if state is not None:
            state.close()
        for key in [k for k in self._blocks if k[0] == pid]:
            del self._blocks[key]

    def close(self) -> None:
        while self._points:
            _, state = self._points.popitem()
            state.close()
        self._blocks.clear()


class _PipeLogHandler(logging.Handler):
    """Forwards log records to the scheduler over the worker's pipe."""

    def __init__(self, conn: Connection, slot: int) -> None:
        super().__init__()
        self._conn = conn
        self._name = f"worker-{slot}"
        self._formatter = logging.Formatter()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info:
                msg = f"{msg}\n{self._formatter.formatException(record.exc_info)}"
            data: dict[str, Any] = {
                "name": record.name,
                "levelno": record.levelno,
                "levelname": record.levelname,
                "msg": msg,
                "created": record.created,
                "msecs": record.msecs,
                "process": record.process,
                "processName": self._name,
                "pathname": record.pathname,
                "lineno": record.lineno,
                "funcName": record.funcName,
            }
            self._conn.send(("log", data))
        except Exception:
            pass  # the scheduler is gone or the record is unprintable: drop it


def _die_with_parent(parent: int) -> None:
    with contextlib.suppress(OSError, AttributeError):
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != parent:  # the scheduler died before prctl took effect
        os._exit(1)


def init_helper(parent: int) -> None:
    """Initializer of the scheduler's temporary helper processes (decoder preparation): leave
    SIGINT to the scheduler, which terminates them, and die with it."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _die_with_parent(parent)


def _setup_child(
    slot: int, conn: Connection, parent: int, inherited: Iterable[Connection], level: int
) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    with contextlib.suppress(OSError):
        os.setsid()  # no terminal signals (see the module docstring)
    _die_with_parent(parent)
    for other in inherited:  # the scheduler's ends of every pipe: keep EOF detection working
        with contextlib.suppress(OSError):
            other.close()
    # Replace (never close: the descriptors are shared with the scheduler) inherited handlers.
    handler = _PipeLogHandler(conn, slot)
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in list(logging.root.manager.loggerDict):
        logger = logging.root.manager.loggerDict[name]
        if isinstance(logger, logging.Logger) and logger.handlers:
            logger.handlers = []


def worker_main(
    slot: int,
    conn: Connection,
    parent: int,
    contexts: MutableMapping[int, PointContext],
    heartbeats: Heartbeats,
    options: WorkerOptions,
    inherited: Iterable[Connection],
) -> None:
    """Entry point of a forked worker; returns when told to exit or when the scheduler is gone."""
    _setup_child(slot, conn, parent, inherited, options.log_level)
    state = WorkerState(slot, dict(contexts), heartbeats, options)
    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            if msg is None:
                break
            if isinstance(msg, Task):
                try:
                    reply: tuple[Any, ...] = ("done", state.run(msg))
                except Exception:
                    reply = ("error", msg.seq, traceback.format_exc())
                    state.drop(msg.pid)
                    heartbeats.finish(slot)
                try:
                    conn.send(reply)
                except OSError:
                    break
            elif isinstance(msg, tuple) and msg and msg[0] == "ctx":
                ctx: PointContext = msg[1]
                state.contexts[ctx.pid] = ctx
    finally:
        state.close()
