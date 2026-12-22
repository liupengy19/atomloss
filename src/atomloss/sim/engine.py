"""Single-machine simulation engine: plan, schedule, decode and record the points of any number of
configs on one pool of worker processes.

Phases of :func:`run_configs` (:func:`run_config` is the one-config case):

1. Per config (:class:`RunJob`): open (or resume) the ledger next to the result file and replay
   it: completed tasks refill their blocks, ``loop_done`` records re-apply the stopping decisions
   that were taken, failures are re-applied (``retry_failed`` retries them instead).
2. Build each point's ``CircuitBundle`` and prepare the decoders of every point that still has
   work, all configs before any worker exists. Preparation runs in this (parent) process, with
   expensive steps fanned out over a temporary fork pool (``map_fn``); with many points and a
   preparer that allows it (``parallel_points``), whole points are prepared in parallel helper
   processes instead and the prepared decoders come back pickled. Nothing here may leave a thread
   or a Gurobi environment behind. A decoder whose preparation fails is marked failed and the
   point runs with its other decoders (the point ends up ``failed``); if every decoder fails the
   point fails.
3. Fork persistent workers on demand (:mod:`atomloss.sim.pool`) and schedule tasks: pattern ranges
   of a block, decoded by all matching decoders together or by one MILP decoder, sized by measured
   cost so that a task lasts about ``runtime.chunk_seconds`` (guided: smaller towards the end of a
   loop, so that loops with fewer blocks than workers still keep every worker busy). Workers keep
   recently used points and blocks; a worker prefers blocks it already holds.
4. Every completed task is appended to its config's ledger (batched: one ``fsync`` at most every
   ``flush_seconds``); complete blocks are added to the statistics, complete loops trigger the
   per-decoder stopping decisions right away, and result files are rewritten atomically after
   loop boundaries (with the same batching) and at the end.

Point selection (:class:`_Scheduler`): at most ``max_active_points`` points are active at a time;
idle workers only take tasks of active points, and a worker that finds none activates one more
point (work-conserving). Points are activated longest first (LPT) by their estimated remaining
core-seconds (:mod:`atomloss.sim.estimate`: cost per shot times expected shots, calibrated from
the first tasks of every point and shared with the waiting points of the same config, decoder and
distance), and active points get idle workers in the same order, so the points that would end
the run late start early and keep the whole pool while their loops are open; the tail of a run is
then made of short points and of shrinking guided tasks. Affinity: a worker keeps working on a
point it holds (sampler compiled, sessions open) while that point's estimate is at least
``affinity`` times the largest one. Fairness: every ``1/fair_share``-th
activation goes round robin over the configs in input order, and up to ``fair_share`` of the
workers first serve configs that have no task running at all, so no config waits for all the long
points of the others.

The data depend only on the configs: blocks are the RNG unit (:mod:`atomloss.sim.seeds`), loop
sizes depend only on the loop index, and statistics are assembled per block. So results do not
depend on the number of workers, the task sizes, the order of points, the other configs of a
batch or interruptions.

Structure: ``_PointRun`` holds one point's loop/stopping/statistics state, ``_ConfigRun`` one
config's points, ledger and result file, and ``_Scheduler`` drives the points of all configs on
one pool (point ids are unique across configs).

Failures: a shot that runs longer than its MILP decoder's hard timeout gets its worker SIGKILLed
and respawned; the task is redone with that shot marked ``hard_timeout`` (naive-matching fallback,
``Status.HARD_TIMEOUT``). Any other crash is retried up to ``max_attempts`` times, then the point
fails and the others continue. Failed points and decoders stay failed when a run is resumed
(``point_failed`` / ``decoder_failed`` records); ``retry_failed`` resumes failed points where they
stopped (``point_retry``) and redoes points with a failed decoder from scratch (``point_reset``:
a decoder cannot join the loops it missed). SIGINT/SIGTERM: the first stops dispatching and waits
up to ``interrupt_grace`` seconds for in-flight tasks, the second kills the workers; either way
the ledgers and result files stay valid and :class:`RunInterrupted` is raised. Signals within
``interrupt_debounce`` seconds of the first count as one (``uv run`` forwards the SIGINT of a
terminal Ctrl-C to its child, which also receives it directly). Workers run in their own session,
so terminal signals reach the scheduler only.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import dataclasses
import functools
import itertools
import logging
import math
import multiprocessing
import os
import pickle
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import FrameType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

import stim

from atomloss.circuits.tags import LOSS_TAG
from atomloss.config import (
    Config,
    ConfigError,
    DecoderConfig,
    MilpParams,
    Point,
    config_hash,
    physics_hash,
)
from atomloss.results import (
    DecoderStats,
    Ledger,
    LedgerError,
    PairStats,
    PointResult,
    ResultFile,
    collect_provenance,
    ledger_path,
    load_result,
    pair_key,
    provenance,
    shots_dir,
)
from atomloss.sim.estimate import (
    Calibration,
    KindKey,
    calibration_stopping,
    decoder_kind_key,
    expected_shots,
    ler_estimate,
    remaining_work,
)
from atomloss.sim.plan import LoopPlan, LoopSchedule, combine_status, decide
from atomloss.sim.pool import WorkerHandle, WorkerPool
from atomloss.sim.seeds import RNG_LAYOUT
from atomloss.sim.shots import (
    BlockAssembly,
    TaskData,
    pairs_of,
    shots_file,
    task_data_from_record,
    task_data_from_result,
    task_record,
    write_block_shots,
)
from atomloss.sim.tasks import DecoderKind, PointContext, PreparedLike, Task, TaskResult
from atomloss.sim.watchdog import overdue
from atomloss.sim.worker import WorkerOptions, init_helper

if TYPE_CHECKING:
    from atomloss.circuits.bundle import CircuitBundle
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem

__all__ = [
    "EngineOptions",
    "LayoutMismatch",
    "MapFn",
    "Preparer",
    "RegistryPreparer",
    "RunInterrupted",
    "RunJob",
    "calibrate",
    "circuit_stats",
    "run_config",
    "run_configs",
]

log = logging.getLogger(__name__)

type MapFn = Callable[[Callable[[Any], Any], Iterable[Any]], Iterable[Any]]


class Preparer(Protocol):
    """Builds the prepared decoder of one label at one point (in the scheduler process).

    A preparer whose ``parallel_points`` attribute is true may also be called in forked helper
    processes (one point each, ``map_fn=map``); its prepared decoders must then be picklable.
    """

    def __call__(
        self, label: str, bundle: CircuitBundle, cfg: DecoderConfig, /, *, map_fn: MapFn
    ) -> PreparedLike: ...


class RegistryPreparer:
    """Default :class:`Preparer`: ``LossProblem.build`` + ``registry.prepare_decoder``.

    Decoders of one point with the same detector/observable filter share one ``LossProblem``
    (decoders memoise derived products on it); problems of earlier points are dropped. Expensive
    products go to ``cache`` (default: ``PrepCache()``, i.e. ``$ATOMLOSS_CACHE_DIR`` or
    ``~/.cache/atomloss``; None disables the disk cache).
    """

    parallel_points: ClassVar[bool] = True

    def __init__(self, cache: PrepCache | Literal["default"] | None = "default") -> None:
        if cache == "default":
            from atomloss.decoders.cache import PrepCache

            cache = PrepCache()
        self.cache = cache
        self._bundle: CircuitBundle | None = None
        self._problems: dict[tuple[tuple[str, ...], str], LossProblem] = {}

    def __call__(
        self, label: str, bundle: CircuitBundle, cfg: DecoderConfig, *, map_fn: MapFn
    ) -> PreparedLike:
        from atomloss.decoders.problem import LossProblem
        from atomloss.decoders.registry import prepare_decoder

        if isinstance(cfg, MilpParams) and (reason := gurobi_unavailable()) is not None:
            raise RuntimeError(f"Gurobi cannot start an environment: {reason}")
        if bundle is not self._bundle:
            self._bundle, self._problems = bundle, {}
        key = (tuple(cfg.detectors), cfg.observable)
        problem = self._problems.get(key)
        if problem is None:
            problem = LossProblem.build(bundle, cfg.detectors, cfg.observable)
            self._problems[key] = problem
        return prepare_decoder(problem, cfg, map_fn=map_fn, cache=self.cache)

    def release(self) -> None:
        self._bundle, self._problems = None, {}


_GUROBI_CHECK = (
    "import gurobipy as gp\n"
    "env = gp.Env(empty=True)\n"
    "env.setParam('OutputFlag', 0)\n"
    "env.start()\n"
    "env.dispose()\n"
)


@functools.cache
def gurobi_unavailable() -> str | None:
    """Why no Gurobi environment can start here (None if one can), checked once per process.

    The MILP decoders open their environments in the workers, where a missing license would fail
    every task of a point (and so the other decoders' results there too); checking at preparation
    instead fails only the MILP decoder. The check runs in a subprocess so that the scheduler,
    which forks the workers, never holds Gurobi state.
    """
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _GUROBI_CHECK], capture_output=True, text=True, timeout=300
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"the license check failed: {exc}"
    if proc.returncode == 0:
        return None
    lines = (proc.stderr or proc.stdout).strip().splitlines()
    return lines[-1] if lines else f"the license check exited with code {proc.returncode}"


@dataclass(frozen=True, slots=True)
class EngineOptions:
    """Scheduler knobs that are not part of a config (defaults suit production runs)."""

    task_timeout: float = 600.0  # watchdog limit of anything but a MILP shot, per decoder call ...
    task_timeout_factor: float = 20.0  # ... or this multiple of the expected time, if larger
    hard_timeout_grace: float = 5.0  # kill a MILP shot at effective_hard_timeout + grace
    max_attempts: int = 3  # crashes of one task before its point fails
    interrupt_grace: float = 60.0  # first SIGINT: wait this long for in-flight tasks
    interrupt_debounce: float = 0.5  # signals this soon after the first count as the same one
    progress_seconds: float = 30.0  # period of the progress log line
    min_task_seconds: float = 1.0  # lower bound of the guided task duration
    max_sample_share: float = 0.1  # ... and at least the block's sampling time / this share
    initial_shots: int = 2  # MILP tasks while a decoder's cost is unknown
    initial_matching_shots: int = 256  # matching tasks while the decoders' cost is unknown
    worker_points: int = 2  # LRU of points (sampler + sessions) per worker
    worker_blocks: int = 8  # LRU of sampled blocks per worker
    shutdown_timeout: float = 10.0
    poll_seconds: float = 0.25  # scheduler wake-up period (watchdog resolution)
    flush_seconds: float = 0.5  # ledger fsync / result rewrite at most this often
    max_active_points: int = 64  # points with tasks at a time (more only if workers would idle)
    fair_share: float = 0.25  # share of activations / workers reserved for fairness (0: off)
    affinity: float = 0.5  # a worker stays on a point it holds with >= this share of the top work
    estimate_seconds: float = 10.0  # re-estimate the waiting points at most this often
    parallel_prepare_points: int = 8  # prepare points in parallel helpers from this many on

    def __post_init__(self) -> None:
        if self.max_active_points < 1:
            raise ValueError(f"max_active_points must be >= 1, got {self.max_active_points}")
        if not 0.0 <= self.fair_share <= 1.0:
            raise ValueError(f"fair_share must lie in [0, 1], got {self.fair_share}")


@dataclass(frozen=True, slots=True, kw_only=True)
class RunJob:
    """One config of :func:`run_configs` (the arguments of :func:`run_config`).

    ``out`` None runs in memory: no ledger, no result file, no per-shot output (calibration).
    """

    cfg: Config
    out: Path | None
    config_path: Path | None = None
    points: Sequence[Point] | None = None  # subset of cfg.points(); None = all
    resume: bool = True
    force: bool = False
    retry_failed: bool = False
    preparer: Preparer | None = None  # None: one RegistryPreparer shared by all such jobs


class LayoutMismatch(LedgerError):  # noqa: N818 (reads like LedgerMismatch)
    """The result file has another sample layout (``rng_layout`` other than ``RNG_LAYOUT``): a run
    cannot continue it, and replaces it only with ``force``."""


class RunInterrupted(KeyboardInterrupt):
    """The run was interrupted; the ledgers and results (as last written) are consistent.

    ``result`` is the result of a one-config run (else None), ``results`` those of every config.
    """

    def __init__(self, result: ResultFile | None, results: Sequence[ResultFile] = ()) -> None:
        super().__init__("run interrupted")
        self.result = result
        self.results = list(results) if results else ([result] if result is not None else [])


def circuit_stats(bundle: CircuitBundle) -> dict[str, Any]:
    """Size of a point's circuit as stored in results."""
    circuit = bundle.circuit
    loss_sites = sum(
        len(inst.targets_copy())
        for inst in circuit.flattened()
        if isinstance(inst, stim.CircuitInstruction)
        and inst.name == "I_ERROR"
        and inst.tag == LOSS_TAG
    )
    return {
        "sha256": bundle.sha256,
        "num_qubits": circuit.num_qubits,
        "num_detectors": circuit.num_detectors,
        "num_observables": circuit.num_observables,
        "num_measurements": circuit.num_measurements,
        "num_loss_sites": loss_sites,
    }


# ------------------------------------------------------------------------------------------------
# Per-point state
# ------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class _Job:
    """A task of the scheduler with its retry bookkeeping."""

    pid: int
    loop: int
    block: int
    n_block: int
    lo: int
    hi: int
    labels: tuple[str, ...]
    hard_timeout: dict[str, list[int]] = field(default_factory=dict)
    attempts: int = 0  # crashes so far
    kills: int = 0  # watchdog shot timeouts so far
    errors: list[str] = field(default_factory=list)
    fair: bool = False  # dispatched by the fairness rule

    def task(self, seq: int, want_obs: bool) -> Task:
        hard = tuple((label, tuple(pos)) for label, pos in self.hard_timeout.items() if pos)
        return Task(
            seq=seq,
            pid=self.pid,
            loop=self.loop,
            block=self.block,
            n_block=self.n_block,
            lo=self.lo,
            hi=self.hi,
            labels=self.labels,
            hard_timeout=hard,
            want_obs=want_obs,
        )


def _remove_range(ranges: list[tuple[int, int]], lo: int, hi: int) -> int:
    """Remove ``[lo, hi)`` from a sorted list of disjoint ranges; returns the patterns removed."""
    for i, (a, b) in enumerate(ranges):
        if a <= lo and hi <= b:
            ranges[i : i + 1] = [r for r in ((a, lo), (hi, b)) if r[0] < r[1]]
            return hi - lo
    return 0


class _PointRun:
    """Loop, stopping and statistics state of one point (shared by replay and live runs)."""

    def __init__(self, pid: int, point: Point, bundle: CircuitBundle, owner: _ConfigRun) -> None:
        cfg = owner.cfg
        self.pid = pid  # unique among all points the scheduler runs
        self.owner = owner
        self.point = point
        self.key = (point.d, point.p_index)
        self.bundle = bundle
        self.circuit = circuit_stats(bundle)
        self.labels = tuple(cfg.decoders)
        self.kind_keys: dict[str, KindKey] = {
            label: decoder_kind_key(dcfg) for label, dcfg in cfg.decoders.items()
        }
        self.m = cfg.sampling.shots_per_pattern
        self.stopping = cfg.stopping
        self.schedule = LoopSchedule(cfg.stopping, self.m, cfg.sampling.block_patterns)
        self.keep_obs = owner.save_shots
        self.seconds: dict[str, float] = {}
        self.activated = False  # by the scheduler
        self._reset_state()

    def _reset_state(self) -> None:
        self.ctx: PointContext | None = None  # set once its decoders are prepared
        self.kinds: dict[str, DecoderKind] = {}
        self.shot_limits: dict[str, float] = {}  # MILP labels -> watchdog limit per shot
        self.status: dict[str, str | None] = dict.fromkeys(self.labels)  # None = active
        self.errors: dict[str, str] = {}  # label -> why the decoder failed
        self.stats = {label: DecoderStats(m=self.m) for label in self.labels}
        self.pairs = {pair_key(a, b): PairStats() for a, b in pairs_of(self.labels)}
        self.loops_done = 0
        self.loop_shots: list[int] = []
        self.failed: str | None = None
        self.finished = False
        self.elapsed_base = 0.0
        self.active_since: float | None = None
        self.sample_seconds = 0.0
        self.cost_s = dict.fromkeys(self.labels, 0.0)
        self.cost_n = dict.fromkeys(self.labels, 0)
        self.sample_cost = (0.0, 0)  # (seconds, patterns) of the blocks workers sampled
        self.retry: collections.deque[_Job] = collections.deque()
        self.inflight = 0
        self._start_loop(0)

    def reset(self) -> None:
        """Forget all data (``point_reset``): the point starts again at loop 0."""
        build = self.seconds.get("build")
        self.seconds = {} if build is None else {"build": build}
        self._reset_state()

    # -- loops ---------------------------------------------------------------------------------

    def _start_loop(self, k: int) -> None:
        plan = self.schedule.plan(k)
        if plan is None:  # unreachable: decide() stops decoders before max_shots runs out
            raise RuntimeError(f"no room for loop {k} of point {self.key}")
        self.loop = k
        self.plan: LoopPlan = plan
        self.active = tuple(label for label in self.labels if self.status[label] is None)
        sizes = plan.block_sizes()
        self.blocks: list[BlockAssembly | None] = [
            BlockAssembly(k, b, plan.block_start(b), n, self.m, self.active, self.keep_obs)
            for b, n in enumerate(sizes)
        ]
        self.pending = {label: [[(0, n)] for n in sizes] for label in self.active}
        self.first_pending = dict.fromkeys(self.active, 0)  # no pending range before this block
        self.remaining = dict.fromkeys(self.active, plan.patterns)  # not yet dispatched
        self.loop_stats = {label: DecoderStats(m=self.m) for label in self.active}
        self.loop_pairs = {pair_key(a, b): PairStats() for a, b in pairs_of(self.active)}
        self.blocks_done = 0
        self.retry.clear()

    @property
    def loop_complete(self) -> bool:
        return not self.finished and self.blocks_done == self.plan.num_blocks

    @property
    def runnable(self) -> bool:
        return not self.finished and self.failed is None

    def elapsed(self, now: float) -> float:
        since = self.active_since
        return self.elapsed_base + (now - since if since is not None else 0.0)

    def stop_clock(self, now: float) -> None:
        self.elapsed_base = self.elapsed(now)
        self.active_since = None

    def finish_loop(self, decisions: Mapping[str, str] | None, now: float) -> dict[str, str]:
        """Merge the complete loop into the totals and apply (or take) the stopping decisions."""
        if not self.loop_complete:
            raise RuntimeError(f"loop {self.loop} of point {self.key} is not complete")
        for label in self.active:
            self.stats[label] = self.stats[label].merge(self.loop_stats[label])
        for key, pair in self.loop_pairs.items():
            self.pairs[key] = self.pairs[key].merge(pair)
        self.loops_done += 1
        self.loop_shots.append(self.plan.shots)
        if decisions is None:
            elapsed = self.elapsed(now)
            taken: dict[str, str] = {}
            for label in self.active:
                s = self.stats[label]
                status = decide(s.errors, self.loops_done, s.shots, elapsed, self.stopping, self.m)
                if status is not None:
                    taken[label] = status
            decisions = taken
        for label, status in decisions.items():
            if label not in self.active:
                raise LedgerError(f"point {self.key}: decoder {label!r} was not active")
            self.status[label] = status
        if all(self.status[label] is not None for label in self.labels):
            self.finished = True
        elif self.schedule.plan(self.loop + 1) is None:
            for label in self.labels:
                self.status[label] = self.status[label] or "max_shots"
            self.finished = True
        else:
            self._start_loop(self.loop + 1)
        return dict(decisions)

    def fail_decoder(self, label: str, error: str) -> list[BlockAssembly]:
        """Stop decoder ``label`` for good (its preparation failed).

        Its data of complete loops stay; its part of the current loop is dropped, so the loop's
        blocks no longer wait for it. Returns the blocks that became complete.
        """
        self.status[label] = "failed"
        self.errors[label] = error
        if label not in self.active:
            return []
        self.active = tuple(lab for lab in self.active if lab != label)
        for table in (self.pending, self.first_pending, self.remaining, self.loop_stats):
            table.pop(label, None)
        self.loop_pairs = {
            pair_key(a, b): self.loop_pairs[pair_key(a, b)] for a, b in pairs_of(self.active)
        }
        done: list[BlockAssembly] = []
        for b, block in enumerate(self.blocks):
            if block is None or label not in block.missing:
                continue
            block.drop(label)
            if block.complete:
                block.accumulate(self.loop_stats, self.loop_pairs)
                self.blocks[b] = None
                self.blocks_done += 1
                done.append(block)
        return done

    # -- data ----------------------------------------------------------------------------------

    def apply(self, data: TaskData, *, replay: bool) -> BlockAssembly | None:
        """Store a completed task; returns its block when that became complete."""
        if not 0 <= data.block < len(self.blocks):
            raise LedgerError(f"point {self.key} loop {data.loop}: no block {data.block}")
        block = self.blocks[data.block]
        if block is None:
            return None  # duplicate of a finished block
        if replay:
            for label in data.decoders:
                if label in self.pending:
                    taken = _remove_range(self.pending[label][data.block], data.lo, data.hi)
                    self.remaining[label] -= taken
        if not block.add(data):
            return None
        self.sample_seconds += data.sample_seconds
        if not block.complete:
            return None
        block.accumulate(self.loop_stats, self.loop_pairs)
        self.blocks[data.block] = None
        self.blocks_done += 1
        return block

    def learn(self, job: _Job, result: TaskResult) -> None:
        for label, r in result.decoders.items():
            self.cost_s[label] += r.seconds
            self.cost_n[label] += job.hi - job.lo
        if result.sample_seconds > 0.0:
            seconds, patterns = self.sample_cost
            self.sample_cost = (seconds + result.sample_seconds, patterns + job.n_block)

    def learn_data(self, data: TaskData) -> None:
        """Costs of a replayed task (the ledger records each decoder's seconds)."""
        for label, d in data.decoders.items():
            if label in self.cost_s:
                self.cost_s[label] += d.seconds
                self.cost_n[label] += data.hi - data.lo

    def cost(self, label: str) -> float | None:
        """Measured decode seconds per pattern (None while unknown)."""
        n = self.cost_n[label]
        return self.cost_s[label] / n if n else None

    def block_sample_seconds(self) -> float:
        """Measured time to sample one full block (0 while unknown)."""
        seconds, patterns = self.sample_cost
        return seconds / patterns * self.plan.block_patterns if patterns else 0.0

    def expected_seconds(self, job: _Job) -> float:
        costs = [self.cost(label) for label in job.labels]
        return sum((c or 0.0) for c in costs) * (job.hi - job.lo)

    def estimate(self, calib: Calibration) -> float:
        """Estimated remaining core-seconds (:mod:`atomloss.sim.estimate`)."""
        if not self.runnable:
            return 0.0
        config, d, m = self.owner.index, self.point.d, self.m
        loop_end = self.plan.shots_before + self.plan.shots
        costs: dict[str, float] = {}
        remaining: dict[str, int] = {}
        for label in self.active:
            own = self.cost(label)
            costs[label] = (
                own / m
                if own is not None
                else calib.shot_seconds(config, label, self.kind_keys[label], d)
            )
            s, ls = self.stats[label], self.loop_stats[label]
            prior = calib.prior_ler(config, label, d, self.point.p)
            ler = ler_estimate(s.errors + ls.errors, s.shots + ls.shots, prior)
            total = max(expected_shots(ler, self.stopping, m), loop_end)
            dispatched = s.shots + (self.plan.patterns - self.remaining[label]) * m
            remaining[label] = max(total - dispatched, 0)
        seconds, patterns = self.sample_cost
        sample = seconds / (patterns * m) if patterns else calib.sample_seconds(config, d)
        return remaining_work(costs, remaining, sample)

    # -- dispatch ------------------------------------------------------------------------------

    def has_work(self) -> bool:
        if not self.runnable or self.ctx is None:
            return False
        return bool(self.retry) or any(self.remaining[label] for label in self.active)

    def take(
        self, held: Iterable[tuple[int, int, int]], workers: int, opts: EngineOptions
    ) -> _Job | None:
        """Next task of this point for a worker holding blocks ``held``, or None.

        Matching decoders come first and share their tasks (they decode the same ranges); each
        MILP decoder gets its own. Either way a task is the next pattern range of a block, sized
        by :meth:`_task_patterns`.
        """
        if not self.runnable or self.ctx is None:
            return None
        if self.retry:
            return self.retry.popleft()
        mine = [b for (pid, loop, b) in held if pid == self.pid and loop == self.loop]
        matching = [
            lab for lab in self.active if self.kinds[lab] == "matching" and self.remaining[lab]
        ]
        if matching:
            b = self._pick_block(matching, mine)
            first = next(self.pending[lab][b][0] for lab in matching if self.pending[lab][b])
            labels = tuple(
                lab for lab in matching if self.pending[lab][b] and self.pending[lab][b][0] == first
            )
        else:
            milp = [lab for lab in self.active if self.kinds[lab] == "milp" and self.remaining[lab]]
            if not milp:
                return None
            labels = (max(milp, key=self._pending_work),)
            b = self._pick_block(labels, mine)
            first = self.pending[labels[0]][b][0]
        lo, hi = first
        stop = min(hi, lo + self._task_patterns(labels, workers, opts))
        for lab in labels:
            if stop == hi:
                self.pending[lab][b].pop(0)
            else:
                self.pending[lab][b][0] = (stop, hi)
            self.remaining[lab] -= stop - lo
        return self._job(b, lo, stop, labels)

    def _job(self, b: int, lo: int, hi: int, labels: tuple[str, ...]) -> _Job:
        return _Job(self.pid, self.loop, b, self.plan.block_size(b), lo, hi, labels)

    def _pick_block(self, labels: Sequence[str], mine: Sequence[int]) -> int:
        for b in reversed(mine):  # most recently sampled first
            if any(self.pending[lab][b] for lab in labels):
                return b
        return min(self._first_pending(lab) for lab in labels)

    def _first_pending(self, label: str) -> int:
        """First block with a pending range of ``label`` (pending ranges only ever shrink)."""
        ranges, b = self.pending[label], self.first_pending[label]
        while b < len(ranges) and not ranges[b]:
            b += 1
        self.first_pending[label] = b
        return b

    def _pending_work(self, label: str) -> float:
        c = self.cost(label)
        return math.inf if c is None else c * self.remaining[label]

    def _task_patterns(self, labels: Sequence[str], workers: int, opts: EngineOptions) -> int:
        """Guided task size of ``labels`` (decoded together): ~chunk_seconds, at most 1/(2 W) of
        the loop's remaining work, at least ``min_task_seconds`` and ten times the block's
        sampling time (a worker that does not hold the block samples all of it; with
        ``max_sample_share`` 0.1), all bounded below by one pattern. While a cost is unknown:
        ``initial_shots`` (MILP) or ``initial_matching_shots``."""
        costs = [self.cost(label) for label in labels]
        if any(c is None for c in costs):
            milp = self.kinds[labels[0]] == "milp"
            shots = opts.initial_shots if milp else opts.initial_matching_shots
            return max(1, shots // self.m)
        c = sum(c for c in costs if c is not None)
        remaining = max(self.remaining[label] for label in labels)
        if c <= 0.0:
            return remaining
        guided = remaining * c / (2 * workers)
        floor = max(opts.min_task_seconds, self.block_sample_seconds() / opts.max_sample_share)
        target = min(self.owner.chunk_seconds, max(floor, guided))
        return max(1, int(target / c))

    def summary(self) -> str:
        parts = []
        for label in self.labels:
            s = self.stats[label]
            if s.shots:
                parts.append(f"{label} {s.errors}/{s.shots} = {s.ler:.3g}")
        return ", ".join(parts)

    def result_status(self) -> str:
        if self.failed is not None:
            return "failed"
        if not self.finished:
            return "running"
        return combine_status(s for s in self.status.values() if s is not None)

    def to_result(self, now: float) -> PointResult:
        seconds = dict(self.seconds)
        seconds["sample"] = self.sample_seconds
        for label in self.labels:
            seconds[f"decode_{label}"] = self.stats[label].decode_seconds
        seconds["wall"] = self.elapsed(now)
        extra: dict[str, Any] = {
            "decoder_status": {label: self.status[label] or "running" for label in self.labels},
        }
        if self.kinds:
            extra["decoder_kind"] = dict(self.kinds)
        if self.errors:
            extra["decoder_errors"] = dict(self.errors)
        if self.failed is not None:
            extra["error"] = self.failed
        return PointResult(
            d=self.point.d,
            p=self.point.p,
            p_index=self.point.p_index,
            rounds=self.bundle.rounds,
            status=self.result_status(),
            circuit=dict(self.circuit),
            loops=self.loops_done,
            loop_shots=list(self.loop_shots),
            seconds=seconds,
            decoders={label: dataclasses.replace(s) for label, s in self.stats.items()},
            paired={key: dataclasses.replace(p) for key, p in self.pairs.items()},
            extra=extra,
        )


# ------------------------------------------------------------------------------------------------
# Preparation
# ------------------------------------------------------------------------------------------------


class _PrepPool:
    """``map_fn`` of decoder preparation: ``imap`` of a temporary fork pool made on first use."""

    def __init__(self, processes: int) -> None:
        self.processes = processes
        self._pool: Any = None

    def __call__(self, fn: Callable[[Any], Any], items: Iterable[Any]) -> Iterator[Any]:
        if self.processes <= 1:
            return map(fn, items)
        if self._pool is None:
            log.info("starting %d processes for decoder preparation", self.processes)
            self._pool = multiprocessing.get_context("fork").Pool(
                self.processes, initializer=init_helper, initargs=(os.getpid(),)
            )
        return self._pool.imap(fn, items)

    def close(self, *, terminate: bool = False) -> None:
        pool, self._pool = self._pool, None
        if pool is not None:
            if terminate:
                pool.terminate()
            else:
                pool.close()
            pool.join()  # joins the pool's handler threads too: none may survive into the fork


@dataclass(slots=True)
class _Outcome:
    """Preparation of one decoder: the prepared decoder or the error text."""

    prepared: PreparedLike | None
    error: str | None
    seconds: float


def _prepare_labels(
    preparer: Preparer,
    bundle: CircuitBundle,
    decoders: Sequence[tuple[str, DecoderConfig]],
    map_fn: MapFn,
) -> dict[str, _Outcome]:
    out: dict[str, _Outcome] = {}
    for label, dcfg in decoders:
        t = time.perf_counter()
        try:
            prepared = preparer(label, bundle, dcfg, map_fn=map_fn)
        except Exception as exc:
            error = f"prepare: {exc!r}\n{traceback.format_exc()}"
            out[label] = _Outcome(None, error, time.perf_counter() - t)
        else:
            out[label] = _Outcome(prepared, None, time.perf_counter() - t)
    return out


# Points prepared by the parallel helpers: set before the helpers fork, read by them.
_PARALLEL_PREP: list[tuple[Preparer, CircuitBundle, tuple[tuple[str, DecoderConfig], ...]]] = []


def _prepare_in_helper(index: int) -> tuple[int, dict[str, tuple[bytes | None, str | None, float]]]:
    """Helper process: prepare every decoder of one point; prepared decoders return pickled."""
    preparer, bundle, decoders = _PARALLEL_PREP[index]
    out: dict[str, tuple[bytes | None, str | None, float]] = {}
    for label, outcome in _prepare_labels(preparer, bundle, decoders, map).items():
        payload, error = None, outcome.error
        if outcome.prepared is not None:
            try:
                payload = pickle.dumps(outcome.prepared, protocol=pickle.HIGHEST_PROTOCOL)
            except Exception as exc:
                error = f"prepare: prepared decoder is not picklable: {exc!r}"
        out[label] = (payload, error, outcome.seconds)
    release = getattr(preparer, "release", None)
    if callable(release):
        release()
    return index, out


def _prepare_parallel(
    items: Sequence[tuple[_ConfigRun, _PointRun]], preparer: Preparer, processes: int
) -> None:
    """Prepare whole points in ``processes`` forked helpers (largest distance first)."""
    global _PARALLEL_PREP
    _PARALLEL_PREP = [
        (preparer, run.bundle, tuple((lab, config.cfg.decoders[lab]) for lab in run.active))
        for config, run in items
    ]
    order = sorted(range(len(items)), key=lambda i: (-items[i][1].point.d, i))
    processes = max(1, min(processes, len(items)))
    log.info("preparing %d points in %d processes", len(items), processes)
    pool = multiprocessing.get_context("fork").Pool(
        processes, initializer=init_helper, initargs=(os.getpid(),)
    )
    ok = False
    try:
        for index, raw in pool.imap_unordered(_prepare_in_helper, order):
            config, run = items[index]
            outcomes = {
                label: _Outcome(None if payload is None else pickle.loads(payload), error, seconds)
                for label, (payload, error, seconds) in raw.items()
            }
            config.set_prepared(run, outcomes)
        ok = True
    finally:
        _PARALLEL_PREP = []
        if ok:
            pool.close()
        else:
            pool.terminate()
        pool.join()  # no handler thread may survive into the worker forks


def _prepare_all(configs: Sequence[_ConfigRun], workers: int, options: EngineOptions) -> None:
    """Prepare every selected, unfinished point of every config (before any worker forks)."""
    registry: RegistryPreparer | None = None
    groups: dict[int, tuple[Preparer, list[tuple[_ConfigRun, _PointRun]]]] = {}
    for config in configs:
        preparer = config.preparer
        if preparer is None:
            registry = registry or RegistryPreparer()
            preparer = registry
        items = groups.setdefault(id(preparer), (preparer, []))[1]
        items.extend((config, run) for run in config.runs if run.key in config.selected)
    prep_pool = _PrepPool(workers)
    ok = False
    try:
        for preparer, items in groups.values():
            items = [(config, run) for config, run in items if run.runnable and run.active]
            parallel = getattr(preparer, "parallel_points", False)
            if parallel and workers > 1 and len(items) >= options.parallel_prepare_points:
                _prepare_parallel(items, preparer, workers)
            else:
                for config, run in items:
                    decoders = [(lab, config.cfg.decoders[lab]) for lab in run.active]
                    config.set_prepared(
                        run, _prepare_labels(preparer, run.bundle, decoders, prep_pool)
                    )
            release = getattr(preparer, "release", None)
            if callable(release):
                release()  # the problems are not needed after preparation
        ok = True
    finally:
        prep_pool.close(terminate=not ok)  # no thread may survive into the worker forks
    for config in configs:
        config.flush(time.monotonic())


# ------------------------------------------------------------------------------------------------
# Configs
# ------------------------------------------------------------------------------------------------


class _ConfigRun:
    """One config of a run: its point states, ledger, result file and per-shot output."""

    def __init__(
        self,
        cfg: Config,
        *,
        index: int,
        out: Path | None,
        ledger: Ledger | None,
        prov: dict[str, Any],
        options: EngineOptions,
        retry_failed: bool = False,
        preparer: Preparer | None = None,
    ) -> None:
        self.cfg = cfg
        self.index = index  # position among the configs of the run
        self.out = out
        self.ledger = ledger
        self.provenance = prov
        self.options = options
        self.retry_failed = retry_failed
        self.preparer = preparer
        self.m = cfg.sampling.shots_per_pattern
        self.save_shots = cfg.runtime.save_shots and out is not None
        self.shots_dir = shots_dir(out) if out is not None else None
        self.chunk_seconds = cfg.runtime.chunk_seconds
        self.chash = config_hash(cfg)
        self.phash = physics_hash(cfg)
        self.runs: list[_PointRun] = []
        self.by_key: dict[tuple[int, int], _PointRun] = {}
        self.selected: set[tuple[int, int]] = set()
        self._records: list[dict[str, Any]] = []
        self._touched: dict[int, _PointRun] = {}  # points with new complete blocks
        self._dirty = False
        self._warned_obs = False

    @property
    def name(self) -> str:
        return str(self.out) if self.out is not None else (self.cfg.meta.name or "<config>")

    # -- setup ---------------------------------------------------------------------------------

    def load(
        self, selected: Sequence[Point], records: Sequence[Mapping[str, Any]], pids: Iterator[int]
    ) -> None:
        """Create the point states (selected points and points with ledger data) and replay."""
        from atomloss.circuits import build_circuit

        in_ledger: set[tuple[int, int]] = set()
        for rec in records:
            pt = rec.get("pt")
            if isinstance(pt, list) and len(pt) == 2:
                in_ledger.add((int(pt[0]), int(pt[1])))
        wanted = {(pt.d, pt.p_index) for pt in selected} | in_ledger
        known = {(pt.d, pt.p_index) for pt in self.cfg.points()}
        if in_ledger - known:
            raise LedgerError(f"ledger has points {sorted(in_ledger - known)} not in the config")
        self.selected = {(pt.d, pt.p_index) for pt in selected}
        spec = self.cfg.circuit_spec()
        for pt in self.cfg.points():
            if (pt.d, pt.p_index) not in wanted:
                continue
            t = time.perf_counter()
            bundle = build_circuit(spec, pt.d, pt.noise)
            run = _PointRun(next(pids), pt, bundle, self)
            run.seconds["build"] = time.perf_counter() - t
            self.runs.append(run)
            self.by_key[run.key] = run
        self._replay(records)
        if self.retry_failed:
            self._retry()
        self.flush(time.monotonic())

    def _replay(self, records: Sequence[Mapping[str, Any]]) -> None:
        tasks = 0
        where = self.ledger.path if self.ledger is not None else "<ledger>"
        for i, rec in enumerate(records, start=2):
            t = rec.get("t")
            try:
                if t == "task":
                    tasks += self._replay_task(rec)
                elif t == "loop_done":
                    run = self._run_of(rec)
                    if int(rec["loop"]) != run.loop or not run.loop_complete:
                        raise LedgerError(f"loop_done of incomplete loop {rec['loop']}")
                    run.finish_loop(dict(rec["stop"]), time.monotonic())
                    run.elapsed_base = float(rec.get("elapsed", run.elapsed_base))
                elif t == "point_done":
                    if not self._run_of(rec).finished:
                        raise LedgerError("point_done of an unfinished point")
                elif t == "point_failed":
                    run = self._run_of(rec)
                    if not run.finished:
                        run.failed = str(rec.get("error", "failed"))
                elif t == "point_retry":
                    self._run_of(rec).failed = None
                elif t == "point_reset":
                    self._run_of(rec).reset()
                elif t == "decoder_failed":
                    run = self._run_of(rec)
                    label = str(rec["label"])
                    if label not in run.labels or int(rec["loop"]) != run.loop:
                        raise LedgerError(f"decoder_failed of {label!r} in loop {rec['loop']}")
                    for block in run.fail_decoder(label, str(rec.get("error", "failed"))):
                        self.block_done(run, block, replay=True)
                    self.touch(run)
                else:
                    log.warning("%s:%d: ignoring unknown record type %r", where, i, t)
            except LedgerError as exc:
                raise LedgerError(f"{where}:{i}: {exc}") from None
            except (KeyError, TypeError, ValueError) as exc:
                raise LedgerError(f"{where}:{i}: malformed {t} record: {exc}") from None
        if tasks:
            log.info("resumed %d completed tasks from %s", tasks, where)

    def _run_of(self, rec: Mapping[str, Any]) -> _PointRun:
        d, p_index = rec["pt"]
        run = self.by_key.get((int(d), int(p_index)))
        if run is None:
            raise LedgerError(f"unknown point {rec['pt']}")
        return run

    def _replay_task(self, rec: Mapping[str, Any]) -> int:
        run = self._run_of(rec)
        loop = int(rec["loop"])
        if run.finished or loop < run.loop:
            return 0  # a late duplicate
        if loop > run.loop:
            raise LedgerError(f"task of loop {loop} before loop {run.loop} was done")
        data = task_data_from_record(rec, self.m)
        if any(label not in run.active for label in data.decoders):
            raise LedgerError(f"task decoders {sorted(data.decoders)} not active in loop {loop}")
        run.learn_data(data)
        block = run.apply(data, replay=True)
        if block is not None:
            self.block_done(run, block, replay=True)
            self.touch(run)
        return 1

    def _retry(self) -> None:
        """``retry_failed``: resume failed points, redo points with a failed decoder."""
        for run in self.runs:
            if run.key not in self.selected:
                continue
            if run.failed is not None:
                run.failed = None
                self.record({"t": "point_retry", "pt": list(run.key)})
                self._dirty = True
                log.info("point d=%d p=%g: retrying the failed point", run.point.d, run.point.p)
            failed = [label for label, s in run.status.items() if s == "failed"]
            if failed:
                run.reset()
                self.record({"t": "point_reset", "pt": list(run.key)})
                log.info(
                    "point d=%d p=%g: redoing the point (failed decoders %s)",
                    run.point.d,
                    run.point.p,
                    ", ".join(failed),
                )
                self._dirty = True

    def set_prepared(self, run: _PointRun, outcomes: Mapping[str, _Outcome]) -> None:
        """Install the prepared decoders of a point (decoder failures are recorded)."""
        decoders: dict[str, PreparedLike] = {}
        obs_index: dict[str, int] = {}
        failures: dict[str, str] = {}
        total = 0.0
        for label in run.active:
            outcome = outcomes[label]
            run.seconds[f"prepare_{label}"] = outcome.seconds
            total += outcome.seconds
            prepared = outcome.prepared
            if prepared is None:
                failures[label] = outcome.error or "prepare: failed"
                continue
            kind = prepared.kind
            if kind not in ("milp", "matching"):
                failures[label] = f"prepare: decoder {label!r} has unknown kind {kind!r}"
                continue
            dcfg = self.cfg.decoders[label]
            decoders[label] = prepared
            obs_index[label] = run.bundle.observable_index(dcfg.observable)
            run.kinds[label] = kind
            if kind == "milp":
                limit = (
                    dcfg.effective_hard_timeout
                    if isinstance(dcfg, MilpParams)
                    else self.options.task_timeout
                )
                run.shot_limits[label] = limit + self.options.hard_timeout_grace
        run.seconds["prepare"] = total
        pt = run.point
        if failures and not decoders:
            self.fail_point(run, "\n".join(failures.values()))
            return
        for label, error in failures.items():
            self.fail_decoder(run, label, error)
        sampling = self.cfg.sampling
        syndromes = self.shots_dir if self.cfg.runtime.save_syndromes else None
        # The true loss patterns do not change the sampled bits (the sampler only copies them).
        true_patterns = any(getattr(p, "needs_loss_patterns", False) for p in decoders.values())
        run.ctx = PointContext(
            pid=run.pid,
            d=pt.d,
            p=pt.p,
            p_index=pt.p_index,
            bundle=run.bundle,
            seed=sampling.seed,
            m=self.m,
            patterns=sampling.patterns,
            herald_flip=pt.noise.herald_flip,
            pauli_free=self.cfg.ablation.pauli_free_sampling,
            decoders=decoders,
            obs_index=obs_index,
            kinds=dict(run.kinds),
            syndromes=syndromes,
            loss_patterns=true_patterns,
        )
        log.info(
            "point d=%d p=%g: prepared %s in %.2f s",
            pt.d,
            pt.p,
            ", ".join(f"{lab} ({run.kinds[lab]})" for lab in decoders),
            total,
        )

    @property
    def scheduled(self) -> list[_PointRun]:
        """Points with prepared decoders that still have work."""
        return [run for run in self.runs if run.runnable and run.ctx is not None]

    # -- results -------------------------------------------------------------------------------

    def result(self) -> ResultFile:
        now = time.monotonic()
        points = [run.to_result(now) for run in self.runs]
        provenance.touch(self.provenance)
        return ResultFile(
            config=self.cfg.to_dict(),
            config_hash=self.chash,
            physics_hash=self.phash,
            rng_layout=RNG_LAYOUT,
            provenance=dict(self.provenance),
            status=combine_status(pt.status for pt in points),
            points=points,
        )

    def write(self) -> ResultFile:
        result = self.result()
        if self.out is not None:
            result.save(self.out)
        self._dirty = False
        return result

    def block_done(self, run: _PointRun, block: BlockAssembly, *, replay: bool) -> None:
        """A block became complete: write its per-shot file when requested."""
        if not self.save_shots or self.shots_dir is None:
            return
        path = shots_file(self.shots_dir, run.point.d, run.point.p_index, block.loop, block.block)
        if replay and path.exists():
            return
        if not block.has_obs:
            if not self._warned_obs:
                log.warning(
                    "no per-shot data for blocks recorded without save_shots, e.g. %s", path
                )
                self._warned_obs = True
            return
        obs_index = {
            lab: run.bundle.observable_index(self.cfg.decoders[lab].observable)
            for lab in block.labels
        }
        write_block_shots(path, block, obs_index)

    def record(self, record: dict[str, Any]) -> None:
        """Buffer a ledger record. All records go through this one ordered buffer, so the ledger
        on disk is always a prefix of the in-memory history (whatever the flush timing)."""
        self._records.append(record)

    def touch(self, run: _PointRun) -> None:
        """``run`` got a complete block: its loop may be complete (see :meth:`advance`)."""
        self._touched[run.pid] = run

    def advance(self, now: float) -> None:
        """Close every complete loop (stopping decisions) of the touched points."""
        if not self._touched:
            return
        touched, self._touched = self._touched, {}
        for run in touched.values():
            self._advance(run, now)

    def flush(self, now: float) -> None:
        """Close complete loops, append the buffered records (one fsync), rewrite the result."""
        self.advance(now)
        if self._records:
            records, self._records = self._records, []
            if self.ledger is not None:
                self.ledger.append_many(records)
        if self._dirty:
            self.write()

    def close(self) -> None:
        if self.ledger is not None:
            self.ledger.close()

    def _advance(self, run: _PointRun, now: float) -> None:
        """Finish complete loops (stopping decisions) and record finished points."""
        while run.runnable and run.loop_complete:
            loop = run.loop
            decisions = run.finish_loop(None, now)
            if run.finished:
                run.stop_clock(now)
            self.record(
                {
                    "t": "loop_done",
                    "pt": list(run.key),
                    "loop": loop,
                    "stop": decisions,
                    "elapsed": run.elapsed(now),
                }
            )
            self._dirty = True
            stopped = ", ".join(f"{lab}: {s}" for lab, s in decisions.items())
            log.info(
                "point d=%d p=%g: loop %d done (%s)%s",
                run.point.d,
                run.point.p,
                loop,
                run.summary(),
                f"; stopped {stopped}" if stopped else "",
            )
            if run.finished:
                status = run.result_status()
                self.record({"t": "point_done", "pt": list(run.key), "status": status})
                log.info("point d=%d p=%g: %s", run.point.d, run.point.p, status)

    def fail_point(self, run: _PointRun, error: str) -> None:
        run.failed = error
        run.retry.clear()
        run.stop_clock(time.monotonic())
        self.record({"t": "point_failed", "pt": list(run.key), "error": error})
        self._dirty = True
        log.error("point d=%d p=%g failed: %s", run.point.d, run.point.p, error.splitlines()[0])

    def fail_decoder(self, run: _PointRun, label: str, error: str) -> None:
        loop = run.loop
        for block in run.fail_decoder(label, error):
            self.block_done(run, block, replay=False)
            self.touch(run)
        self.record(
            {
                "t": "decoder_failed",
                "pt": list(run.key),
                "loop": loop,
                "label": label,
                "error": error,
            }
        )
        self._dirty = True
        log.error(
            "point d=%d p=%g: decoder %s failed (the others continue): %s",
            run.point.d,
            run.point.p,
            label,
            error.splitlines()[0],
        )


# ------------------------------------------------------------------------------------------------
# Scheduler
# ------------------------------------------------------------------------------------------------


class _Scheduler:
    """Runs the prepared points of one or more configs on one pool of forked workers."""

    def __init__(self, configs: Sequence[_ConfigRun], workers: int, options: EngineOptions) -> None:
        self.configs = list(configs)
        self.workers = workers
        self.options = options
        self.runs: dict[int, _PointRun] = {}
        self.calib = Calibration()
        self.active: list[_PointRun] = []
        self._waiting: list[_PointRun] = []  # ascending by estimate (pop from the end)
        self._waiting_cfg: dict[int, list[_PointRun]] = {}
        self._waiting_count = 0
        self._estimates: dict[int, float] = {}
        self._refreshed = -math.inf
        self._activations = 0
        self._rr = -1  # round-robin cursor over config indices
        self._busy_cfg: collections.Counter[int] = collections.Counter()
        self._fair_inflight = 0
        self._order: list[_PointRun] = []
        self._order_time = -math.inf
        self._order_dirty = True
        self._seq = itertools.count(1)
        self._interrupts = 0
        self._first_signal = 0.0
        self._pool: WorkerPool | None = None
        self._stats = {"tasks": 0, "retries": 0, "hard_timeout_kills": 0, "crashes": 0}
        self._shots_decoded = 0
        self._t0 = time.monotonic()
        self._last_progress = (self._t0, 0.0, 0.0, 0)
        self._last_watchdog = 0.0
        self._last_flush = self._t0
        self._spawn_failed = False

    @property
    def interrupted(self) -> bool:
        return self._interrupts > 0

    def run(self) -> None:
        """Schedule until every point is finished or failed, or until interrupted."""
        for config in self.configs:
            for run in config.scheduled:
                self.runs[run.pid] = run
                self._seed_calibration(run)
        if not self.runs:
            return
        self._waiting = list(self.runs.values())
        self._waiting_count = len(self._waiting)
        contexts = {pid: run.ctx for pid, run in self.runs.items() if run.ctx is not None}
        wopts = WorkerOptions(
            points=self.options.worker_points,
            blocks=self.options.worker_blocks,
            log_level=logging.getLogger("atomloss").getEffectiveLevel(),
        )
        pool = self._pool = WorkerPool(self.workers, contexts, wopts)
        log.info(
            "running %d points of %d configs with up to %d workers (%d points active at a time)",
            len(self.runs),
            sum(1 for config in self.configs if config.scheduled),
            self.workers,
            self.options.max_active_points,
        )
        previous = self._install_signals()
        deadline: float | None = None
        try:
            while True:
                now = time.monotonic()
                if self._interrupts >= 2:
                    log.warning("second interrupt: killing the workers")
                    pool.kill_all()
                    break
                if self._interrupts == 1:
                    if deadline is None:
                        deadline = now + self.options.interrupt_grace
                        log.warning(
                            "interrupted: waiting up to %.0f s for %d running tasks "
                            "(interrupt again to abort)",
                            self.options.interrupt_grace,
                            len(pool.busy()),
                        )
                    if not pool.busy() or now >= deadline:
                        break
                else:
                    self._prune_active()
                    if not self.active and not self._waiting_count:
                        break
                    self._dispatch(now)
                    if not pool.busy():
                        self._stalled()
                        continue
                messages, deaths = pool.wait(self.options.poll_seconds)
                now = time.monotonic()
                for handle, msg in messages:
                    self._on_message(handle, msg, now)
                for handle in deaths:
                    self._on_death(handle, now)
                for config in self.configs:
                    config.advance(now)  # start next loops right away; the ledger can wait
                if now - self._last_flush >= self.options.flush_seconds:
                    self._flush(now)
                self._watchdog(now)
                self._progress(now)
        finally:
            try:
                pool.shutdown(self.options.shutdown_timeout)
                now = time.monotonic()
                stats = self._engine_stats(now)
                for config in self.configs:
                    config.provenance["engine"] = stats
                self._flush(now)
            finally:
                self._restore_signals(previous)  # only now: an interrupt must not tear the flush

    def _flush(self, now: float) -> None:
        self._last_flush = now
        for config in self.configs:
            config.flush(now)

    def _stalled(self) -> None:
        for run in self.runs.values():
            if run.runnable:
                run.owner.fail_point(run, "internal error: no work left for an unfinished point")
        self._prune_active()
        self._waiting_count = 0
        self._flush(time.monotonic())

    # -- point selection -----------------------------------------------------------------------

    def _seed_calibration(self, run: _PointRun) -> None:
        """Share the costs and rates a resumed point brought from its ledger."""
        config, d = run.owner.index, run.point.d
        for label in run.labels:
            n = run.cost_n[label]
            if n:
                kind = run.kind_keys[label]
                self.calib.add_cost(config, label, kind, d, run.cost_s[label], n * run.m)
            self._update_rate(run, label)

    def _update_rate(self, run: _PointRun, label: str) -> None:
        s = run.stats[label]
        ls = run.loop_stats.get(label)
        errors, shots = s.errors + (ls.errors if ls else 0), s.shots + (ls.shots if ls else 0)
        self.calib.set_rate(run.owner.index, label, run.point.d, run.point.p, errors, shots)

    def _prune_active(self) -> None:
        if any(not run.runnable for run in self.active):
            self.active = [run for run in self.active if run.runnable]
            self._order_dirty = True

    def _refresh_waiting(self, now: float) -> None:
        """Re-estimate the waiting points (at most every ``estimate_seconds``)."""
        if now - self._refreshed < self.options.estimate_seconds:
            return
        self._refreshed = now
        waiting = [run for run in self._waiting if not run.activated]
        for run in waiting:
            self._estimates[run.pid] = run.estimate(self.calib)
        # Ascending: pop() gives the largest estimate; ties go to the earlier config and point.
        waiting.sort(key=lambda r: (self._estimates[r.pid], -r.owner.index, -r.pid))
        self._waiting = waiting
        self._waiting_cfg = {}
        for run in waiting:
            self._waiting_cfg.setdefault(run.owner.index, []).append(run)

    @staticmethod
    def _pop(runs: list[_PointRun] | None) -> _PointRun | None:
        while runs:
            run = runs.pop()
            if not run.activated:
                return run
        return None

    def _pick_waiting(self, now: float) -> _PointRun | None:
        """Next point to activate: LPT, every ``1/fair_share``-th pick round robin over configs."""
        self._refresh_waiting(now)
        self._activations += 1
        share = self.options.fair_share
        every = round(1.0 / share) if share > 0.0 and len(self.configs) > 1 else 0
        if every and self._activations % every == 0:
            n = len(self.configs)
            for step in range(1, n + 1):
                index = (self._rr + step) % n
                run = self._pop(self._waiting_cfg.get(index))
                if run is not None:
                    self._rr = index
                    return run
        return self._pop(self._waiting)

    def _activate(self, now: float, *, overflow: bool = False) -> bool:
        """Activate waiting points up to ``max_active_points`` (``overflow``: one more)."""
        activated = False
        while self._waiting_count and (
            overflow or len(self.active) < self.options.max_active_points
        ):
            run = self._pick_waiting(now)
            if run is None:
                self._waiting_count = 0
                break
            run.activated = True
            self._waiting_count -= 1
            self.active.append(run)
            activated, overflow = True, False
        if activated:
            self._order_dirty = True
        return activated

    def _priority_order(self, now: float) -> list[_PointRun]:
        """Active points, largest estimated remaining work first (refreshed every poll)."""
        if self._order_dirty or now - self._order_time >= self.options.poll_seconds:
            estimates = {run.pid: run.estimate(self.calib) for run in self.active}
            self._order = sorted(self.active, key=lambda r: -estimates[r.pid])
            self._estimates.update(estimates)
            self._order_time = now
            self._order_dirty = False
        return self._order

    # -- dispatch ------------------------------------------------------------------------------

    def _next_job(self, handle: WorkerHandle | None, now: float) -> _Job | None:
        held = list(handle.blocks) if handle is not None else []
        for attempt in range(2):
            order = self._priority_order(now)
            fair_cap = int(self.options.fair_share * self.workers) if len(self.configs) > 1 else 0
            if self._fair_inflight < fair_cap:
                for run in order:
                    if self._busy_cfg[run.owner.index] == 0:
                        job = run.take(held, self.workers, self.options)
                        if job is not None:
                            job.fair = True
                            return job
            job = self._affine_job(handle, order, held)
            if job is not None:
                return job
            for run in order:
                job = run.take(held, self.workers, self.options)
                if job is not None:
                    job.fair = False
                    return job
            if attempt or not self._activate(now, overflow=True):  # rather than idle
                return None
        return None

    def _affine_job(
        self, handle: WorkerHandle | None, order: Sequence[_PointRun], held: list[Any]
    ) -> _Job | None:
        """A task of a point the worker holds, if its estimate is close to the top one's."""
        if handle is None or not handle.points or self.options.affinity <= 0.0:
            return None
        top = next((run for run in order if run.has_work()), None)
        if top is None:
            return None
        bar = self.options.affinity * self._estimates.get(top.pid, 0.0)
        for pid in reversed(handle.points):  # most recently used first
            run = self.runs.get(pid)
            if run is None or run is top or not run.activated or not run.has_work():
                continue
            if self._estimates.get(pid, 0.0) >= bar:
                job = run.take(held, self.workers, self.options)
                if job is not None:
                    job.fair = False
                    return job
        return None

    def _dispatch(self, now: float) -> None:
        pool = self._pool
        assert pool is not None
        self._activate(now)
        for handle in pool.idle():
            job = self._next_job(handle, now)
            if job is None:
                return
            self._assign(handle, job)
        while pool.has_free_slot() and not self._spawn_failed:
            job = self._next_job(None, now)
            if job is None:
                return
            try:
                handle = pool.spawn()
            except OSError as exc:  # e.g. EAGAIN / ENOMEM: carry on with the workers we have
                if not pool.live():
                    raise
                log.warning(
                    "cannot fork more workers (%s); continuing with %d", exc, len(pool.live())
                )
                self._spawn_failed = True
                self.runs[job.pid].retry.appendleft(job)
                return
            self._assign(handle, job)

    def _assign(self, handle: WorkerHandle, job: _Job) -> None:
        assert self._pool is not None
        run = self.runs[job.pid]
        task = job.task(next(self._seq), run.keep_obs)
        now = time.monotonic()
        handle.task, handle.job, handle.busy_since = task, job, now
        self._account(job, 1)
        if run.active_since is None:
            run.active_since = now
        handle.points[job.pid] = None
        handle.points.move_to_end(job.pid)
        while len(handle.points) > self.options.worker_points:
            handle.points.popitem(last=False)
        key = (job.pid, job.loop, job.block)
        handle.blocks[key] = None
        handle.blocks.move_to_end(key)
        while len(handle.blocks) > self.options.worker_blocks:
            handle.blocks.popitem(last=False)
        self._pool.send(handle, task)  # a dead worker is noticed through its sentinel

    def _release(self, handle: WorkerHandle, now: float) -> _Job | None:
        job = handle.job
        if handle.task is not None:
            handle.busy += now - handle.busy_since
        handle.task = handle.job = None
        if job is not None:
            self._account(job, -1)
        return job

    def _account(self, job: _Job, delta: int) -> None:
        """In-flight counts per point and config, and of fairness picks."""
        run = self.runs[job.pid]
        run.inflight += delta
        self._busy_cfg[run.owner.index] += delta
        if job.fair:
            self._fair_inflight += delta

    # -- results -------------------------------------------------------------------------------

    def _on_message(self, handle: WorkerHandle, msg: Any, now: float) -> None:
        kind = msg[0] if isinstance(msg, tuple) and msg else None
        if kind == "log":
            record = logging.makeLogRecord(msg[1])
            logger = logging.getLogger(record.name)
            if logger.isEnabledFor(record.levelno):
                logger.handle(record)
        elif kind == "done":
            result: TaskResult = msg[1]
            if handle.task is None or result.seq != handle.task.seq:
                return
            job = self._release(handle, now)
            assert job is not None
            self._completed(handle, job, result)
        elif kind == "error":
            if handle.task is None or msg[1] != handle.task.seq:
                return
            job = self._release(handle, now)
            assert job is not None
            self._stats["crashes"] += 1
            self._job_failed(job, f"worker {handle.slot}: {msg[2]}")
        else:
            log.warning("worker %d sent an unknown message %r", handle.slot, kind)

    def _completed(self, handle: WorkerHandle, job: _Job, result: TaskResult) -> None:
        run = self.runs[job.pid]
        if not run.runnable or job.loop != run.loop:
            return
        if set(result.decoders) != set(job.labels):
            self._job_failed(
                job, f"worker {handle.slot} returned decoders {sorted(result.decoders)}"
            )
            return
        num_obs = run.bundle.num_observables
        data = task_data_from_result(result, job.loop, job.block, job.lo, job.hi, run.m, num_obs)
        run.owner.record(task_record(run.key, run.point.p, data, worker=handle.slot))
        run.learn(job, result)
        config, d = run.owner.index, run.point.d
        shots = (job.hi - job.lo) * run.m
        for label, r in result.decoders.items():
            self.calib.add_cost(config, label, run.kind_keys[label], d, r.seconds, shots)
        if result.sample_seconds > 0.0:
            self.calib.add_sample(config, d, result.sample_seconds, job.n_block * run.m)
        self._stats["tasks"] += 1
        self._shots_decoded += shots
        block = run.apply(data, replay=False)
        if block is not None:
            run.owner.block_done(run, block, replay=False)
            run.owner.touch(run)
            for label in block.labels:
                self._update_rate(run, label)

    def _job_failed(self, job: _Job, error: str) -> None:
        run = self.runs[job.pid]
        if not run.runnable or job.loop != run.loop:
            return
        job.attempts += 1
        job.errors.append(error)
        if job.attempts >= self.options.max_attempts:
            run.owner.fail_point(run, f"task failed {job.attempts} times; last error:\n{error}")
            self._order_dirty = True
            return
        self._stats["retries"] += 1
        last = error.strip().splitlines()[-1] if error.strip() else error
        log.warning(
            "point d=%d p=%g: task (loop %d block %d patterns [%d, %d)) failed (attempt %d): %s",
            run.point.d,
            run.point.p,
            job.loop,
            job.block,
            job.lo,
            job.hi,
            job.attempts,
            last,
        )
        run.retry.append(job)

    def _on_death(self, handle: WorkerHandle, now: float) -> None:
        assert self._pool is not None
        reason = handle.kill
        job = self._release(handle, now)
        code = self._pool.retire(handle, now)
        if job is None:
            if reason is None and self._interrupts == 0:
                log.warning("worker %d exited unexpectedly (exit code %s)", handle.slot, code)
            return
        run = self.runs[job.pid]
        if reason is not None and reason.label is not None:  # a MILP shot over its limit
            marks = job.hard_timeout.setdefault(reason.label, [])
            if reason.pos not in marks and job.kills <= (job.hi - job.lo) * run.m:
                marks.append(reason.pos)
                job.kills += 1
                self._stats["hard_timeout_kills"] += 1
                log.warning(
                    "point d=%d p=%g: %s shot %d of task (loop %d block %d patterns [%d, %d)) "
                    "ran %.3g s > %.3g s: killed worker %d, redoing the task with a hard timeout",
                    run.point.d,
                    run.point.p,
                    reason.label,
                    reason.pos,
                    job.loop,
                    job.block,
                    job.lo,
                    job.hi,
                    reason.elapsed,
                    reason.limit,
                    handle.slot,
                )
                if run.runnable and job.loop == run.loop:
                    run.retry.appendleft(job)
                return
        self._stats["crashes"] += 1
        if reason is not None:
            error = f"worker {handle.slot} killed by the watchdog after {reason.elapsed:.3g} s"
        else:
            error = f"worker {handle.slot} died (exit code {code})"
        self._job_failed(job, error)

    # -- watchdog and progress -----------------------------------------------------------------

    def _watchdog(self, now: float) -> None:
        if now - self._last_watchdog < self.options.poll_seconds:
            return
        self._last_watchdog = now
        pool = self._pool
        assert pool is not None
        for handle in pool.busy():
            task, job = handle.task, handle.job
            if task is None or job is None or handle.kill is not None:
                continue
            run = self.runs[job.pid]
            expected = run.expected_seconds(job)
            limit = max(self.options.task_timeout, self.options.task_timeout_factor * expected)
            beat = pool.heartbeats.read(handle.slot)
            late = overdue(
                beat, task.seq, task.labels, run.shot_limits, limit, handle.busy_since, now
            )
            if late is not None:
                log.warning(
                    "watchdog: worker %d (pid %s) over its limit (%.3g s > %.3g s%s): SIGKILL",
                    handle.slot,
                    handle.pid,
                    late.elapsed,
                    late.limit,
                    f", {late.label} shot {late.pos}" if late.shot_timeout else "",
                )
                pool.kill(handle, late)

    def _progress(self, now: float) -> None:
        last_t, last_busy, last_alive, last_shots = self._last_progress
        if now - last_t < self.options.progress_seconds:
            return
        pool = self._pool
        assert pool is not None
        busy, alive = pool.busy_seconds(now), pool.alive_seconds(now)
        util = (busy - last_busy) / max(alive - last_alive, 1e-9)
        rate = (self._shots_decoded - last_shots) / (now - last_t)
        self._last_progress = (now, busy, alive, self._shots_decoded)
        runs = list(self.runs.values())
        done = sum(1 for run in runs if not run.runnable)
        work = sum(run.estimate(self.calib) for run in self.active)
        work += sum(self._estimates.get(run.pid, 0.0) for run in self._waiting if not run.activated)
        eta = ""
        if work > 0:
            eta = f", eta ~{_duration(work / (self.workers * max(util, 0.05)))} (estimate)"
        log.info(
            "progress: %d/%d points done, %d active, %d waiting; %d/%d configs done | %d workers, "
            "util %.0f%% | %.3g shots/s%s",
            done,
            len(runs),
            len(self.active),
            self._waiting_count,
            sum(1 for config in self.configs if not config.scheduled),
            len(self.configs),
            len(pool.live()),
            100 * util,
            rate,
            eta,
        )

    def _engine_stats(self, now: float) -> dict[str, Any]:
        pool = self._pool
        busy = pool.busy_seconds(now) if pool is not None else 0.0
        alive = pool.alive_seconds(now) if pool is not None else 0.0
        return {
            **self._stats,
            "workers": self.workers,
            "workers_spawned": pool.spawned if pool is not None else 0,
            "busy_seconds": busy,
            "worker_seconds": alive,
            "utilisation": busy / alive if alive > 0 else None,
            "wall_seconds": now - self._t0,
            "configs": len(self.configs),
            "points": len(self.runs),
            "max_active_points": self.options.max_active_points,
        }

    # -- signals -------------------------------------------------------------------------------

    def _on_signal(self, signum: int, frame: FrameType | None) -> None:
        now = time.monotonic()
        if self._interrupts == 1 and now - self._first_signal < self.options.interrupt_debounce:
            return  # one Ctrl-C delivered twice: `uv run` forwards the terminal's SIGINT
        if not self._interrupts:
            self._first_signal = now
        self._interrupts += 1
        if self._interrupts >= 2 and self._pool is not None:
            for handle in self._pool.live():  # right away; the main loop reaps them
                pid = handle.pid
                if pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)

    def _install_signals(self) -> dict[int, Any]:
        previous: dict[int, Any] = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(ValueError):  # not the main thread
                previous[sig] = signal.signal(sig, self._on_signal)
        return previous

    def _restore_signals(self, previous: Mapping[int, Any]) -> None:
        for sig, handler in previous.items():
            with contextlib.suppress(ValueError, TypeError):
                signal.signal(sig, handler)


def _holds_data(result: Path) -> bool:
    """Whether ``result`` exists and is not a result file without a single decoded shot."""
    if not result.exists():
        return False
    try:
        old = load_result(result)
    except Exception:
        return True  # unreadable: keep it
    return any(s.shots for pt in old.points for s in pt.decoders.values())


def _refuse_other_layout(result: Path) -> None:
    """Raise :class:`LayoutMismatch` if ``result`` is a result file of another sample layout."""
    try:
        old = load_result(result)
    except Exception:
        return  # missing or unreadable: a new run keeps an unreadable file as .bak
    if old.rng_layout != RNG_LAYOUT:
        raise LayoutMismatch(
            f"{result} has another sample layout (rng_layout {old.rng_layout}; runs write "
            f"{RNG_LAYOUT}), which a run cannot continue: write the run to another results root "
            "(--results-root DIR) or use --force to move the file aside as .bak"
        )


def _move_aside(path: Path) -> None:
    """Rename ``path`` to ``<name>.bak``, replacing an older backup."""
    backup = path.with_name(path.name + ".bak")
    if backup.is_dir():
        shutil.rmtree(backup)
    elif backup.exists():
        backup.unlink()
    path.rename(backup)
    log.warning("starting afresh: moved %s of an earlier run to %s", path.name, backup.name)


def _duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    minutes, s = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{s:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"


def _raise_open_files_limit(needed: int) -> None:
    """Raise the soft ``RLIMIT_NOFILE`` towards the hard limit when ``needed`` descriptors (one
    ledger per config, two pipes and a sentinel per worker) would not fit."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft == resource.RLIM_INFINITY or needed <= soft:
        return
    target = needed if hard == resource.RLIM_INFINITY else min(needed, hard)
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    if target < needed:
        log.warning("open-file limit %d may be too low for %d descriptors", target, needed)


# ------------------------------------------------------------------------------------------------
# Entry points
# ------------------------------------------------------------------------------------------------


def _selection(job: RunJob) -> tuple[Point, ...]:
    """The job's points; raises ``ConfigError`` for configs the engine cannot run."""
    cfg = job.cfg
    all_points = cfg.points()
    selected = all_points if job.points is None else tuple(job.points)
    unknown = [pt for pt in selected if pt not in all_points]
    if unknown:
        raise ConfigError(f"points {unknown} are not points of this config", ("sweep",))
    try:
        LoopSchedule(cfg.stopping, cfg.sampling.shots_per_pattern, cfg.sampling.block_patterns)
    except ValueError as exc:
        raise ConfigError(str(exc), ("stopping", "max_shots")) from None
    if job.out is None and (cfg.runtime.save_shots or cfg.runtime.save_syndromes):
        raise ValueError("an in-memory run (out=None) cannot save per-shot data")
    return selected


def _open_config(
    index: int,
    job: RunJob,
    selected: Sequence[Point],
    prov: dict[str, Any],
    options: EngineOptions,
    pids: Iterator[int],
) -> _ConfigRun:
    cfg = job.cfg
    if job.config_path is not None:
        prov["config_path"] = str(job.config_path)
    chash = config_hash(cfg)
    fresh = job.force or not job.resume
    ledger: Ledger | None = None
    records: list[dict[str, Any]] = []
    out = Path(job.out) if job.out is not None else None
    if out is not None:
        if not job.force:
            _refuse_other_layout(out)
        ledger = Ledger.open(
            ledger_path(out),
            config_hash=chash,
            physics_hash=physics_hash(cfg),
            resume=not fresh,
            rng_layout=RNG_LAYOUT,
        )
        records = ledger.records
    try:
        if out is not None:
            if not records:  # a new run: keep what an earlier one (or a lost ledger) left
                if _holds_data(out):
                    _move_aside(out)
                if any(shots_dir(out).glob("*")):
                    _move_aside(shots_dir(out))
            if not fresh and out.exists():
                with contextlib.suppress(Exception):
                    old = load_result(out)
                    if old.config_hash == chash and "created" in old.provenance:
                        prov["created"] = old.provenance["created"]
        config = _ConfigRun(
            cfg,
            index=index,
            out=out,
            ledger=ledger,
            prov=prov,
            options=options,
            retry_failed=job.retry_failed,
            preparer=job.preparer,
        )
        config.load(selected, records, pids)
        if ledger is not None:
            ledger.records = []  # replayed; a long ledger's records need not stay in memory
        config.write()
    except BaseException:
        if ledger is not None:
            ledger.close()
        raise
    return config


def run_configs(
    jobs: Iterable[RunJob],
    *,
    workers: int,
    command: str | Sequence[str] | None = None,
    options: EngineOptions | None = None,
) -> list[ResultFile]:
    """Run (or resume) the points of several configs on one pool of ``workers`` processes.

    Each job gets its own ledger and result file exactly as :func:`run_config` would give it; all
    configs are opened, replayed and prepared before the first worker forks, then their points
    share the pool (see the module docstring for the point selection). Returns the final results
    in job order. Raises ``ConfigError`` for configs the engine cannot run, ``LedgerError`` /
    ``LedgerLocked`` for ledger problems (nothing has run then) and :class:`RunInterrupted` after
    a SIGINT/SIGTERM.
    """
    options = options or EngineOptions()
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    jobs = list(jobs)
    selections = [_selection(job) for job in jobs]
    _raise_open_files_limit(len(jobs) + 4 * workers + 64)
    base = collect_provenance(workers=workers, command=command)
    configs: list[_ConfigRun] = []
    pids = itertools.count()
    try:
        for index, (job, selected) in enumerate(zip(jobs, selections, strict=True)):
            configs.append(_open_config(index, job, selected, copy.deepcopy(base), options, pids))
        _prepare_all(configs, workers, options)
        scheduler = _Scheduler(configs, workers, options)
        scheduler.run()
        results = [config.write() for config in configs]
        for config, result in zip(configs, results, strict=True):
            if config.out is not None:
                log.info("wrote %s (%s)", config.out, result.status)
        if scheduler.interrupted and any(run.runnable for c in configs for run in c.runs):
            raise RunInterrupted(results[0] if len(results) == 1 else None, results)
        return results
    finally:
        for config in configs:
            config.close()


def run_config(
    cfg: Config,
    *,
    config_path: Path | None,
    out: Path,
    workers: int,
    resume: bool = True,
    force: bool = False,
    retry_failed: bool = False,
    points: Sequence[Point] | None = None,
    command: str | Sequence[str] | None = None,
    preparer: Preparer | None = None,
    options: EngineOptions | None = None,
) -> ResultFile:
    """Run (or resume) the points of ``cfg`` and write the result file ``out``.

    ``points`` restricts the run to a subset of ``cfg.points()`` (points with ledger data are still
    reported). ``resume`` replays the ledger ``.<stem>.ledger.jsonl`` next to ``out`` (a ledger of
    another config raises ``LedgerMismatch``); ``resume=False`` or ``force=True`` start fresh and
    keep the old ledger as ``.bak``. A run that starts a new ledger also keeps an existing result
    file and per-shot directory as ``.bak``. Failed points and decoders stay failed on resume
    unless ``retry_failed``. ``preparer`` replaces the default :class:`RegistryPreparer`.

    Returns the final result. Raises ``ConfigError`` for configs the engine cannot run,
    ``LedgerError`` / ``LedgerLocked`` for ledger problems, :class:`LayoutMismatch` when ``out`` is
    a result of another sample layout (``rng_layout``) and ``force`` is not set, and
    :class:`RunInterrupted` after a SIGINT/SIGTERM (ledger and result file stay consistent; rerun
    to resume).
    """
    job = RunJob(
        cfg=cfg,
        out=Path(out),
        config_path=config_path,
        points=points,
        resume=resume,
        force=force,
        retry_failed=retry_failed,
        preparer=preparer,
    )
    return run_configs([job], workers=workers, command=command, options=options)[0]


def calibrate(
    jobs: Iterable[RunJob],
    *,
    shots: int,
    workers: int,
    options: EngineOptions | None = None,
) -> list[ResultFile]:
    """Decode ``shots`` shots of every selected point of every job in memory (one loop, every
    decoder; no ledger, no result file) and return the results: the input of
    :func:`atomloss.sim.estimate.estimate_config` (``atomloss batch --estimate``)."""
    calibration: list[RunJob] = []
    for job in jobs:
        cfg = job.cfg
        runtime = dataclasses.replace(cfg.runtime, save_shots=False, save_syndromes=False)
        stopping = calibration_stopping(shots, cfg.sampling.shots_per_pattern)
        cfg = dataclasses.replace(cfg, stopping=stopping, runtime=runtime)
        calibration.append(RunJob(cfg=cfg, out=None, points=job.points, preparer=job.preparer))
    return run_configs(calibration, workers=workers, options=options)
