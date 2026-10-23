"""Fake decoders for engine tests, and a runner that drives ``atomloss run`` with them.

A fake "decodes" a shot by reading the true observable (it is a fake) and flipping it when a
pseudo-random number derived from the shot's detection events and heralds is below ``q``. The
prediction is a pure function of the shot data, so engine results can be compared exactly with an
oracle that samples the same blocks (:func:`expected_points`) however tasks were split.

Behaviours: per-shot ``sleep`` (seconds, uniform in [lo, hi] from the shot hash), ``hang`` (a
fraction of shots that sleep forever and ignore every deadline), ``crash`` (``raise``, ``exit`` or
``segv`` on a fraction ``crash_p`` of shots). ``at`` restricts hangs and crashes to sweep indices.
``kind="milp"`` fakes call ``on_shot`` and honour ``hard_timeout`` (prediction 0, HARD_TIMEOUT).
``trace`` names a file to which every decode call appends ``<time> <shots>`` (start order tests).
``sigint`` mimics Gurobi, which catches SIGINT during a solve even when the process ignores it: a
SIGINT while the fake decodes raises ``KeyboardInterrupt``.

Runner (used by subprocess tests)::

    python tests/integration/fakes.py LABEL=KIND[,key=value...] ... [opt.NAME=VALUE ...] \\
        -- run CONFIG [atomloss run options]

e.g. ``mle=milp,q=0.1,sleep=0.01:0.02 naive=matching opt.hard_timeout_grace=0.2 -- run c.toml``.
"""

from __future__ import annotations

import ctypes
import dataclasses
import faulthandler
import logging
import os
import signal
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from atomloss.circuits import build_circuit
from atomloss.circuits.bundle import CircuitBundle
from atomloss.config import Config, DecoderConfig, Point, load_config
from atomloss.config.enums import PatternType
from atomloss.loss import LossSampler, ShotBatch, draw_patterns
from atomloss.results import DecoderStats, PairStats, pair_key
from atomloss.sim.plan import LoopSchedule, decide
from atomloss.sim.seeds import block_seed, pattern_generator
from atomloss.sim.tasks import HARD_TIMEOUT

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)


def _splitmix(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))


def _uniform(h: np.ndarray) -> np.ndarray:
    return (h >> np.uint64(11)).astype(np.float64) * 2.0**-53


def _indices(batch: ShotBatch, shots: slice | np.ndarray | None) -> np.ndarray:
    all_shots = np.arange(batch.num_shots, dtype=np.int64)
    return all_shots if shots is None else all_shots[shots]


@dataclass(frozen=True)
class FakePrepared:
    """A prepared fake decoder (see the module docstring)."""

    kind: Literal["milp", "matching"] = "matching"
    q: float = 0.05
    salt: int = 0
    obs_index: int = 0
    sleep: tuple[float, float] = (0.0, 0.0)
    hang: float = 0.0
    crash: str = ""
    crash_p: float = 1.0
    log: bool = False  # log a warning per decode call (from the worker)
    sigint: bool = False  # SIGINT during decode raises KeyboardInterrupt (like Gurobi)
    trace: str = ""  # append "<time> <shots>" per decode call to this file

    def hashes(self, batch: ShotBatch, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(uint64 hash per selected shot, bool: shot has any event or herald)."""
        det = batch.det_bool()[idx]
        her = batch.herald_bool()[idx]
        rng = np.random.default_rng(1000 + self.salt)
        w_det = rng.integers(1, 2**63, size=det.shape[1], dtype=np.uint64)
        w_her = rng.integers(1, 2**63, size=her.shape[1], dtype=np.uint64)
        with np.errstate(over="ignore"):
            h = (det * w_det).sum(axis=1, dtype=np.uint64) + (her * w_her).sum(
                axis=1, dtype=np.uint64
            )
        any_event = det.any(axis=1) | her.any(axis=1)
        return _splitmix(h ^ np.uint64(self.salt)), any_event

    def predict(
        self, batch: ShotBatch, idx: np.ndarray, hard_timeout: Sequence[int] = ()
    ) -> tuple[np.ndarray, np.ndarray]:
        """(pred, status) for the selected shots; also the oracle of the tests."""
        h, any_event = self.hashes(batch, idx)
        obs = batch.obs_bool()[idx, self.obs_index]
        pred = obs ^ (any_event & (_uniform(h) < self.q))
        status = np.zeros(len(idx), dtype=np.uint8)
        hanging = self.hang_mask(h)
        if self.kind == "milp":
            hard = np.zeros(len(idx), dtype=np.bool_)
            hard[list(hard_timeout)] = True
            hard |= hanging  # a hanging shot always ends up as a hard timeout
            pred = np.where(hard, False, pred)
            status[hard] = HARD_TIMEOUT
        return pred, status

    def hang_mask(self, h: np.ndarray) -> np.ndarray:
        return _uniform(_splitmix(h ^ np.uint64(0xABCDEF))) < self.hang

    def open(self) -> FakeSession:
        return FakeSession(self)


@dataclass
class FakeResult:
    pred: np.ndarray
    status: np.ndarray
    seconds: float
    objective: np.ndarray | None = None


@dataclass
class FakeSession:
    prepared: FakePrepared
    closed: bool = False

    def decode(
        self,
        batch: ShotBatch,
        shots: slice | np.ndarray | None = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> FakeResult:
        t0 = time.perf_counter()
        fake = self.prepared
        idx = _indices(batch, shots)
        if fake.log:
            logging.getLogger("tests.fakes").warning("fake decodes %d shots", len(idx))
        if fake.trace:
            with open(fake.trace, "a") as f:
                f.write(f"{time.time():.6f} {len(idx)}\n")
        pred, status = fake.predict(batch, idx, hard_timeout)
        h, _ = fake.hashes(batch, idx)
        lo, hi = fake.sleep
        cost = lo + (hi - lo) * _uniform(_splitmix(h ^ np.uint64(0x5EED)))
        crashing = _uniform(_splitmix(h ^ np.uint64(0xC0FFEE))) < fake.crash_p
        hanging = fake.hang_mask(h)
        skip = set(hard_timeout)
        per_shot = fake.kind == "milp" or hi > 0 or fake.hang > 0 or fake.crash
        previous = signal.signal(signal.SIGINT, _interrupted) if fake.sigint else None
        try:
            for k in range(len(idx) if per_shot else 0):
                if on_shot is not None and fake.kind == "milp":
                    on_shot(k)
                if k in skip:
                    continue
                if fake.crash and crashing[k]:
                    _crash(fake.crash)
                if hanging[k]:
                    time.sleep(1e6)  # ignores every deadline: only the watchdog ends this
                if cost[k] > 0:
                    time.sleep(float(cost[k]))
        finally:
            if fake.sigint:
                signal.signal(signal.SIGINT, previous)
        return FakeResult(pred, status, time.perf_counter() - t0)

    def close(self) -> None:
        self.closed = True


def _interrupted(signum: int, frame: object) -> None:
    raise KeyboardInterrupt("fake solve interrupted")


def _crash(mode: str) -> None:
    if mode == "raise":
        raise RuntimeError("fake decoder crashed")
    if mode == "exit":
        os._exit(7)
    if mode == "segv":
        faulthandler.disable()  # keep the test output clean
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE = 0: no slow core dump
        os.kill(os.getpid(), signal.SIGSEGV)
        time.sleep(10)
    raise ValueError(f"unknown crash mode {mode!r}")


@dataclass
class FakePreparer:
    """Engine ``preparer`` returning fakes per label; hangs/crashes only at ``at`` p indices."""

    cfg: Config
    fakes: Mapping[str, FakePrepared]
    at: Mapping[str, frozenset[int]] = field(default_factory=dict)
    calls: list[tuple[str, int, int]] = field(default_factory=list)

    def point_of(self, bundle: CircuitBundle) -> Point:
        for pt in self.cfg.points():
            if pt.d == bundle.d and pt.noise == bundle.noise:
                return pt
        raise LookupError("bundle matches no point of the config")

    def __call__(
        self, label: str, bundle: CircuitBundle, cfg: DecoderConfig, *, map_fn: Any
    ) -> FakePrepared:
        pt = self.point_of(bundle)
        self.calls.append((label, pt.d, pt.p_index))
        fake = dataclasses.replace(
            self.fakes[label], obs_index=bundle.observable_index(cfg.observable)
        )
        where = self.at.get(label)
        if where is not None and pt.p_index not in where:
            fake = dataclasses.replace(fake, hang=0.0, crash="")
        return fake


# ------------------------------------------------------------------------------------------------
# Configs
# ------------------------------------------------------------------------------------------------

NOISE = dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5) | dict.fromkeys(
    ("loss", "idle_loss", "herald_flip"), 0.25
)


def config_dict(**sections: Mapping[str, Any]) -> dict[str, Any]:
    """A small d=3 config with two points and decoders ``naive`` (matching) and ``mle`` (MILP);
    ``sections`` update the tables (``decoders`` replaces them)."""
    base: dict[str, Any] = {
        "schema": "atomloss/1",
        "code": {"variant": "ROTATED"},
        "noise": dict(NOISE),
        "sweep": {"distances": [3], "p": [0.005, 0.01]},
        "sampling": {"seed": 11, "block_patterns": 64},
        "stopping": {
            "min_errors": 25,
            "first_loop_shots": 300,
            "growth": 2.0,
            "max_loop_shots": 1000,
            "max_shots": 2600,
        },
        "decoders": {
            "naive": {"type": "naive_matching"},
            # A MILP type: Envelope-MLE would warn about its loss-pattern limit on ROTATED.
            "mle": {"type": "average_mle", "hard_timeout": 1.0},
        },
        "runtime": {"chunk_seconds": 0.05},
    }
    for name, table in sections.items():
        if name == "decoders" or not isinstance(base.get(name), dict):
            base[name] = dict(table)
        else:
            base[name] = {**base[name], **table}
    return base


def make_config(**sections: Mapping[str, Any]) -> Config:
    return load_config(config_dict(**sections))


DEFAULT_FAKES: Mapping[str, FakePrepared] = {
    "naive": FakePrepared("matching", q=0.02),
    "mle": FakePrepared("milp", q=0.012, salt=1),
}


# ------------------------------------------------------------------------------------------------
# Oracle
# ------------------------------------------------------------------------------------------------


@dataclass
class ExpectedPoint:
    loops: int
    loop_shots: list[int]
    decoders: dict[str, DecoderStats]
    paired: dict[str, PairStats]
    status: dict[str, str]


def expected_points(
    preparer: FakePreparer, points: Sequence[Point] | None = None
) -> dict[tuple[int, int], ExpectedPoint]:
    """Statistics of every point computed directly: whole blocks, sequential, no engine."""
    cfg = preparer.cfg
    out: dict[tuple[int, int], ExpectedPoint] = {}
    m = cfg.sampling.shots_per_pattern
    labels = list(cfg.decoders)
    oracle = dataclasses.replace(preparer, calls=[])
    for pt in cfg.points() if points is None else points:
        bundle = build_circuit(cfg.circuit_spec(), pt.d, pt.noise)
        sampler = LossSampler(
            bundle.circuit, pt.noise.herald_flip, pauli_free=cfg.ablation.pauli_free_sampling
        )
        local = {label: oracle(label, bundle, cfg.decoders[label], map_fn=map) for label in labels}
        schedule = LoopSchedule(cfg.stopping, m, cfg.sampling.block_patterns)
        stats = {label: DecoderStats(m=m) for label in labels}
        pairs: dict[str, PairStats] = {}
        status: dict[str, str] = {}
        loop_shots: list[int] = []
        k = 0
        while len(status) < len(labels):
            plan = schedule.plan(k)
            assert plan is not None
            active = [label for label in labels if label not in status]
            for b, n in enumerate(plan.block_sizes()):
                forced = None
                if cfg.sampling.patterns.type is not PatternType.BERNOULLI:
                    rng = pattern_generator(cfg.sampling.seed, pt.d, pt.p, k, b)
                    forced = draw_patterns(sampler, n, rng, cfg.sampling.patterns)
                seed = block_seed(cfg.sampling.seed, pt.d, pt.p, k, b)
                batch = sampler.sample(n, m, seed, forced=forced)
                idx = np.arange(batch.num_shots)
                fails = {}
                for label in active:
                    pred, st = local[label].predict(batch, idx)
                    fail = pred != batch.obs_bool()[:, local[label].obs_index]
                    fails[label] = fail
                    stats[label].add_chunk(batch.errors_per_pattern(fail), st, 0.0)
                for i, a in enumerate(active):
                    for bb in active[i + 1 :]:
                        pairs.setdefault(pair_key(a, bb), PairStats()).add_chunk(
                            fails[a], fails[bb], m
                        )
            loop_shots.append(plan.shots)
            for label in active:
                s = stats[label]
                verdict = decide(s.errors, k + 1, s.shots, 0.0, cfg.stopping, m)
                if verdict is not None:
                    status[label] = verdict
            k += 1
        for i, a in enumerate(labels):
            for bb in labels[i + 1 :]:
                pairs.setdefault(pair_key(a, bb), PairStats())
        out[(pt.d, pt.p_index)] = ExpectedPoint(k, loop_shots, stats, pairs, status)
    return out


# ------------------------------------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------------------------------------


def parse_spec(text: str) -> tuple[str, FakePrepared, frozenset[int] | None]:
    """``LABEL=KIND[,q=..][,sleep=LO:HI][,hang=..][,crash=MODE][,crash_p=..][,salt=..][,log=1]
    [,sigint=1][,at=I+J]``."""
    label, _, rest = text.partition("=")
    kind, *items = rest.split(",")
    fields: dict[str, Any] = {"kind": kind}
    at = None
    for item in items:
        key, _, value = item.partition("=")
        if key == "sleep":
            lo, _, hi = value.partition(":")
            fields["sleep"] = (float(lo), float(hi or lo))
        elif key in ("q", "hang", "crash_p"):
            fields[key] = float(value)
        elif key == "salt":
            fields[key] = int(value)
        elif key == "crash":
            fields[key] = value
        elif key in ("log", "sigint"):
            fields[key] = value == "1"
        elif key == "at":
            at = frozenset(int(v) for v in value.split("+"))
        else:
            raise ValueError(f"unknown fake option {key!r}")
    return label, FakePrepared(**fields), at


def main(argv: Sequence[str]) -> int:
    from atomloss.cli import build_parser
    from atomloss.cli.run import execute
    from atomloss.config import load_config
    from atomloss.sim.engine import EngineOptions

    argv = list(argv)
    split = argv.index("--")
    specs, cli = argv[:split], argv[split + 1 :]
    fakes: dict[str, FakePrepared] = {}
    at: dict[str, frozenset[int]] = {}
    opts: dict[str, Any] = {}
    for spec in specs:
        if spec.startswith("opt."):
            name, _, value = spec[4:].partition("=")
            opts[name] = type(getattr(EngineOptions(), name))(value)
            continue
        label, fake, where = parse_spec(spec)
        fakes[label] = fake
        if where is not None:
            at[label] = where
    args = build_parser().parse_args(cli)
    preparer = FakePreparer(load_config(Path(args.config)), fakes, at)
    return execute(args, preparer=preparer, options=EngineOptions(**opts))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
