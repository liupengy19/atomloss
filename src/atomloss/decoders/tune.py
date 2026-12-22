"""Envelope-Matching weight tuning: Nelder–Mead over (w_time, w_space) on fixed shots.

For every tuned point (d, p) of a config, one fixed set of shots is sampled (common random
numbers: every evaluation decodes the same shots, so the objective is a deterministic function
of the weights) and scipy's Nelder–Mead minimises the logical error rate of the config's
Envelope-Matching decoder over (w_time, w_space) (``NelderMead`` defaults): start (0.1, 0.5),
initial simplex (0.1, 0.5), (0.2, 0.5), (0.1, 0.6), bounds [0, 0.8]^2, adaptive parameters, at
most 100 evaluations. Each evaluation decodes the shots in ranges in a fork pool (at most
``MAX_WORKERS`` processes) that inherits the prepared decoder and the shots.

An optional **grid prescan** (``NelderMead.grid``, none by default) evaluates every grid point
(w_time, w_space) on the same shots after the start point; the best of them and the start point
(the first in evaluation order on ties) starts Nelder–Mead, with the initial simplex moved
along (``NelderMead.simplex_at``). ``maxfev`` counts the Nelder–Mead evaluations only.

A point without envelope edges (no loss channels, e.g. ``loss = idle_loss = 0``) is not
searched: the weights change nothing there, so the start point is evaluated once, with the note
``no loss: weights have no effect``, and the point gives no weights (a config without loss keeps
its empty ``weights`` table).

Shots follow the run's sample layout (``LossSampler`` per block of ``block_patterns`` patterns,
``shots_per_pattern`` replicas, pattern spec of ``[sampling.patterns]``) with block seeds
``block_seed(seed, d, p, TUNE_LOOP, b)``: a reserved loop index, so tuning never sees the samples
of a run (whose loops count from 0) and the tuned weights are not fitted to them.

The result per distance is the component-wise median of the best weights over the searched p
of that distance (tune a single p to use its weights); ``with_weights`` writes them into the
decoder's ``weights`` table.

**Values file** (:func:`values_document`, schema ``atomloss.tune/1``): the config path and
``config_hash``, the decoder label, the config's ``meta.tags``, the ``settings`` that determine
the tuning besides the config (shots per point, root seed, ``maxfev`` and the Nelder–Mead
``method``), the atomloss version, ``complete`` (the run that wrote it tuned every point it
selected), the weights per distance and every tuned point with its evaluation trace.
:func:`plan_values` decides what a new tuning does with an existing file: tuned points of the
same config, decoder and settings are reused (resume) or, outside the selection, kept; a
complete file that holds the selection is skipped; a file that is not a values file is never
overwritten.

**Weights table** (:func:`weights_table`, schema ``atomloss.weights/1``): the weights of many
complete values files in one TOML file that specs read with an optional per-distance lookup::

    schema = "atomloss.weights/1"
    keys = ["search", "variant", "composition"]       # the meta.tags that key the tables

    [near_threshold.swap."p0.5_l0.5"]                 # one tuned config
    config_hash = "sha256:..."
    d5 = { w_time = 0.09, w_space = 0.1, p = 0.035, shots = 20000, errors = 1234,
           start_errors = 1301, evaluations = 61 }        # one line in the file

``d<d>`` holds the weights of distance d and its searched point (``errors``: at the weights,
``start_errors``: at the start point, ``evaluations``: objective evaluations); a distance searched
at several p lists the point values in p order, and a distance without loss has no entry. Tables
are sorted by key, so equal values files give an equal table.
"""

from __future__ import annotations

import dataclasses
import logging
import multiprocessing
import time
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from scipy.optimize import minimize

from atomloss.config.decoders import EnvelopeMatchingConfig
from atomloss.config.enums import Envelope, PatternType
from atomloss.config.hashing import config_hash
from atomloss.config.loader import toml_key, toml_value

if TYPE_CHECKING:
    from atomloss.circuits import CircuitBundle
    from atomloss.config import Config, Point
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.envelope_matching import PreparedEnvelopeMatching
    from atomloss.decoders.marginal_matching import ReweightedMatchingSession
    from atomloss.loss.batch import ShotBatch

__all__ = [
    "DEFAULT_METHOD",
    "DEFAULT_SHOTS",
    "DEFAULT_STEP",
    "MAX_WORKERS",
    "NO_LOSS_NOTE",
    "TUNE_LOOP",
    "TUNE_SCHEMA",
    "WEIGHTS_SCHEMA",
    "Evaluation",
    "NelderMead",
    "Objective",
    "PointTuning",
    "TuneResult",
    "ValuesAction",
    "ValuesPlan",
    "dump_values",
    "plan_values",
    "read_output",
    "tune",
    "tune_point",
    "tune_settings",
    "tuning_batches",
    "values_document",
    "weights_table",
    "with_weights",
]

log = logging.getLogger(__name__)

TUNE_LOOP: Final = 0xFFFF_FFFF  # loop index of the tuning samples in the block-seed layout
MAX_WORKERS: Final = 32
DEFAULT_SHOTS: Final = 20_000
TUNE_SCHEMA: Final = "atomloss.tune/1"
WEIGHTS_SCHEMA: Final = "atomloss.weights/1"
NO_LOSS_NOTE: Final = "no loss: weights have no effect"
MIN_TASK_SHOTS: Final = 64  # smallest pool task (shots)
DEFAULT_STEP: Final = (0.1, 0.1)  # initial-simplex step (w_time, w_space) of NelderMead.around


@dataclass(frozen=True, slots=True)
class NelderMead:
    """Optimiser settings (defaults: the search described in the module docstring).

    ``grid``: the optional prescan, (w_time values, w_space values); every pair is a grid point.
    ``((), ())`` (the default): no prescan.
    """

    x0: tuple[float, float] = (0.1, 0.5)
    initial_simplex: tuple[tuple[float, float], ...] = ((0.1, 0.5), (0.2, 0.5), (0.1, 0.6))
    bounds: tuple[float, float] = (0.0, 0.8)
    maxfev: int = 100
    adaptive: bool = True
    grid: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())

    def __post_init__(self) -> None:
        lo, hi = self.bounds
        if not 0.0 <= lo < hi:
            raise ValueError(f"bounds must satisfy 0 <= lo < hi, got {self.bounds}")
        if len(self.x0) != 2 or not all(lo <= w <= hi for w in self.x0):
            raise ValueError(f"the start {self.x0} must lie within the bounds {self.bounds}")
        if len(self.initial_simplex) != 3 or any(len(v) != 2 for v in self.initial_simplex):
            raise ValueError("initial_simplex needs three (w_time, w_space) vertices")
        if self.maxfev < 1:
            raise ValueError(f"maxfev must be >= 1, got {self.maxfev}")
        if len(self.grid) != 2 or bool(self.grid[0]) != bool(self.grid[1]):
            raise ValueError("grid needs w_time values and w_space values (or neither)")
        if not all(lo <= w <= hi for w in (*self.grid[0], *self.grid[1])):
            raise ValueError(f"grid values must lie within the bounds {self.bounds}")

    @classmethod
    def around(
        cls,
        x0: tuple[float, float],
        step: tuple[float, float] = DEFAULT_STEP,
        **kw: Any,
    ) -> NelderMead:
        """Settings with the initial simplex x0, x0 + (step[0], 0), x0 + (0, step[1]); a step that
        leaves the bounds goes the other way. ``around(NelderMead().x0) == NelderMead()``."""
        if len(step) != 2 or not all(s > 0 for s in step):
            raise ValueError(f"the simplex step must be positive, got {step}")
        x = (float(x0[0]), float(x0[1]))
        offsets = ((0.0, 0.0), (float(step[0]), 0.0), (0.0, float(step[1])))
        simplex = _simplex(x, offsets, kw.get("bounds", cls().bounds))
        return cls(x0=x, initial_simplex=simplex, **kw)

    @property
    def grid_points(self) -> tuple[tuple[float, float], ...]:
        """The prescan points, w_time-major (empty without a grid)."""
        return tuple((float(t), float(s)) for t in self.grid[0] for s in self.grid[1])

    def simplex_at(self, start: tuple[float, float]) -> tuple[tuple[float, float], ...]:
        """The initial simplex of a search from ``start``: ``initial_simplex`` itself at ``x0``,
        else moved by ``start - x0`` (an offset that would leave the bounds is mirrored)."""
        x = (float(start[0]), float(start[1]))
        if x == (float(self.x0[0]), float(self.x0[1])):
            return self.initial_simplex
        offsets = tuple((v[0] - self.x0[0], v[1] - self.x0[1]) for v in self.initial_simplex)
        return _simplex(x, offsets, self.bounds)


def _simplex(
    start: tuple[float, float],
    offsets: Sequence[tuple[float, float]],
    bounds: tuple[float, float],
) -> tuple[tuple[float, float], ...]:
    """``start + offset`` per offset; a coordinate outside ``bounds`` takes ``start - offset``
    instead (clipped), so a start at a bound keeps a non-degenerate simplex."""
    lo, hi = bounds

    def coord(x: float, dx: float) -> float:
        y = x + dx
        return y if lo <= y <= hi else min(hi, max(lo, x - dx))

    return tuple((coord(start[0], dt), coord(start[1], ds)) for dt, ds in offsets)


DEFAULT_METHOD: Final = NelderMead()


@dataclass(frozen=True, slots=True)
class Evaluation:
    w_time: float
    w_space: float
    errors: int


@dataclass(frozen=True, slots=True)
class PointTuning:
    """Tuning of one point: the best weights and every evaluation (in order)."""

    d: int
    p: float
    p_index: int
    shots: int
    weights: tuple[float, float]  # best (w_time, w_space)
    errors: int  # errors at the best weights
    start_errors: int  # errors at the start point
    evaluations: tuple[Evaluation, ...]
    seconds: float
    note: str = ""  # NO_LOSS_NOTE when the point was not searched

    @property
    def ler(self) -> float:
        return self.errors / self.shots

    @property
    def start_ler(self) -> float:
        return self.start_errors / self.shots

    def to_dict(self) -> dict[str, Any]:
        """TOML-safe form; ``trace`` lists every evaluation as ``[w_time, w_space, errors]``."""
        out: dict[str, Any] = {
            "d": self.d,
            "p": self.p,
            "p_index": self.p_index,
            "shots": self.shots,
            "w_time": self.weights[0],
            "w_space": self.weights[1],
            "errors": self.errors,
            "start_errors": self.start_errors,
            "evaluations": len(self.evaluations),
            "seconds": round(self.seconds, 3),
        }
        if self.note:
            out["note"] = self.note
        out["trace"] = [[e.w_time, e.w_space, e.errors] for e in self.evaluations]
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PointTuning:
        """Inverse of :meth:`to_dict` (``seconds`` rounded). KeyError / TypeError / ValueError
        for a malformed table."""
        trace = tuple(Evaluation(float(t), float(s), int(e)) for t, s, e in raw["trace"])
        if len(trace) != raw["evaluations"]:
            raise ValueError(f"{raw['evaluations']} evaluations but a trace of {len(trace)}")
        return cls(
            d=int(raw["d"]),
            p=float(raw["p"]),
            p_index=int(raw["p_index"]),
            shots=int(raw["shots"]),
            weights=(float(raw["w_time"]), float(raw["w_space"])),
            errors=int(raw["errors"]),
            start_errors=int(raw["start_errors"]),
            evaluations=trace,
            seconds=float(raw["seconds"]),
            note=str(raw.get("note", "")),
        )


@dataclass(frozen=True, slots=True)
class TuneResult:
    label: str
    seed: int
    points: tuple[PointTuning, ...]
    shots: int = DEFAULT_SHOTS  # requested shots per point
    method: NelderMead = DEFAULT_METHOD

    def settings(self) -> dict[str, Any]:
        """See :func:`tune_settings`."""
        return tune_settings(self.shots, self.seed, self.method)

    def weights(self) -> dict[int, tuple[float, float]]:
        """Per distance: the component-wise median of the best weights over its searched points
        (a distance whose points have no loss, ``NO_LOSS_NOTE``, gets none)."""
        by_d: dict[int, list[tuple[float, float]]] = {}
        for pt in self.points:
            if pt.note != NO_LOSS_NOTE:
                by_d.setdefault(pt.d, []).append(pt.weights)
        return {
            d: (float(np.median([w[0] for w in ws])), float(np.median([w[1] for w in ws])))
            for d, ws in sorted(by_d.items())
        }


def tune_settings(shots: int, seed: int, method: NelderMead = DEFAULT_METHOD) -> dict[str, Any]:
    """What a tuning depends on besides the config (the values file's ``settings``; the decode
    workers change nothing): shots per point, root seed and the optimiser (``grid`` only when
    there is a prescan, so tunings without one keep their settings)."""
    settings: dict[str, Any] = {
        "x0": [float(x) for x in method.x0],
        "initial_simplex": [[float(x) for x in v] for v in method.initial_simplex],
        "bounds": [float(x) for x in method.bounds],
        "adaptive": method.adaptive,
    }
    if method.grid_points:
        settings["grid"] = [[float(x) for x in values] for values in method.grid]
    return {"shots": int(shots), "seed": int(seed), "maxfev": method.maxfev, "method": settings}


# --------------------------------------------------------------------------------------------
# Shots and objective
# --------------------------------------------------------------------------------------------


def tuning_batches(
    cfg: Config, point: Point, bundle: CircuitBundle, shots: int, seed: int
) -> list[ShotBatch]:
    """The tuning shots of ``point``: ``ceil(shots / m)`` patterns in blocks (module docstring)."""
    from atomloss.loss.patterns import draw_patterns
    from atomloss.loss.sampler import LossSampler
    from atomloss.sim.seeds import block_seed, pattern_generator

    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    sampling = cfg.sampling
    m, size = sampling.shots_per_pattern, sampling.block_patterns
    patterns = -(-shots // m)
    sampler = LossSampler(
        bundle.circuit, point.noise.herald_flip, pauli_free=cfg.ablation.pauli_free_sampling
    )
    batches = []
    for b in range(-(-patterns // size)):
        n = min(size, patterns - b * size)
        forced = None
        if sampling.patterns.type is not PatternType.BERNOULLI:
            rng = pattern_generator(seed, point.d, point.p, TUNE_LOOP, b)
            forced = draw_patterns(sampler, n, rng, sampling.patterns)
        batches.append(
            sampler.sample(n, m, block_seed(seed, point.d, point.p, TUNE_LOOP, b), forced=forced)
        )
    return batches


_Task = tuple[int, int, int, float, float]  # (block, lo, hi, w_time, w_space)


@dataclass(slots=True)
class _State:
    """What the decode workers inherit: the prepared decoder and the shots of one point."""

    prepared: PreparedEnvelopeMatching
    batches: list[ShotBatch]
    obs: list[np.ndarray]  # bool [shots] true flips of the decoder's observable, per block
    _key: tuple[float, float] | None = field(default=None, init=False)
    _session: ReweightedMatchingSession | None = field(default=None, init=False)

    def errors(self, task: _Task) -> int:
        """Errors of the shots ``[lo, hi)`` of one block at the given weights."""
        block, lo, hi, w_time, w_space = task
        if self._session is None or self._key != (w_time, w_space):
            self._key = (w_time, w_space)
            self._session = self.prepared.with_weights(w_time, w_space).open()
        result = self._session.decode(self.batches[block], slice(lo, hi))
        return int(np.count_nonzero(result.pred != self.obs[block][lo:hi]))


_STATE: _State | None = None  # set in the parent right before forking the decode pool


def _task_errors(task: _Task) -> int:
    """Pool task: see ``_State.errors``."""
    if _STATE is None:
        raise RuntimeError("tuning state missing in the worker")
    return _STATE.errors(task)


def _shot_ranges(batches: Sequence[ShotBatch], workers: int) -> list[tuple[int, int, int]]:
    """(block, lo, hi) shot ranges: about four per worker, whole blocks when serial."""
    total = sum(b.num_shots for b in batches)
    size = max(MIN_TASK_SHOTS, -(-total // (4 * workers))) if workers > 1 else total
    return [
        (i, lo, min(lo + size, b.num_shots))
        for i, b in enumerate(batches)
        for lo in range(0, b.num_shots, size)
    ]


class Objective:
    """Errors of the fixed shots as a function of (w_time, w_space); evaluations are memoised
    and recorded in order. Use as a context manager (it owns the decode pool)."""

    def __init__(
        self,
        prepared: PreparedEnvelopeMatching,
        batches: Sequence[ShotBatch],
        *,
        workers: int = 1,
    ) -> None:
        view = prepared.view
        obs = [
            np.unpackbits(b.obs[view.obs_index], count=b.num_shots, bitorder="little").astype(
                np.bool_
            )
            for b in batches
        ]
        self.state = _State(prepared, list(batches), obs)
        self.shots = sum(b.num_shots for b in batches)
        self.workers = max(1, min(int(workers), MAX_WORKERS))
        self.ranges = _shot_ranges(batches, self.workers)
        self.workers = min(self.workers, len(self.ranges))
        self.evaluations: list[Evaluation] = []
        self._memo: dict[tuple[float, float], int] = {}
        self._pool: Any = None

    def __enter__(self) -> Objective:
        global _STATE
        if self.workers > 1:
            _STATE = self.state
            try:
                self._pool = multiprocessing.get_context("fork").Pool(self.workers)
            finally:
                _STATE = None  # the children hold their copy
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def errors(self, w_time: float, w_space: float) -> int:
        key = (float(w_time), float(w_space))
        if key not in self._memo:
            tasks = [(*r, *key) for r in self.ranges]
            if self._pool is None:
                total = sum(self.state.errors(t) for t in tasks)
            else:
                total = sum(self._pool.imap_unordered(_task_errors, tasks))
            self._memo[key] = total
            self.evaluations.append(Evaluation(key[0], key[1], total))
            log.debug(
                "evaluation %d: (%.6g, %.6g) %d errors / %d shots",
                len(self.evaluations),
                *key,
                total,
                self.shots,
            )
        return self._memo[key]

    def __call__(self, x: np.ndarray) -> float:
        """Logical error rate at ``x = (w_time, w_space)`` (the Nelder–Mead objective)."""
        return self.errors(float(x[0]), float(x[1])) / self.shots


# --------------------------------------------------------------------------------------------
# Tuning
# --------------------------------------------------------------------------------------------


def _decoder_config(cfg: Config, label: str) -> EnvelopeMatchingConfig:
    dcfg = cfg.decoders.get(label)
    if dcfg is None:
        raise ValueError(f"no decoder {label!r} in the config (have {list(cfg.decoders)})")
    if not isinstance(dcfg, EnvelopeMatchingConfig):
        raise ValueError(f"decoder {label!r} is {dcfg.type.value}, not envelope_matching")
    return dcfg


def tune_point(
    cfg: Config,
    label: str,
    point: Point,
    *,
    shots: int = DEFAULT_SHOTS,
    workers: int = 1,
    seed: int | None = None,
    cache: PrepCache | None = None,
    method: NelderMead = DEFAULT_METHOD,
) -> PointTuning:
    """Tune decoder ``label`` of ``cfg`` at ``point`` (see the module docstring)."""
    from atomloss.circuits import build_circuit
    from atomloss.decoders.envelope_matching import prepare
    from atomloss.decoders.problem import LossProblem

    dcfg = _decoder_config(cfg, label)
    root = cfg.sampling.seed if seed is None else int(seed)
    start = time.perf_counter()
    bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    problem = LossProblem.build(bundle, dcfg.detectors, dcfg.observable)
    workers = max(1, min(int(workers), MAX_WORKERS))
    # The start weights (every evaluation sets its own): no missing-weights warning.
    dcfg = dataclasses.replace(dcfg, weights={**dcfg.weights, point.d: method.x0})
    if dcfg.envelope is Envelope.REMOVE_GATES and workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            prepared = prepare(problem, dcfg, map_fn=pool.imap, cache=cache)
    else:
        prepared = prepare(problem, dcfg, cache=cache)
    batches = tuning_batches(cfg, point, bundle, shots, root)
    lo, hi = method.bounds
    searched = prepared.edges.mult.size > 0  # without envelope edges the weights change nothing
    with Objective(prepared, batches, workers=workers if searched else 1) as objective:
        start_errors = objective.errors(*method.x0)
        best = (float(method.x0[0]), float(method.x0[1]))
        if searched:
            origin = best
            if method.grid_points:
                for w in method.grid_points:
                    objective.errors(*w)
                first = min(objective.evaluations, key=lambda e: e.errors)  # first on ties
                origin = (first.w_time, first.w_space)
                log.info(
                    "d=%d p=%g: grid of %d points: best (%.4f, %.4f), %d errors (start %d)",
                    point.d,
                    point.p,
                    len(method.grid_points),
                    *origin,
                    first.errors,
                    start_errors,
                )
            result = minimize(
                objective,
                np.asarray(origin, dtype=np.float64),
                method="Nelder-Mead",
                bounds=[(lo, hi), (lo, hi)],
                options={
                    "maxfev": method.maxfev,
                    "initial_simplex": np.asarray(method.simplex_at(origin), dtype=np.float64),
                    "adaptive": method.adaptive,
                },
            )
            best = (float(result.x[0]), float(result.x[1]))
        errors = objective.errors(*best)
        evaluations = tuple(objective.evaluations)
        num_shots = objective.shots
    out = PointTuning(
        d=point.d,
        p=point.p,
        p_index=point.p_index,
        shots=num_shots,
        weights=best,
        errors=errors,
        start_errors=start_errors,
        evaluations=evaluations,
        seconds=time.perf_counter() - start,
        note="" if searched else NO_LOSS_NOTE,
    )
    log.info(
        "d=%d p=%g: (w_time, w_space) = (%.4f, %.4f), LER %.4g (start %.4g) on %d shots, "
        "%d evaluations, %.1f s%s",
        out.d,
        out.p,
        *out.weights,
        out.ler,
        out.start_ler,
        out.shots,
        len(out.evaluations),
        out.seconds,
        f" ({out.note})" if out.note else "",
    )
    if searched and errors < 50:
        log.warning("d=%d p=%g: only %d errors; the objective is coarse", out.d, out.p, errors)
    return out


def tune(
    cfg: Config,
    label: str,
    *,
    points: Sequence[Point] | None = None,
    shots: int = DEFAULT_SHOTS,
    workers: int = 1,
    seed: int | None = None,
    cache: PrepCache | None = None,
    method: NelderMead = DEFAULT_METHOD,
    on_point: Callable[[PointTuning], None] | None = None,
    done: Sequence[PointTuning] = (),
) -> TuneResult:
    """Tune decoder ``label`` at ``points`` (default: every point of the config).

    ``done``: earlier tunings of the same config and settings (:func:`plan_values`); selected
    points found there are kept instead of tuned again. ``on_point`` is called after every newly
    tuned point.
    """
    _decoder_config(cfg, label)
    selected = cfg.points() if points is None else tuple(points)
    if not selected:
        raise ValueError("no point to tune")
    earlier = {(pt.d, pt.p_index): pt for pt in done}
    results = []
    for pt in selected:
        res = earlier.get((pt.d, pt.p_index))
        if res is None:
            res = tune_point(
                cfg, label, pt, shots=shots, workers=workers, seed=seed, cache=cache, method=method
            )
            if on_point is not None:
                on_point(res)
        results.append(res)
    root = cfg.sampling.seed if seed is None else int(seed)
    return TuneResult(label=label, seed=root, points=tuple(results), shots=shots, method=method)


def with_weights(cfg: Config, label: str, weights: dict[int, tuple[float, float]]) -> Config:
    """``cfg`` with ``weights`` merged into the ``weights`` table of decoder ``label``."""
    dcfg = _decoder_config(cfg, label)
    merged = {**dcfg.weights, **weights}
    decoders = {**cfg.decoders, label: dataclasses.replace(dcfg, weights=merged)}
    return dataclasses.replace(cfg, decoders=decoders)


# --------------------------------------------------------------------------------------------
# Values files and the weights table
# --------------------------------------------------------------------------------------------


def values_document(
    result: TuneResult, cfg: Config, *, config: str = "", complete: bool = True
) -> dict[str, Any]:
    """The values-file form of a tuning of ``cfg`` (TOML-safe; see the module docstring);
    ``config``: the config's path, ``complete``: every selected point is tuned."""
    from atomloss import __version__

    return {
        "schema": TUNE_SCHEMA,
        "atomloss": __version__,
        "config": config,
        "config_hash": config_hash(cfg),
        "decoder": result.label,
        "complete": complete,
        "tags": dict(cfg.meta.tags),
        "settings": result.settings(),
        "weights": {f"d{d}": list(w) for d, w in result.weights().items()},
        "points": [pt.to_dict() for pt in result.points],
    }


def dump_values(doc: Mapping[str, Any]) -> str:
    """A values document as TOML text: scalars first, then a ``[table]`` per table (values
    inline) and a ``[[points]]`` table per point with one evaluation per ``trace`` line."""
    lines: list[str] = []
    tables: list[str] = []
    for key, value in doc.items():
        if isinstance(value, Mapping):
            tables += ["", f"[{toml_key(key)}]", *_toml_items(value)]
        elif isinstance(value, list) and value and all(isinstance(v, Mapping) for v in value):
            for item in value:
                tables += ["", f"[[{toml_key(key)}]]", *_toml_items(item)]
        else:
            lines.append(f"{toml_key(key)} = {toml_value(value)}")
    return "\n".join(lines + tables) + "\n"


def _toml_items(table: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for key, value in table.items():
        if isinstance(value, list) and value and all(isinstance(v, list) for v in value):
            out += [f"{toml_key(key)} = [", *(f"    {toml_value(v)}," for v in value), "]"]
        else:
            out.append(f"{toml_key(key)} = {toml_value(value)}")
    return out


def read_output(path: Path, schema: str) -> dict[str, Any] | None:
    """The document at ``path``, an output of ``schema`` (``TUNE_SCHEMA`` or ``WEIGHTS_SCHEMA``)
    that a tuning may overwrite; None when there is no file.

    ValueError when the file exists but is not such a document (unreadable, not TOML, or of
    another schema): it is never overwritten.
    """
    what = {TUNE_SCHEMA: "values file", WEIGHTS_SCHEMA: "weights table"}[schema]
    if not path.exists():
        return None
    try:
        doc = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc.strerror or exc}") from None
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"{path} exists and is not a {what} (not TOML: {exc})") from None
    if doc.get("schema") != schema:
        raise ValueError(
            f"{path} exists and is not a {what} (schema {doc.get('schema')!r}); "
            "it is not overwritten"
        )
    return doc


type ValuesAction = Literal["new", "resume", "skip", "retune"]


@dataclass(frozen=True, slots=True)
class ValuesPlan:
    """What a tuning does with the values file of its config (:func:`plan_values`)."""

    action: ValuesAction
    reason: str = ""
    done: tuple[PointTuning, ...] = ()  # tuned points of the selection, reused
    kept: tuple[PointTuning, ...] = ()  # tuned points outside the selection, written back


def plan_values(
    path: Path,
    cfg: Config,
    label: str,
    settings: Mapping[str, Any],
    points: Sequence[Point],
    *,
    skip_existing: bool = True,
) -> ValuesPlan:
    """What a tuning of ``points`` with ``settings`` (:func:`tune_settings`) does with the
    values file ``path``.

    ``new``: no file. ``skip``: the file is complete, of this config (``config_hash``), decoder
    and settings, and holds every selected point (with ``skip_existing=False`` it is ``retune``d
    instead). ``resume``: of this config, decoder and settings, but not complete or without some
    selected point; its tuned points of the selection are reused (``done``). The tuned points
    outside the selection of such a file are ``kept``: the rewritten file holds them too.
    ``retune``: a values file that is malformed, or of another config, decoder or settings: tuned
    afresh, and the file is overwritten.

    ValueError when ``path`` exists but is not a values file (:func:`read_output`).
    """
    doc = read_output(path, TUNE_SCHEMA)
    if doc is None:
        return ValuesPlan("new")
    try:
        tuned = {(pt.d, pt.p_index): pt for pt in map(PointTuning.from_dict, doc["points"])}
    except (KeyError, TypeError, ValueError) as exc:
        return ValuesPlan("retune", f"malformed values file: {exc!r}")
    if doc.get("decoder") != label:
        return ValuesPlan("retune", f"tuned decoder {doc.get('decoder')!r}, not {label!r}")
    if doc.get("config_hash") != config_hash(cfg):
        return ValuesPlan("retune", "of another config (config_hash differs)")
    if doc.get("settings") != settings:
        return ValuesPlan("retune", "of other settings (shots, seed or optimiser)")
    foreign = tuned.keys() - {(pt.d, pt.p_index) for pt in cfg.points()}
    if foreign:
        d, p_index = min(foreign)
        return ValuesPlan("retune", f"malformed values file: no point d={d} p_index={p_index}")
    selected = {(pt.d, pt.p_index) for pt in points}
    done = tuple(tuned[key] for pt in points if (key := (pt.d, pt.p_index)) in tuned)
    kept = tuple(pt for key, pt in tuned.items() if key not in selected)
    if doc.get("complete") is True and len(done) == len(points):
        if skip_existing:
            return ValuesPlan("skip", "complete", done, kept)
        return ValuesPlan("retune", "complete: tuned afresh (--no-skip-existing)", (), kept)
    reason = f"{len(done)} of {len(points)} points tuned"
    if kept:
        reason += f", {len(kept)} more outside the selection kept"
    return ValuesPlan("resume", reason, done, kept)


def weights_table(docs: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> str:
    """The weights table (TOML text, see the module docstring) of complete values documents:
    one table per document, keyed by its ``tags`` values of ``keys``.

    ValueError for an incomplete document, a missing tag, a key that clashes with the
    ``schema`` / ``keys`` entries, or two documents with the same key.
    """
    if not keys:
        raise ValueError("a weights table needs at least one key (a meta.tags name)")
    tables: dict[tuple[str, ...], Mapping[str, Any]] = {}
    for doc in docs:
        where = doc.get("config") or "values document"
        if doc.get("schema") != TUNE_SCHEMA:
            raise ValueError(f"{where}: not a values document (schema {doc.get('schema')!r})")
        if doc.get("complete") is not True:
            raise ValueError(f"{where}: incomplete tuning")
        tags = doc.get("tags", {})
        missing = [k for k in keys if k not in tags]
        if missing:
            have = ", ".join(tags) or "none"
            raise ValueError(f"{where}: no tag {missing[0]!r} in meta.tags (tags: {have})")
        key = tuple(format(tags[k]) for k in keys)
        if key[0] in ("schema", "keys"):
            raise ValueError(f"{where}: tag {keys[0]}={key[0]!r} clashes with the table header")
        if key in tables:
            other = tables[key].get("config") or "another values document"
            raise ValueError(
                f"{where} and {other} have the same key {list(key)}; add a tag that tells them "
                "apart to the keys"
            )
        tables[key] = doc
    lines = [
        "# Envelope-Matching weights (w_time, w_space) per distance, collected by 'atomloss tune",
        f"# --table' from {len(tables)} values files: one table per tuned config, keyed by its",
        "# meta.tags in the order of 'keys'. d<d>: the weights of distance d and its searched",
        "# point (errors at the weights and at the start point, objective evaluations); a distance",
        "# without loss has no entry.",
        f"schema = {toml_value(WEIGHTS_SCHEMA)}",
        f"keys = {toml_value(list(keys))}",
    ]
    for key in sorted(tables):
        doc = tables[key]
        lines += [
            "",
            "[" + ".".join(toml_key(k) for k in key) + "]",
            f"config_hash = {toml_value(doc['config_hash'])}",
        ]
        by_d: dict[int, list[Mapping[str, Any]]] = {}
        for pt in sorted(doc["points"], key=lambda pt: (pt["d"], pt["p_index"])):
            if pt.get("note") != NO_LOSS_NOTE:
                by_d.setdefault(int(pt["d"]), []).append(pt)
        for d, pts in sorted(by_d.items()):
            w_time, w_space = doc["weights"][f"d{d}"]
            entry: dict[str, Any] = {"w_time": w_time, "w_space": w_space}
            for name in ("p", "shots", "errors", "start_errors", "evaluations"):
                values = [pt[name] for pt in pts]
                entry[name] = values[0] if len(values) == 1 else values
            lines.append(f"d{d} = {toml_value(entry)}")
    return "\n".join(lines) + "\n"
