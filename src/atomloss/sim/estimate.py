"""Cost estimates of points: decode and sampling seconds per shot, logical error rates and the
shots a point still needs; used to order points (longest first) and by ``atomloss batch --estimate``.

The remaining work of a point is ``Σ_label c_label · R_label + c_sample · max_label R_label``
core-seconds, with ``c`` seconds per shot and ``R`` the shots a decoder still decodes: the
loop-quantized total ``shots_until(min_errors / λ)`` (:func:`atomloss.sim.plan.shots_until`) minus
what it has done, never less than the rest of the loop it is in. Decoders that stopped need
nothing.

Calibration, most specific first:

- cost per shot: the point's own measurements, else the mean of the points of the same config,
  decoder label and distance, else of the same decoder type and envelope at that distance, else
  the static model :data:`COST_MODEL` (``ms(d) = base · (d / 5) ** exponent``, measured on a fully
  loaded machine);
- logical error rate: ``λ = (E + 1) / (N + 1/λ₀)``, i.e. the point's errors ``E`` of ``N`` shots
  with one pseudo-error at a prior rate ``λ₀``: the rate of the nearest ``p`` (in ``log p``)
  measured in the same config / label / distance group, else :data:`PRIOR_LER`.

These are heuristics for scheduling and planning, not statistics: with few errors the expected
shots of a point can be off by a large factor (``atomloss batch --estimate`` flags such points).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from atomloss.sim.plan import shots_until

if TYPE_CHECKING:
    from atomloss.config import Config, DecoderConfig, StoppingSpec
    from atomloss.results import PointResult

__all__ = [
    "COST_MODEL",
    "PRIOR_LER",
    "Calibration",
    "ConfigEstimate",
    "DecoderEstimate",
    "PointEstimate",
    "calibration_stopping",
    "decoder_kind_key",
    "estimate_config",
    "expected_shots",
    "ler_estimate",
    "model_sample_seconds",
    "model_shot_seconds",
    "remaining_work",
]

# decoder type -> (ms per shot at d = 5, exponent in d), measured on a fully loaded machine.
COST_MODEL: Final[Mapping[str, tuple[float, float]]] = {
    "envelope_mle": (290.0, 4.6),
    "average_mle": (185.0, 4.5),
    "envelope_matching": (1.2, 3.3),
    "marginal_matching": (1.2, 3.3),
    "naive_matching": (0.05, 3.0),
    "envelope_bp": (12.0, 3.4),  # belief_matching mode; relay and the class searches cost more
}
SAMPLE_MS: Final = 0.02  # sampling ms per shot at d = 9 (fast sampler), ~d³ ...
SAMPLE_MS_FLOOR: Final = 0.005  # ... with a floor for small circuits
PRIOR_LER: Final = 0.01  # logical error rate assumed before anything is measured
LOW_CONFIDENCE_ERRORS: Final = 10  # fewer calibration errors: the estimate may be far off

type KindKey = tuple[str, str]  # (decoder type, envelope or "")
type GroupKey = tuple[int, str, int]  # (config index, decoder label, distance)


def decoder_kind_key(cfg: DecoderConfig) -> KindKey:
    envelope = getattr(cfg, "envelope", None)
    return (cfg.type.value, "" if envelope is None else str(getattr(envelope, "value", envelope)))


def model_shot_seconds(decoder_type: str, d: int) -> float:
    """Static decode cost per shot (seconds) of a decoder type at distance ``d``."""
    base, exponent = COST_MODEL.get(decoder_type, (1.0, 3.0))
    return base * (d / 5) ** exponent / 1e3


def model_sample_seconds(d: int) -> float:
    """Static sampling cost per shot (seconds) at distance ``d``."""
    return max(SAMPLE_MS_FLOOR, SAMPLE_MS * (d / 9) ** 3) / 1e3


def ler_estimate(errors: int, shots: int, prior: float = PRIOR_LER) -> float:
    """``(E + 1) / (N + 1/prior)``: the measured rate shrunk towards ``prior`` by one pseudo-error."""
    prior = min(max(prior, 1e-9), 0.5)
    return (errors + 1) / (shots + 1.0 / prior)


def expected_shots(ler: float, stopping: StoppingSpec, m: int) -> int:
    """Total shots a decoder with logical error rate ``ler`` runs before it stops (``min_errors``
    reached at a loop boundary, or the ``max_shots`` guard; ``max_seconds`` is not modelled)."""
    target = stopping.min_errors / ler if ler > 0.0 else math.inf
    return shots_until(min(target, float(stopping.max_shots)), stopping, m)


def remaining_work(
    costs: Mapping[str, float], remaining: Mapping[str, int], sample_seconds: float
) -> float:
    """Core-seconds of ``remaining`` shots per decoder at ``costs`` seconds per shot, plus the
    sampling of the most shots any decoder still needs."""
    work = sum(costs[label] * n for label, n in remaining.items())
    return work + sample_seconds * max(remaining.values(), default=0)


@dataclass(slots=True)
class _Mean:
    seconds: float = 0.0
    shots: int = 0

    def add(self, seconds: float, shots: int) -> None:
        self.seconds += seconds
        self.shots += shots

    @property
    def value(self) -> float | None:
        return self.seconds / self.shots if self.shots else None


@dataclass(slots=True)
class Calibration:
    """Measured costs and error rates of groups of points (see the module docstring)."""

    cost: dict[GroupKey, _Mean] = field(default_factory=dict)
    kind_cost: dict[tuple[KindKey, int], _Mean] = field(default_factory=dict)
    sample: dict[tuple[int, int], _Mean] = field(default_factory=dict)  # (config, d)
    sample_d: dict[int, _Mean] = field(default_factory=dict)
    rates: dict[GroupKey, dict[float, tuple[int, int]]] = field(default_factory=dict)
    version: int = 0  # bumped by every change

    def add_cost(
        self, config: int, label: str, kind: KindKey, d: int, seconds: float, shots: int
    ) -> None:
        if shots <= 0:
            return
        self.cost.setdefault((config, label, d), _Mean()).add(seconds, shots)
        self.kind_cost.setdefault((kind, d), _Mean()).add(seconds, shots)
        self.version += 1

    def add_sample(self, config: int, d: int, seconds: float, shots: int) -> None:
        if shots <= 0:
            return
        self.sample.setdefault((config, d), _Mean()).add(seconds, shots)
        self.sample_d.setdefault(d, _Mean()).add(seconds, shots)
        self.version += 1

    def set_rate(self, config: int, label: str, d: int, p: float, errors: int, shots: int) -> None:
        """Totals ``(errors, shots)`` of one point (replaces earlier totals of that point)."""
        if shots <= 0:
            return
        self.rates.setdefault((config, label, d), {})[p] = (errors, shots)
        self.version += 1

    def shot_seconds(self, config: int, label: str, kind: KindKey, d: int) -> float:
        for mean in (self.cost.get((config, label, d)), self.kind_cost.get((kind, d))):
            value = mean.value if mean is not None else None
            if value is not None:
                return value
        return model_shot_seconds(kind[0], d)

    def sample_seconds(self, config: int, d: int) -> float:
        for mean in (self.sample.get((config, d)), self.sample_d.get(d)):
            value = mean.value if mean is not None else None
            if value is not None:
                return value
        return model_sample_seconds(d)

    def prior_ler(self, config: int, label: str, d: int, p: float) -> float:
        """Rate of the nearest measured ``p`` of the group (excluding ``p`` itself), else
        :data:`PRIOR_LER`."""
        rates = self.rates.get((config, label, d))
        best: tuple[float, float] | None = None
        if rates:
            for q, (errors, shots) in rates.items():
                if q == p:
                    continue
                dist = abs(math.log(q / p))
                if best is None or dist < best[0]:
                    best = (dist, ler_estimate(errors, shots))
        return PRIOR_LER if best is None else best[1]


# ------------------------------------------------------------------------------------------------
# atomloss batch --estimate
# ------------------------------------------------------------------------------------------------


def calibration_stopping(shots: int, m: int) -> StoppingSpec:
    """One loop of ``shots`` shots (rounded up to whole patterns), whatever the errors."""
    from atomloss.config import StoppingSpec

    shots = -(-max(shots, 1) // m) * m
    return StoppingSpec(
        min_errors=0,
        min_loops=1,
        first_loop_shots=shots,
        growth=1.0,
        max_loop_shots=shots,
        max_shots=shots,
        max_seconds=0.0,
    )


@dataclass(frozen=True, slots=True)
class DecoderEstimate:
    label: str
    shot_seconds: float  # measured decode seconds per shot
    errors: int  # calibration plus earlier errors
    shots: int  # calibration plus earlier shots
    ler: float
    done: int  # shots already decoded (an earlier, partial run)
    total: int  # expected total shots
    remaining: int

    @property
    def low_confidence(self) -> bool:
        return self.remaining > 0 and self.errors < LOW_CONFIDENCE_ERRORS


@dataclass(frozen=True, slots=True)
class PointEstimate:
    d: int
    p: float
    p_index: int
    sample_seconds: float  # per shot
    decoders: tuple[DecoderEstimate, ...]

    @property
    def shots(self) -> int:
        """Shots still to sample (the decoder that needs the most)."""
        return max((dec.remaining for dec in self.decoders), default=0)

    @property
    def core_seconds(self) -> float:
        costs = {dec.label: dec.shot_seconds for dec in self.decoders}
        remaining = {dec.label: dec.remaining for dec in self.decoders}
        return remaining_work(costs, remaining, self.sample_seconds)

    @property
    def low_confidence(self) -> bool:
        return any(dec.low_confidence for dec in self.decoders)


@dataclass(frozen=True, slots=True)
class ConfigEstimate:
    points: tuple[PointEstimate, ...]

    @property
    def core_seconds(self) -> float:
        return sum(pt.core_seconds for pt in self.points)

    @property
    def shots(self) -> int:
        return sum(pt.shots for pt in self.points)

    @property
    def low_confidence(self) -> bool:
        return any(pt.low_confidence for pt in self.points)


def estimate_config(
    cfg: Config, calibration: Iterable[PointResult], done: Iterable[PointResult] = ()
) -> ConfigEstimate:
    """Remaining work of the calibrated points of ``cfg``.

    ``calibration``: points of a calibration run (:func:`calibration_stopping`); ``done``: points
    of an earlier partial result of ``cfg`` (their shots count as done, their errors refine
    ``λ``; decoders that already stopped need nothing).
    """
    m = cfg.sampling.shots_per_pattern
    earlier = {pt.key: pt for pt in done}
    points: list[PointEstimate] = []
    for cal in calibration:
        prev = earlier.get(cal.key)
        stopped = prev.extra.get("decoder_status", {}) if prev is not None else {}
        sampled = sum(cal.loop_shots)
        sample = cal.seconds.get("sample", 0.0) / sampled if sampled else 0.0
        decoders: list[DecoderEstimate] = []
        for label, stats in cal.decoders.items():
            before = prev.decoders.get(label) if prev is not None else None
            done_shots = before.shots if before is not None else 0
            errors = stats.errors + (before.errors if before is not None else 0)
            shots = stats.shots + done_shots
            ler = ler_estimate(errors, shots)
            total = expected_shots(ler, cfg.stopping, m)
            finished = stopped.get(label) not in (None, "running", "failed")
            remaining = 0 if finished else max(total - done_shots, 0)
            cost = stats.decode_seconds / stats.shots if stats.shots else 0.0
            decoders.append(
                DecoderEstimate(label, cost, errors, shots, ler, done_shots, total, remaining)
            )
        points.append(PointEstimate(cal.d, cal.p, cal.p_index, sample, tuple(decoders)))
    return ConfigEstimate(tuple(points))
