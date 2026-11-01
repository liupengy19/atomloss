"""Decoder configs: one frozen dataclass per ``[decoders.<label>]`` type.

Stdlib-only; the implementations live in ``atomloss.decoders`` and are looked up by ``type``.
``DecoderBase`` and ``MilpParams`` are slot-less mixins (``__slots__ = ()``) so that the concrete
classes can combine both and still be slotted.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, NoReturn

from atomloss.config.enums import DecoderType, Envelope
from atomloss.config.schema import ConfigError, FrozenMap, as_tuple, dump_fields, finite_float

DEFAULT_MATCHING_WEIGHTS = (0.1, 0.5)  # Envelope-Matching (w_time, w_space) for unlisted d
MAX_MATCHING_WEIGHT = 10.0

# Gurobi parameters with a dedicated MilpParams field (Gurobi names are case-insensitive).
RESERVED_GUROBI_PARAMS: Mapping[str, str] = MappingProxyType(
    {"timelimit": "time_limit", "mipgap": "mip_gap", "worklimit": "work_limit"}
)


def _fail(reason: str, *path: str) -> NoReturn:
    raise ConfigError(reason, path)


def _float_field(obj: object, name: str, ok: Callable[[float], bool], rule: str) -> None:
    """Normalize float field ``name`` (see ``finite_float``); ``ok`` checks the range."""
    value = finite_float(getattr(obj, name), (name,))
    object.__setattr__(obj, name, value)
    if not ok(value):
        _fail(f"must satisfy {rule}, got {value!r}", name)


@dataclass(frozen=True, kw_only=True)
class DecoderBase:
    """Fields shared by every decoder."""

    __slots__ = ()

    type: DecoderType
    detectors: tuple[str, ...] = ()  # detector tags this decoder sees (any-of); () = all
    observable: str = ""  # observable tag to predict; "" = the circuit's only observable

    def __post_init__(self) -> None:
        if DECODER_CONFIGS.get(self.type) is not type(self):
            _fail(f"{type(self).__name__} cannot have type {self.type!r}", "type")
        detectors = as_tuple(self.detectors, ("detectors",))
        for i, tag in enumerate(detectors):
            if not isinstance(tag, str) or not tag:
                _fail(f"expected a non-empty tag, got {tag!r}", f"detectors[{i}]")
        if len(set(detectors)) != len(detectors):
            _fail(f"entries must be unique, got {list(detectors)}", "detectors")
        # Any-of tag filter: the order is irrelevant, so sort it (stable hashes).
        object.__setattr__(self, "detectors", tuple(sorted(detectors)))
        if not isinstance(self.observable, str):
            _fail(f"expected a string, got {self.observable!r}", "observable")
        if isinstance(self, MilpParams):
            self._check_milp()
        self._check()

    def _check(self) -> None:
        """Type-specific validation and normalization (override in subclasses)."""

    def to_dict(self) -> dict[str, Any]:
        """Normalized table: type, common fields, type-specific fields, MILP fields."""
        values = dump_fields(self)
        first = [f.name for f in fields(DecoderBase)]
        last = [f.name for f in fields(MilpParams)] if isinstance(self, MilpParams) else []
        middle = [k for k in values if k not in first and k not in last]
        return {k: values[k] for k in (*first, *middle, *last)}


@dataclass(frozen=True, kw_only=True)
class MilpParams:
    """Gurobi settings of the MILP decoders."""

    __slots__ = ()

    time_limit: float = 60.0  # Gurobi TimeLimit per shot [s]
    mip_gap: float = 0.0  # Gurobi MIPGap (0: prove optimality within the time limit)
    work_limit: float = 0.0  # Gurobi WorkLimit (deterministic budget); 0 = off
    hard_timeout: float = 0.0  # watchdog per shot [s]; 0 = max(120, ceil(time_limit) + 60)
    gurobi_params: Mapping[str, int | float | str] = field(default_factory=FrozenMap)

    @property
    def effective_hard_timeout(self) -> float:
        return self.hard_timeout or float(max(120, math.ceil(self.time_limit) + 60))

    def _check_milp(self) -> None:
        _float_field(self, "time_limit", lambda v: v > 0, "time_limit > 0")
        _float_field(self, "mip_gap", lambda v: 0 <= v < 1, "0 <= mip_gap < 1")
        _float_field(self, "work_limit", lambda v: v >= 0, "work_limit >= 0")
        _float_field(self, "hard_timeout", lambda v: v >= 0, "hard_timeout >= 0")
        if not isinstance(self.gurobi_params, Mapping):
            _fail(f"expected a table, got {self.gurobi_params!r}", "gurobi_params")
        params: dict[str, int | float | str] = {}
        for key, value in self.gurobi_params.items():
            if not isinstance(key, str) or not key:
                _fail("parameter names must be non-empty strings", "gurobi_params")
            if key.lower() in RESERVED_GUROBI_PARAMS:
                reason = f"set via the '{RESERVED_GUROBI_PARAMS[key.lower()]}' field instead"
                _fail(reason, "gurobi_params", key)
            if isinstance(value, bool) or not isinstance(value, int | float | str):
                _fail(f"expected an int, float or string, got {value!r}", "gurobi_params", key)
            params[key] = (
                finite_float(value, ("gurobi_params", key)) if isinstance(value, float) else value
            )
        object.__setattr__(self, "gurobi_params", FrozenMap(params))


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvelopeMLEConfig(DecoderBase, MilpParams):
    """Envelope-MLE: MILP over the loss envelope's Pauli patterns."""

    type: DecoderType = DecoderType.ENVELOPE_MLE
    envelope: Envelope = Envelope.PAULI

    def _check(self) -> None:
        if not isinstance(self.envelope, Envelope):
            _fail(f"expected an Envelope, got {self.envelope!r}", "envelope")


@dataclass(frozen=True, slots=True, kw_only=True)
class AverageMLEConfig(DecoderBase, MilpParams):
    """Average-MLE: min-weight MILP on the loss-averaged DEM."""

    type: DecoderType = DecoderType.AVERAGE_MLE


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvelopeMatchingConfig(DecoderBase):
    """Envelope-Matching: matching with envelope edges reweighted per d.

    TOML writes ``weights`` as ``{ d5 = [w_time, w_space], ... }``.
    """

    type: DecoderType = DecoderType.ENVELOPE_MATCHING
    envelope: Envelope = Envelope.PAULI
    scale: float = 1.0
    weights: Mapping[int, tuple[float, float]] = field(
        default_factory=FrozenMap, metadata={"key_prefix": "d"}
    )

    def weights_for(self, d: int) -> tuple[float, float]:
        """(w_time, w_space) at distance ``d``."""
        return self.weights.get(d, DEFAULT_MATCHING_WEIGHTS)

    def _check(self) -> None:
        if not isinstance(self.envelope, Envelope):
            _fail(f"expected an Envelope, got {self.envelope!r}", "envelope")
        _float_field(self, "scale", lambda v: v > 0, "scale > 0")
        if not isinstance(self.weights, Mapping):
            _fail(f"expected a table, got {self.weights!r}", "weights")
        weights: dict[int, tuple[float, float]] = {}
        for d, value in self.weights.items():
            if not isinstance(d, int) or isinstance(d, bool) or d < 3:
                _fail(f"keys must be distances >= 3, got {d!r}", "weights")
            pair = value if isinstance(value, list | tuple) else (value,)
            reason = f"expected [w_time, w_space] in [0, {MAX_MATCHING_WEIGHT:g}], got {value!r}"
            if len(pair) != 2:
                _fail(reason, "weights", f"d{d}")
            w = tuple(finite_float(x, ("weights", f"d{d}")) for x in pair)
            if not all(0 <= x <= MAX_MATCHING_WEIGHT for x in w):
                _fail(reason, "weights", f"d{d}")
            weights[d] = (w[0], w[1])
        object.__setattr__(self, "weights", FrozenMap(sorted(weights.items())))


@dataclass(frozen=True, slots=True, kw_only=True)
class MarginalMatchingConfig(DecoderBase):
    """Marginal-Matching: matching with per-measurement marginal loss edges."""

    type: DecoderType = DecoderType.MARGINAL_MATCHING


@dataclass(frozen=True, slots=True, kw_only=True)
class NaiveMatchingConfig(DecoderBase):
    """Naive Matching: loss-unaware matching on the noisy DEM."""

    type: DecoderType = DecoderType.NAIVE_MATCHING


DecoderConfig = (
    EnvelopeMLEConfig
    | AverageMLEConfig
    | EnvelopeMatchingConfig
    | MarginalMatchingConfig
    | NaiveMatchingConfig
)

DECODER_CONFIGS: Mapping[DecoderType, type[DecoderConfig]] = MappingProxyType(
    {
        DecoderType.ENVELOPE_MLE: EnvelopeMLEConfig,
        DecoderType.AVERAGE_MLE: AverageMLEConfig,
        DecoderType.ENVELOPE_MATCHING: EnvelopeMatchingConfig,
        DecoderType.MARGINAL_MATCHING: MarginalMatchingConfig,
        DecoderType.NAIVE_MATCHING: NaiveMatchingConfig,
    }
)
