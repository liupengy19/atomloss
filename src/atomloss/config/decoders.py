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
from typing import Any, Literal, NoReturn

from atomloss.config.enums import DecoderType, Envelope, EnvelopeBPMode
from atomloss.config.schema import (
    ConfigError,
    FrozenMap,
    as_tuple,
    dump_fields,
    field_default,
    finite_float,
    parse_tag,
)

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


def _int_field(obj: object, name: str, minimum: int, maximum: int | None = None) -> None:
    """Integer field ``name`` (bool rejected) in ``[minimum, maximum]``."""
    value = getattr(obj, name)
    if not isinstance(value, int) or isinstance(value, bool):
        _fail(f"expected an integer, got {value!r}", name)
    if value < minimum or (maximum is not None and value > maximum):
        rule = f">= {minimum}" if maximum is None else f"in [{minimum}, {maximum}]"
        _fail(f"must be {rule}, got {value}", name)


def _bool_field(obj: object, name: str) -> None:
    if not isinstance(getattr(obj, name), bool):
        _fail(f"expected a bool, got {getattr(obj, name)!r}", name)


def _choice_field(obj: object, name: str, choices: tuple[str, ...]) -> None:
    value = getattr(obj, name)
    if value not in choices or not isinstance(value, str):
        listed = ", ".join(repr(c) for c in choices)
        _fail(f"must be one of {listed}, got {value!r}", name)


def detector_bases(tags: tuple[str, ...]) -> set[str]:
    """The bases of detector tags (``"Z_0"`` -> ``"Z"``; a tag of another form is its own)."""
    return {parsed[0].value if (parsed := parse_tag(tag)) else tag for tag in tags}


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


# Envelope-Matching options added after configs were generated: left out of the normalized table
# at their default, so existing configs (and their hashes) stay as they are.
_ENVELOPE_MATCHING_OMIT_AT_DEFAULT = ("zero_own_flip",)


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvelopeMatchingConfig(DecoderBase):
    """Envelope-Matching: matching with envelope edges reweighted per d.

    TOML writes ``weights`` as ``{ d5 = [w_time, w_space], ... }``. ``zero_own_flip`` (the
    published rule's third class) gives weight 0 to each heralded measurement's own
    measurement-flip edge; it is left out of the normalized table at ``False``
    (``_ENVELOPE_MATCHING_OMIT_AT_DEFAULT``: older configs keep their hashes).
    """

    type: DecoderType = DecoderType.ENVELOPE_MATCHING
    envelope: Envelope = Envelope.PAULI
    scale: float = 1.0
    weights: Mapping[int, tuple[float, float]] = field(
        default_factory=FrozenMap, metadata={"key_prefix": "d"}
    )
    zero_own_flip: bool = False  # weight 0 on the measurement's own flip edge (published rule)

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
        _bool_field(self, "zero_own_flip")

    def to_dict(self) -> dict[str, Any]:
        """Normalized table without the newer options at their defaults
        (``_ENVELOPE_MATCHING_OMIT_AT_DEFAULT``)."""
        skip = {
            name
            for name in _ENVELOPE_MATCHING_OMIT_AT_DEFAULT
            if getattr(self, name) == field_default(EnvelopeMatchingConfig, name)
        }
        return {k: v for k, v in DecoderBase.to_dict(self).items() if k not in skip}


@dataclass(frozen=True, slots=True, kw_only=True)
class MarginalMatchingConfig(DecoderBase):
    """Marginal-Matching: matching with per-measurement marginal loss edges."""

    type: DecoderType = DecoderType.MARGINAL_MATCHING


@dataclass(frozen=True, slots=True, kw_only=True)
class NaiveMatchingConfig(DecoderBase):
    """Naive Matching: loss-unaware matching on the noisy DEM."""

    type: DecoderType = DecoderType.NAIVE_MATCHING


# Envelope-BP options and the modes that use them (every other option must keep its default).
_BELIEF_OPTIONS = frozenset(
    {
        "iterations",
        "average_from",
        "exactly_one",
        "null_class",
        "edge_weight",
        "damping",
        "unflagged_prior",
        "unflagged_factors",
        "min_sum",
        "min_sum_alpha",
    }
)
# Options of the fast merged kernel (belief_matching / z_belief_matching only; ``average_from``
# is in _BELIEF_OPTIONS: both kernels support it).
_FAST_OPTIONS = frozenset({"kernel", "schedule", "factor_rule", "min_sum_offset", "check_damping"})
# belief_matching only: the readout after BP (rematch over the other basis, gated Envelope-MLE)
_READOUT_OPTIONS = frozenset({"x_rematch", "gate_gap", "gate_prune", "gate_time_limit"})
# belief_matching / z_belief_matching: how parallel posteriors of one matching edge combine
_MERGE_OPTIONS = frozenset({"parallel_merge"})
_RELAY_OPTIONS = frozenset(
    {
        "relay_legs",
        "relay_iterations",
        "gamma0",
        "gamma_min",
        "gamma_max",
        "relay_stop_converged",
        "relay_seed",
    }
)
_ICM_OPTIONS = frozenset({"null_class", "icm_objective", "icm_sweeps"})
ENVELOPE_BP_OPTIONS: Mapping[EnvelopeBPMode, frozenset[str]] = MappingProxyType(
    {
        EnvelopeBPMode.BELIEF_MATCHING: (
            _BELIEF_OPTIONS | _FAST_OPTIONS | _READOUT_OPTIONS | _MERGE_OPTIONS
        ),
        EnvelopeBPMode.Z_BELIEF_MATCHING: _BELIEF_OPTIONS | _FAST_OPTIONS | _MERGE_OPTIONS,
        EnvelopeBPMode.RELAY: (_BELIEF_OPTIONS - {"exactly_one", "average_from"}) | _RELAY_OPTIONS,
        EnvelopeBPMode.ICM: _ICM_OPTIONS | {"iterations", "min_sum", "min_sum_alpha"},
        EnvelopeBPMode.PRIOR_ICM: _ICM_OPTIONS,
        EnvelopeBPMode.PRIOR_MARGINAL: frozenset({"null_class", "edge_weight"}),
        EnvelopeBPMode.ORACLE: frozenset(),
    }
)
_ENVELOPE_BP_COMMON = ("matching_detectors", "envelope", "mode")
# Options added after configs were generated: left out of the normalized table at their default,
# so existing configs (and their hashes) stay as they are.
_ENVELOPE_BP_OMIT_AT_DEFAULT = (
    "average_from",
    "gate_gap",
    "gate_prune",
    "gate_time_limit",
    "x_rematch",
    *sorted(_FAST_OPTIONS),
    "parallel_merge",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvelopeBPConfig(DecoderBase):
    """Envelope-BP: belief propagation with one exactly-one factor per heralded measurement, then
    matching on the ``matching_detectors`` with the posterior weights (BeliefMatching).

    Options that ``mode`` does not use (``ENVELOPE_BP_OPTIONS``) must keep their defaults and are
    left out of the normalized table, and so are the options added later (``average_from``, the
    readout options ``x_rematch`` / ``gate_*`` and the fast-kernel options ``_FAST_OPTIONS``) at
    their defaults (``_ENVELOPE_BP_OMIT_AT_DEFAULT``: older configs keep their hashes), and
    ``parallel_merge`` (the readout's rule for parallel posteriors) at ``"xor"``.

    BP variants (``kernel = "fast"``): the check rule is ``min_sum`` (normalized / offset min-sum,
    else sum-product), the exclusivity factor ``factor_rule``. *sum-product* = sum-product checks
    and factors (the default), *min-sum* = min-sum checks and sum-product factors, *max-sum* =
    min-sum checks and max-product factors, *sum-max* = sum-product checks and max-product
    factors; ``schedule``, ``average_from`` and the dampings apply to every variant.
    """

    type: DecoderType = DecoderType.ENVELOPE_BP
    matching_detectors: tuple[str, ...] = ("Z_0",)  # detector tags of the matching graph
    envelope: Envelope = Envelope.PAULI
    mode: EnvelopeBPMode = EnvelopeBPMode.BELIEF_MATCHING
    iterations: int = 10  # BP iterations (flooding schedule; stops early once converged)
    average_from: int = 0  # > 0: match on the mean marginals of iterations >= this (1-based)
    exactly_one: bool = True  # False: every row an independent prior (OR relaxation)
    null_class: bool = True  # a heralded measurement may be a false herald (herald_flip)
    edge_weight: Literal["neg_log", "llr"] = "neg_log"  # matching weight of a posterior q
    damping: float = 0.0  # factor-to-row messages: (1 - damping) new + damping old
    unflagged_prior: bool = False  # static prior of the rows of unheralded losses
    unflagged_factors: bool = False  # an exactly-one-or-none factor per unheralded measurement
    min_sum: bool = False  # normalized min-sum check updates instead of sum-product
    min_sum_alpha: float = 1.0  # min-sum normalization
    gate_gap: float = 0.0  # > 0: Envelope-MLE (HiGHS) on shots whose complementary gap is below
    gate_prune: float = 1e-4  # gate: keep the Pauli columns with BP posterior >= this
    gate_time_limit: float = 60.0  # gate: HiGHS time limit per MILP solve [s]
    x_rematch: bool = False  # match the other basis first, reweight the Z parts it used, rematch
    kernel: Literal["reference", "fast"] = "reference"  # BP implementation (envelope_bp.fastbp)
    schedule: Literal["flooding", "layered"] = "flooding"  # fast: layered = serial over checks
    factor_rule: Literal["sum_product", "max_product"] = "sum_product"  # fast: exclusivity factor
    min_sum_offset: float = 0.0  # fast min-sum: alpha * max(min |x| - offset, 0)
    check_damping: float = 0.0  # fast: check-to-variable messages (1 - d) new + d old
    parallel_merge: Literal["xor", "sum"] = "xor"  # posteriors of one matching edge: XOR or sum
    relay_legs: int = 16  # relay: memory-BP legs after the first
    relay_iterations: int = 30  # relay: iterations per leg
    gamma0: float = 0.0  # relay: memory strength of the first leg
    gamma_min: float = 0.0  # relay: per-variable memory strengths ~ U[gamma_min, gamma_max]
    gamma_max: float = 0.5
    relay_stop_converged: int = 0  # relay: stop after this many converged legs; 0 = never
    relay_seed: int = 0  # relay: seed of the memory strengths (mixed with the shot's content)
    icm_objective: Literal["pattern", "class"] = "pattern"  # class search: the cost of a choice
    icm_sweeps: int = 1  # class search: coordinate-descent sweeps

    @staticmethod
    def inapplicable_keys(mode: EnvelopeBPMode) -> dict[str, str]:
        """Options that ``mode`` does not use -> reason."""
        used = ENVELOPE_BP_OPTIONS[mode]
        skip = {f.name for f in fields(DecoderBase)} | set(_ENVELOPE_BP_COMMON) | used
        return {
            f.name: f"not used by mode {mode.value!r}"
            for f in fields(EnvelopeBPConfig)
            if f.name not in skip
        }

    def _check(self) -> None:
        tags = as_tuple(self.matching_detectors, ("matching_detectors",))
        for i, tag in enumerate(tags):
            if not isinstance(tag, str) or not tag:
                _fail(f"expected a non-empty tag, got {tag!r}", f"matching_detectors[{i}]")
        if len(set(tags)) != len(tags):
            _fail(f"entries must be unique, got {list(tags)}", "matching_detectors")
        if len(detector_bases(tags)) != 1:
            reason = (
                "the matching graph needs detectors of a single basis, e.g. ['Z_0'] "
                f"(got {list(tags) or 'none'})"
            )
            _fail(reason, "matching_detectors")
        object.__setattr__(self, "matching_detectors", tuple(sorted(tags)))
        if not isinstance(self.envelope, Envelope):
            _fail(f"expected an Envelope, got {self.envelope!r}", "envelope")
        if not isinstance(self.mode, EnvelopeBPMode):
            _fail(f"expected an EnvelopeBPMode, got {self.mode!r}", "mode")
        for name in (
            "exactly_one",
            "null_class",
            "unflagged_prior",
            "unflagged_factors",
            "x_rematch",
        ):
            _bool_field(self, name)
        _bool_field(self, "min_sum")
        _int_field(self, "iterations", 1)
        _int_field(self, "average_from", 0, self.iterations)
        _int_field(self, "relay_legs", 0)
        _int_field(self, "relay_iterations", 1)
        _int_field(self, "relay_stop_converged", 0)
        _int_field(self, "relay_seed", 0, 2**63 - 1)
        _int_field(self, "icm_sweeps", 1)
        _choice_field(self, "edge_weight", ("neg_log", "llr"))
        _choice_field(self, "icm_objective", ("pattern", "class"))
        _choice_field(self, "kernel", ("reference", "fast"))
        _choice_field(self, "schedule", ("flooding", "layered"))
        _choice_field(self, "factor_rule", ("sum_product", "max_product"))
        _choice_field(self, "parallel_merge", ("xor", "sum"))
        _float_field(self, "min_sum_offset", lambda v: 0 <= v <= 30, "0 <= min_sum_offset <= 30")
        _float_field(self, "check_damping", lambda v: 0 <= v < 1, "0 <= check_damping < 1")
        _float_field(self, "damping", lambda v: 0 <= v < 1, "0 <= damping < 1")
        _float_field(self, "min_sum_alpha", lambda v: 0 < v <= 1, "0 < min_sum_alpha <= 1")
        for name in ("gamma0", "gamma_min", "gamma_max"):
            _float_field(self, name, lambda v: -1 <= v <= 1, f"-1 <= {name} <= 1")
        if self.gamma_min > self.gamma_max:
            _fail(f"must be <= gamma_max = {self.gamma_max!r}, got {self.gamma_min!r}", "gamma_min")
        for name, reason in self.inapplicable_keys(self.mode).items():
            if getattr(self, name) != field_default(EnvelopeBPConfig, name):
                _fail(reason, name)
        if self.unflagged_factors and not self.exactly_one:
            _fail(
                "needs exactly_one = true (the OR relaxation has no factors)", "unflagged_factors"
            )
        for name in ("min_sum_alpha", "min_sum_offset"):
            if not self.min_sum and getattr(self, name) != field_default(EnvelopeBPConfig, name):
                _fail("only used with min_sum = true", name)
        if self.kernel != "fast":
            for name in sorted(_FAST_OPTIONS - {"kernel"}):
                if getattr(self, name) != field_default(EnvelopeBPConfig, name):
                    _fail('needs kernel = "fast"', name)
        _float_field(self, "gate_gap", lambda v: v >= 0, "gate_gap >= 0")
        _float_field(self, "gate_prune", lambda v: 0 <= v < 0.5, "0 <= gate_prune < 0.5")
        _float_field(self, "gate_time_limit", lambda v: v > 0, "gate_time_limit > 0")
        if self.gate_gap == 0:
            for name in ("gate_prune", "gate_time_limit"):
                if getattr(self, name) != field_default(EnvelopeBPConfig, name):
                    _fail("only used with gate_gap > 0", name)
        elif self.edge_weight != "neg_log":
            _fail("the gate needs edge_weight = 'neg_log' (non-negative weights)", "gate_gap")
        if self.x_rematch and self.edge_weight != "neg_log":
            _fail("the rematch reweights -ln q edges: needs edge_weight = 'neg_log'", "x_rematch")
        if self.parallel_merge != "xor" and (self.x_rematch or self.gate_gap > 0):
            _fail(
                'x_rematch and gate_gap use the XOR merge only (parallel_merge = "xor")',
                "parallel_merge",
            )

    def to_dict(self) -> dict[str, Any]:
        """Normalized table without the options that ``mode`` does not use (nor the newer
        options at their defaults, ``_ENVELOPE_BP_OMIT_AT_DEFAULT``)."""
        skip = set(self.inapplicable_keys(self.mode))
        skip.update(
            name
            for name in _ENVELOPE_BP_OMIT_AT_DEFAULT
            if getattr(self, name) == field_default(EnvelopeBPConfig, name)
        )
        return {k: v for k, v in DecoderBase.to_dict(self).items() if k not in skip}


DecoderConfig = (
    EnvelopeMLEConfig
    | AverageMLEConfig
    | EnvelopeMatchingConfig
    | MarginalMatchingConfig
    | NaiveMatchingConfig
    | EnvelopeBPConfig
)

DECODER_CONFIGS: Mapping[DecoderType, type[DecoderConfig]] = MappingProxyType(
    {
        DecoderType.ENVELOPE_MLE: EnvelopeMLEConfig,
        DecoderType.AVERAGE_MLE: AverageMLEConfig,
        DecoderType.ENVELOPE_MATCHING: EnvelopeMatchingConfig,
        DecoderType.MARGINAL_MATCHING: MarginalMatchingConfig,
        DecoderType.NAIVE_MATCHING: NaiveMatchingConfig,
        DecoderType.ENVELOPE_BP: EnvelopeBPConfig,
    }
)
