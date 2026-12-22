"""Config schema ``atomloss/1``: one frozen value object per section of a config file.

``atomloss.config.loader`` turns TOML (or a plain dict) into these classes and ``Config.to_dict``
turns them back into the normalized dict that results store and hashes cover. Single-field rules
live in each ``__post_init__``, so configs built in Python are validated too; rules that span
sections live in ``Config.__post_init__``. Errors are ``ConfigError`` with a dotted key path.

This module is stdlib-only (plus the stdlib-only ``atomloss.circuits.spec``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, NoReturn

from atomloss.circuits.spec import CircuitSpec, NoiseRates
from atomloss.config.enums import (
    Basis,
    DecoderType,
    Envelope,
    EnvelopeBPMode,
    Experiment,
    Order,
    PatternType,
    Side,
    Variant,
)
from atomloss.config.expand import Point, expand_points

if TYPE_CHECKING:
    from atomloss.config.decoders import DecoderBase, DecoderConfig

SCHEMA = "atomloss/1"

# Enums written by their (lower-case) value; all others are written by member name.
ENUMS_BY_VALUE: frozenset[type[Enum]] = frozenset({Envelope, DecoderType, EnvelopeBPMode})

DECODER_LABEL = re.compile(r"[a-z][a-z0-9_]*")
# Detector and observable tags emitted by atomloss.circuits: "{basis}_{patch}".
TAG = re.compile(r"([XZ])_(0|[1-9][0-9]*)")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
# [noise] multipliers of Pauli channels (the others are loss, idle loss and herald flips).
PAULI_NOISE_FIELDS = ("reset", "gate1", "gate2", "measure", "idle_pauli")
# The Pauli channels the circuits actually contain: their CSS schedules have no one-qubit gates,
# so gate1 never adds noise.
CIRCUIT_PAULI_FIELDS = ("reset", "gate2", "measure", "idle_pauli")

# One basis per patch; TELEPORTATION always uses its protocol's bases.
DEFAULT_BASES: Mapping[Experiment, tuple[Basis, ...]] = {
    Experiment.MEMORY: (Basis.Z,),
    Experiment.TRANSVERSAL_CNOT: (Basis.Z, Basis.Z),
    Experiment.TELEPORTATION: (Basis.Z, Basis.X, Basis.Z),
}


class ConfigError(ValueError):
    """An invalid configuration entry. ``path`` is the key path, e.g. ``("decoders", "mle")``."""

    def __init__(self, reason: str, path: str | Iterable[str] = ()) -> None:
        keys = tuple(path.split(".")) if isinstance(path, str) else tuple(path)
        self.reason = reason
        self.path: tuple[str, ...] = tuple(k for k in keys if k)
        super().__init__(reason, self.path)

    @property
    def key(self) -> str:
        """Dotted key path (empty for whole-file errors)."""
        return ".".join(self.path)

    def __str__(self) -> str:
        return f"{self.key}: {self.reason}" if self.path else self.reason

    def within(self, *prefix: str) -> ConfigError:
        """The same error with ``prefix`` prepended to its key path."""
        return ConfigError(self.reason, (*prefix, *self.path))


class ConfigWarning(UserWarning):
    """A config that is valid but probably not what was intended."""


class FrozenMap[K, V](Mapping[K, V]):
    """Immutable, hashable mapping that keeps insertion order (compares equal to dicts)."""

    __slots__ = ("_data", "_hash")

    def __init__(self, data: Mapping[K, V] | Iterable[tuple[K, V]] = ()) -> None:
        self._data: dict[K, V] = dict(data)
        self._hash: int | None = None

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __hash__(self) -> int:
        if self._hash is None:
            self._hash = hash(frozenset(self._data.items()))
        return self._hash

    def __repr__(self) -> str:
        return f"FrozenMap({self._data!r})"

    def __reduce__(self) -> tuple[type[FrozenMap[K, V]], tuple[dict[K, V]]]:
        return (type(self), (self._data,))


# ---------------------------------------------------------------------------------------------
# Helpers shared with decoders.py and loader.py


def enum_token(member: Enum) -> str:
    """The config spelling of an enum member: its value for ENUMS_BY_VALUE, else its name."""
    return member.value if type(member) in ENUMS_BY_VALUE else member.name


def dump_value(value: Any, key_prefix: str = "") -> Any:
    """Normalize a field value to JSON/TOML-safe data (enums -> tokens, tuples -> lists, ...)."""
    if isinstance(value, Enum):
        return enum_token(value)
    if isinstance(value, bool | int | float | str):
        return value
    if isinstance(value, frozenset):
        members = list(value)
        if members and isinstance(members[0], Enum):
            return [enum_token(m) for m in type(members[0]) if m in value]
        return sorted(dump_value(m) for m in members)
    if isinstance(value, tuple | list):
        return [dump_value(v) for v in value]
    if isinstance(value, Mapping):
        return {
            (f"{key_prefix}{k}" if isinstance(k, int) else str(k)): dump_value(v)
            for k, v in value.items()
        }
    if is_dataclass(value) and not isinstance(value, type):
        to_dict = getattr(value, "to_dict", None)
        return to_dict() if to_dict is not None else dump_fields(value)
    raise TypeError(f"cannot serialize {type(value).__name__} in a config")


def dump_fields(obj: Any, skip: Iterable[str] = ()) -> dict[str, Any]:
    """{field name: normalized value} of a dataclass instance, in declaration order."""
    skipped = set(skip)
    return {
        f.name: dump_value(getattr(obj, f.name), f.metadata.get("key_prefix", ""))
        for f in fields(obj)
        if f.name not in skipped
    }


def field_default(cls: type, name: str) -> Any:
    """Default value of dataclass field ``name`` of ``cls``."""
    f = cls.__dataclass_fields__[name]
    return f.default if f.default_factory is MISSING else f.default_factory()


def _set(obj: object, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


def _fail(reason: str, *path: str) -> NoReturn:
    raise ConfigError(reason, path)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_int(value: Any, path: tuple[str, ...], minimum: int) -> None:
    if not _is_int(value):
        _fail(f"expected an integer, got {value!r}", *path)
    if value < minimum:
        _fail(f"must be >= {minimum}, got {value}", *path)


def finite_float(value: Any, path: Iterable[str] = ()) -> float:
    """``value`` as a finite float: ints are accepted, bool/NaN/inf rejected, -0.0 becomes 0.0.

    Normalizing here keeps equal configs equal in their hashes (``1`` and ``1.0``, ``-0.0`` and
    ``0.0`` give the same canonical JSON).
    """
    keys = tuple(path)
    if isinstance(value, bool) or not isinstance(value, int | float):
        _fail(f"expected a finite number, got {value!r}", *keys)
    try:
        number = float(value)
    except OverflowError:
        _fail("expected a finite number, got an integer too large for a float", *keys)
    if not math.isfinite(number):
        _fail(f"expected a finite number, got {value!r}", *keys)
    return number + 0.0


def _float_field(obj: object, name: str, minimum: float, *, strict: bool = False) -> None:
    """Validate float field ``name`` of ``obj`` (>= or > ``minimum``) and store it normalized."""
    value = finite_float(getattr(obj, name), (name,))
    if value < minimum or (strict and value == minimum):
        _fail(f"must be {'>' if strict else '>='} {minimum:g}, got {value!r}", name)
    _set(obj, name, value)


def as_tuple(value: Any, path: Iterable[str] = ()) -> tuple[Any, ...]:
    """A list/tuple field value as a tuple (rejects strings, sets and other iterables)."""
    if not isinstance(value, list | tuple):
        _fail(f"expected a list, got {value!r}", *path)
    return tuple(value)


def _check_enum(obj: object, name: str, kind: type[Enum]) -> None:
    value = getattr(obj, name)
    if not isinstance(value, kind):
        _fail(f"expected a {kind.__name__} member, got {value!r}", name)


def _check_inapplicable(obj: object, inapplicable: Mapping[str, str]) -> None:
    """Fields that do not apply to this instance must keep their defaults."""
    for name, reason in inapplicable.items():
        if getattr(obj, name) != field_default(type(obj), name):
            _fail(reason, name)


def check_distance(variant: Variant, d: int, *path: str) -> None:
    """Planar variants need odd d >= 3, the toric variant even d >= 4."""
    if variant.is_toric:
        if d % 2 or d < 4:
            _fail(f"{variant.name} needs even d >= 4, got {d}", *path)
    elif not d % 2 or d < 3:
        _fail(f"{variant.name} needs odd d >= 3, got {d}", *path)


def parse_tag(tag: str) -> tuple[Basis, int] | None:
    """``"Z_1"`` -> ``(Basis.Z, 1)``; None if ``tag`` is not a detector/observable tag."""
    match = TAG.fullmatch(tag)
    return None if match is None else (Basis(match.group(1)), int(match.group(2)))


# ---------------------------------------------------------------------------------------------
# Sections


@dataclass(frozen=True, slots=True, kw_only=True)
class Meta:
    """[meta]: descriptive only; never hashed."""

    name: str = ""  # the loader fills in the file stem when loading a path
    description: str = ""
    tags: Mapping[str, str | int | float | bool] = field(default_factory=FrozenMap)

    def __post_init__(self) -> None:
        for name in ("name", "description"):
            if not isinstance(getattr(self, name), str):
                _fail(f"expected a string, got {getattr(self, name)!r}", name)
        if not isinstance(self.tags, Mapping):
            _fail(f"expected a table, got {self.tags!r}", "tags")
        _set(self, "tags", FrozenMap(self.tags))
        for key, value in self.tags.items():
            if not isinstance(key, str) or not key:
                _fail("tag names must be non-empty strings", "tags")
            if not isinstance(value, str | int | float | bool):
                _fail(f"expected a string, number or bool, got {value!r}", "tags", key)
            if isinstance(value, float) and not math.isfinite(value):
                _fail(f"must be finite, got {value!r}", "tags", key)


@dataclass(frozen=True, slots=True, kw_only=True)
class CodeSpec:
    """[code]: which surface-code circuit to build."""

    variant: Variant
    experiment: Experiment = Experiment.MEMORY
    # One basis per patch; () -> DEFAULT_BASES[experiment] (an explicit [] is rejected on load).
    bases: tuple[Basis, ...] = field(default=(), metadata={"non_empty": True})
    rounds_per_distance: int = 3  # rounds = rounds_per_distance * d (TELEPORTATION: d cycles)
    x_order: tuple[Order, ...] = (Order.N0,)  # round r uses x_order[r % len]; init uses [0]
    z_order: tuple[Order, ...] = (Order.Z0,)
    cnot_pairs: tuple[tuple[int, int], ...] = ((0, 1),)  # (control, target); TRANSVERSAL_CNOT
    refill: Literal["UPON_MEASUREMENT"] = "UPON_MEASUREMENT"

    @staticmethod
    def inapplicable_keys(experiment: Experiment) -> dict[str, str]:
        """Keys that must not be given for ``experiment`` -> reason."""
        out: dict[str, str] = {}
        if experiment is not Experiment.TRANSVERSAL_CNOT:
            out["cnot_pairs"] = "only allowed for experiment TRANSVERSAL_CNOT"
        if experiment is Experiment.TELEPORTATION:
            out["bases"] = "not allowed for TELEPORTATION: the protocol fixes its bases (Z, X, Z)"
            out["rounds_per_distance"] = "not allowed for TELEPORTATION: it runs d cycles"
        return out

    def __post_init__(self) -> None:
        _check_enum(self, "variant", Variant)
        _check_enum(self, "experiment", Experiment)
        default_bases = DEFAULT_BASES[self.experiment]
        _set(self, "bases", as_tuple(self.bases, ("bases",)) or default_bases)
        _set(self, "x_order", as_tuple(self.x_order, ("x_order",)))
        _set(self, "z_order", as_tuple(self.z_order, ("z_order",)))
        pairs = as_tuple(self.cnot_pairs, ("cnot_pairs",))
        _set(self, "cnot_pairs", tuple(as_tuple(pair, ("cnot_pairs",)) for pair in pairs))
        inapplicable = self.inapplicable_keys(self.experiment)
        if "bases" in inapplicable and self.bases != default_bases:
            _fail(inapplicable["bases"], "bases")
        _check_inapplicable(self, {k: v for k, v in inapplicable.items() if k != "bases"})

        for name, kind in (("bases", Basis), ("x_order", Order), ("z_order", Order)):
            for i, value in enumerate(getattr(self, name)):
                if not isinstance(value, kind):
                    _fail(f"expected a {kind.__name__}, got {value!r}", f"{name}[{i}]")
        if self.experiment is Experiment.MEMORY and len(self.bases) != 1:
            _fail(f"MEMORY takes exactly one basis, got {len(self.bases)}", "bases")
        if self.experiment is Experiment.TRANSVERSAL_CNOT and len(self.bases) < 2:
            _fail("TRANSVERSAL_CNOT needs one basis per patch (at least 2)", "bases")
        _check_int(self.rounds_per_distance, ("rounds_per_distance",), 1)
        for name in ("x_order", "z_order"):
            if not getattr(self, name):
                _fail("must be a non-empty list of orders", name)
        if self.experiment is Experiment.TRANSVERSAL_CNOT:
            self._check_cnot_pairs()
        if self.refill != "UPON_MEASUREMENT":
            _fail(f"only 'UPON_MEASUREMENT' is supported, got {self.refill!r}", "refill")

    def _check_cnot_pairs(self) -> None:
        if not self.cnot_pairs:
            _fail("must list at least one (control, target) pair", "cnot_pairs")
        n = len(self.bases)
        for pair in self.cnot_pairs:
            if len(pair) != 2 or not all(_is_int(q) and 0 <= q < n for q in pair):
                _fail(f"pair {list(pair)} must hold two patch indices in [0, {n})", "cnot_pairs")
            if pair[0] == pair[1]:
                _fail(f"pair {list(pair)} acts on a single patch", "cnot_pairs")
        if len(set(self.cnot_pairs)) != len(self.cnot_pairs):
            pairs = [list(pair) for pair in self.cnot_pairs]
            _fail(f"pairs must be unique, got {pairs}", "cnot_pairs")

    @property
    def num_patches(self) -> int:
        return len(self.bases)

    def rounds(self, d: int) -> int:
        """Syndrome-extraction rounds (TELEPORTATION: cycles) at distance ``d``."""
        return d if self.experiment is Experiment.TELEPORTATION else self.rounds_per_distance * d

    def to_dict(self) -> dict[str, Any]:
        return dump_fields(self, skip=self.inapplicable_keys(self.experiment))


@dataclass(frozen=True, slots=True, kw_only=True)
class SweepSpec:
    """[sweep]: points are distances x p in listed order; p_index is the position in ``p``."""

    distances: tuple[int, ...]
    p: tuple[float, ...]

    def __post_init__(self) -> None:
        distances = as_tuple(self.distances, ("distances",))
        for i, d in enumerate(distances):
            _check_int(d, (f"distances[{i}]",), 3)
        ps = tuple(finite_float(p, (f"p[{i}]",)) for i, p in enumerate(as_tuple(self.p, ("p",))))
        for i, p in enumerate(ps):
            if p <= 0.0:
                _fail(f"must be > 0, got {p!r}", f"p[{i}]")
            if p > 0.5:
                _fail(f"must be <= 0.5, got {p!r}", f"p[{i}]")
        for name, values in (("distances", distances), ("p", ps)):
            if not values:
                _fail("must be a non-empty list", name)
            if len(set(values)) != len(values):
                _fail(f"entries must be unique, got {list(values)}", name)
        _set(self, "distances", distances)
        _set(self, "p", ps)


@dataclass(frozen=True, slots=True, kw_only=True)
class PatternSpec:
    """[sampling.patterns]: how loss patterns are drawn."""

    type: PatternType = PatternType.BERNOULLI
    count: int = 0  # FIXED_COUNT: loss events per pattern, drawn uniformly
    positions: tuple[int, ...] = ()  # FIXED_POSITION: loss events lost in every pattern (sorted)

    @staticmethod
    def inapplicable_keys(kind: PatternType) -> dict[str, str]:
        """Keys that must not be given for pattern type ``kind`` -> reason."""
        out: dict[str, str] = {}
        if kind is not PatternType.FIXED_COUNT:
            out["count"] = "only allowed for type FIXED_COUNT"
        if kind is not PatternType.FIXED_POSITION:
            out["positions"] = "only allowed for type FIXED_POSITION"
        return out

    def __post_init__(self) -> None:
        _check_enum(self, "type", PatternType)
        positions = as_tuple(self.positions, ("positions",))
        for i, pos in enumerate(positions):
            _check_int(pos, (f"positions[{i}]",), 0)
        if len(set(positions)) != len(positions):
            _fail(f"entries must be unique, got {list(positions)}", "positions")
        _set(self, "positions", tuple(sorted(positions)))
        _check_inapplicable(self, self.inapplicable_keys(self.type))
        kind = self.type
        if kind is PatternType.FIXED_COUNT and (not _is_int(self.count) or self.count < 1):
            _fail("required for FIXED_COUNT: an integer >= 1", "count")
        if kind is PatternType.FIXED_POSITION and not self.positions:
            _fail("required for FIXED_POSITION: a non-empty list of event indices", "positions")

    def to_dict(self) -> dict[str, Any]:
        return dump_fields(self, skip=self.inapplicable_keys(self.type))


@dataclass(frozen=True, slots=True, kw_only=True)
class SamplingSpec:
    """[sampling]: everything that, with the physics, fixes the sample stream."""

    seed: int  # root of every block seed; required
    shots_per_pattern: int = 1  # m: shots sharing one loss pattern
    block_patterns: int = 4096  # patterns per RNG block (the unit of seeding)
    patterns: PatternSpec = field(default_factory=PatternSpec)

    def __post_init__(self) -> None:
        _check_int(self.seed, ("seed",), 0)
        if self.seed >= 2**63:
            _fail(f"must be < 2**63, got {self.seed}", "seed")
        _check_int(self.shots_per_pattern, ("shots_per_pattern",), 1)
        _check_int(self.block_patterns, ("block_patterns",), 1)
        if not isinstance(self.patterns, PatternSpec):
            _fail(f"expected a PatternSpec, got {self.patterns!r}", "patterns")


@dataclass(frozen=True, slots=True, kw_only=True)
class StoppingSpec:
    """[stopping]: per-decoder stopping rule; all counts are shots."""

    min_errors: int = 300  # stop at a loop boundary once errors >= min_errors ...
    min_loops: int = 1  # ... and at least min_loops loops ran
    first_loop_shots: int = 20000
    growth: float = 1.5  # loop k+1 = min(int(loop k * growth), max_loop_shots); loop 0 uncapped
    max_loop_shots: int = 40000
    max_shots: int = 100_000_000  # guard: total shots per point
    max_seconds: float = 0.0  # guard: wall time per point; 0 = off

    def __post_init__(self) -> None:
        _check_int(self.min_errors, ("min_errors",), 0)
        _check_int(self.min_loops, ("min_loops",), 1)
        _check_int(self.first_loop_shots, ("first_loop_shots",), 1)
        _float_field(self, "growth", 1.0)
        _check_int(self.max_loop_shots, ("max_loop_shots",), 1)
        _check_int(self.max_shots, ("max_shots",), 1)
        _float_field(self, "max_seconds", 0.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class AblationSpec:
    """[ablation]: physics switches for ablation studies (hashed)."""

    loss_on_data: bool = True
    loss_on_ancilla: bool = True
    exclude_boundary_loss: frozenset[Side] = frozenset()
    x_error_instead_of_depolarize: bool = False
    noiseless_init: bool = False
    noiseless_final_round: bool = False
    pauli_free_sampling: bool = False  # sampler only: no Pauli noise, loss and heralds kept

    def __post_init__(self) -> None:
        sides = self.exclude_boundary_loss
        if not isinstance(sides, list | tuple | set | frozenset):
            _fail(f"expected a list of sides, got {sides!r}", "exclude_boundary_loss")
        for side in sides:
            if not isinstance(side, Side):
                _fail(f"expected a Side, got {side!r}", "exclude_boundary_loss")
        _set(self, "exclude_boundary_loss", frozenset(sides))
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name != "exclude_boundary_loss" and not isinstance(value, bool):
                _fail(f"expected a bool, got {value!r}", f.name)


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeSpec:
    """[runtime]: execution settings; never hashed, the CLI may override them."""

    workers: int = 0  # 0 = auto
    chunk_seconds: float = 30.0  # target duration of one worker task
    save_shots: bool = False
    save_syndromes: bool = False
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        _check_int(self.workers, ("workers",), 0)
        _float_field(self, "chunk_seconds", 0.0, strict=True)
        for name in ("save_shots", "save_syndromes"):
            if not isinstance(getattr(self, name), bool):
                _fail(f"expected a bool, got {getattr(self, name)!r}", name)
        if self.log_level not in LOG_LEVELS:
            _fail(f"must be one of {', '.join(LOG_LEVELS)}, got {self.log_level!r}", "log_level")


# ---------------------------------------------------------------------------------------------
# Config

_SECTION_TYPES: Mapping[str, type] = {
    "meta": Meta,
    "code": CodeSpec,
    "noise": NoiseRates,
    "sweep": SweepSpec,
    "sampling": SamplingSpec,
    "stopping": StoppingSpec,
    "ablation": AblationSpec,
    "runtime": RuntimeSpec,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class Config:
    """A complete ``atomloss/1`` config. ``noise`` holds multipliers of the sweep parameter p."""

    meta: Meta = field(default_factory=Meta)
    code: CodeSpec
    noise: NoiseRates
    sweep: SweepSpec
    sampling: SamplingSpec
    stopping: StoppingSpec = field(default_factory=StoppingSpec)
    ablation: AblationSpec = field(default_factory=AblationSpec)
    decoders: Mapping[str, DecoderConfig]  # label -> config, insertion order kept
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)

    def __post_init__(self) -> None:
        for name, kind in _SECTION_TYPES.items():
            if not isinstance(getattr(self, name), kind):
                _fail(f"expected a {kind.__name__}, got {getattr(self, name)!r}", name)
        if not isinstance(self.decoders, Mapping):
            _fail(f"expected a table of decoders, got {self.decoders!r}", "decoders")
        _set(self, "decoders", FrozenMap(self.decoders))
        for i, d in enumerate(self.sweep.distances):
            check_distance(self.code.variant, d, "sweep", f"distances[{i}]")
        self._check_noise()
        self._check_decoders()

    def _check_noise(self) -> None:
        rates = {
            f.name: finite_float(getattr(self.noise, f.name), ("noise", f.name))
            for f in fields(self.noise)
        }
        for name, value in rates.items():
            if value < 0.0:
                _fail(f"must be >= 0, got {value!r}", "noise", name)
        if not any(rates.values()):
            _fail("at least one multiplier must be > 0", "noise")
        p_max = max(self.sweep.p)
        for name in ("reset", "measure"):  # emitted as DEPOLARIZE1(1.5 * rate)
            if 1.5 * p_max * rates[name] > 0.75:
                reason = f"1.5 * max(p) * {name} = {1.5 * p_max * rates[name]:.6g} exceeds 0.75"
                _fail(reason, "noise", name)
        for name, value in rates.items():
            if p_max * value > 0.5:
                _fail(f"max(p) * {name} = {p_max * value:.6g} exceeds 0.5", "noise", name)
        _set(self, "noise", NoiseRates(**rates))  # ints -> floats, -0.0 -> 0.0 (stable hashes)

    def _check_decoders(self) -> None:
        from atomloss.config.decoders import DecoderBase, EnvelopeMatchingConfig, MilpParams

        if not self.decoders:
            _fail("at least one [decoders.<label>] table is required", "decoders")
        for label, decoder in self.decoders.items():
            if not isinstance(label, str) or not DECODER_LABEL.fullmatch(label):
                reason = "invalid label: use lower-case letters, digits and '_' (letter first)"
                _fail(reason, "decoders", str(label))
            if not isinstance(decoder, DecoderBase):
                _fail(f"expected a decoder config, got {type(decoder).__name__}", "decoders", label)
            self._check_tags(label, decoder)
            if isinstance(decoder, EnvelopeMatchingConfig):
                for d in decoder.weights:
                    check_distance(self.code.variant, d, "decoders", label, "weights", f"d{d}")
            if isinstance(decoder, MilpParams) and not any(
                getattr(self.noise, name) for name in CIRCUIT_PAULI_FIELDS
            ):
                reason = (
                    f"{decoder.type.value} needs Pauli noise, but every Pauli multiplier of the "
                    f"circuit ({', '.join(CIRCUIT_PAULI_FIELDS)}; gate1 has no one-qubit gates to "
                    "act on) is 0: its MILP is infeasible on any "
                    "syndrome that loss alone cannot explain, and its naive-matching fallback has "
                    "no graph. Add a tiny regulariser, e.g. 1e-8 (as the paper's pure-loss "
                    "configs do)"
                )
                _fail(reason, "decoders", label)

    def _check_tags(self, label: str, decoder: DecoderBase) -> None:
        """Detector/observable tags ("{basis}_{patch}") must name existing patches and fit the
        decoder: the observable is measured in its patch's basis, the detectors include ones of
        that basis, and Envelope-Matching sees detectors of a single basis (one matching graph).
        Envelope-BP matches on ``matching_detectors``: detectors of the observable's basis, among
        those the decoder sees, and a named observable's own tag among them.
        """
        from atomloss.config.decoders import EnvelopeBPConfig, EnvelopeMatchingConfig

        path = ("decoders", label)
        detector_bases = {
            self._parse_tag(tag, *path, f"detectors[{i}]")[0]
            for i, tag in enumerate(decoder.detectors)
        }
        matching_bases: set[Basis] = set()
        if isinstance(decoder, EnvelopeBPConfig):
            matching_bases = {
                self._parse_tag(tag, *path, f"matching_detectors[{i}]")[0]
                for i, tag in enumerate(decoder.matching_detectors)
            }
            outside = sorted(set(decoder.matching_detectors) - set(decoder.detectors))
            if decoder.detectors and outside:
                reason = (
                    f"{outside} are not among the decoder's detectors {list(decoder.detectors)}"
                )
                _fail(reason, *path, "matching_detectors")
        if isinstance(decoder, EnvelopeMatchingConfig) and len(detector_bases) != 1:
            reason = (
                "Envelope-Matching needs detectors of a single basis, e.g. ['Z_0'] "
                f"(got {list(decoder.detectors) or 'all detectors'})"
            )
            _fail(reason, *path, "detectors")
        basis: Basis | None = None
        if decoder.observable:
            basis, patch = self._parse_tag(decoder.observable, *path, "observable")
            measured = self.code.bases[patch]
            if basis is not measured:
                reason = (
                    f"patch {patch} is measured in {measured.name}: use '{measured.name}_{patch}'"
                )
                _fail(reason, *path, "observable")
        elif self.code.experiment is Experiment.TRANSVERSAL_CNOT:
            reason = "required for TRANSVERSAL_CNOT (one observable per patch), e.g. 'Z_1'"
            _fail(reason, *path, "observable")
        elif self.code.experiment is Experiment.MEMORY:
            basis = self.code.bases[0]
        if basis is not None and detector_bases and basis not in detector_bases:
            reason = f"selects no {basis.name} detectors, the only ones that flag the observable"
            _fail(reason, *path, "detectors")
        if basis is not None and matching_bases and basis not in matching_bases:
            reason = f"selects no {basis.name} detectors, the only ones that flag the observable"
            _fail(reason, *path, "matching_detectors")
        if (
            isinstance(decoder, EnvelopeBPConfig)
            and decoder.observable
            and decoder.observable not in decoder.matching_detectors
        ):
            # e.g. observable 'Z_1' with the default ['Z_0']: decodes patch 1 on patch 0's graph
            reason = (
                f"the observable {decoder.observable!r} is predicted from the matching graph, "
                f"but {list(decoder.matching_detectors)} does not select its detectors: set "
                f"matching_detectors = [{decoder.observable!r}] (the default is ['Z_0'])"
            )
            _fail(reason, *path, "matching_detectors")

    def _parse_tag(self, tag: str, *path: str) -> tuple[Basis, int]:
        parsed = parse_tag(tag)
        if parsed is None:
            _fail(f"expected a tag like 'Z_0' ({{X|Z}}_{{patch}}), got {tag!r}", *path)
        if parsed[1] >= self.code.num_patches:
            _fail(f"no patch {parsed[1]}: the circuit has {self.code.num_patches}", *path)
        return parsed

    # -- derived views ----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Normalized dict with every default filled in; JSON- and TOML-safe."""
        return {
            "schema": SCHEMA,
            "meta": dump_fields(self.meta),
            "code": self.code.to_dict(),
            "noise": dump_fields(self.noise),
            "sweep": dump_fields(self.sweep),
            "sampling": dump_fields(self.sampling),
            "stopping": dump_fields(self.stopping),
            "ablation": dump_fields(self.ablation),
            "decoders": {label: dec.to_dict() for label, dec in self.decoders.items()},
            "runtime": dump_fields(self.runtime),
        }

    def circuit_spec(self) -> CircuitSpec:
        """What to build: [code] merged with the circuit-level [ablation] switches."""
        code, ablation = self.code, self.ablation
        return CircuitSpec(
            variant=code.variant,
            experiment=code.experiment,
            bases=code.bases,
            rounds_per_distance=code.rounds_per_distance,
            x_order=code.x_order,
            z_order=code.z_order,
            cnot_pairs=code.cnot_pairs,
            loss_on_data=ablation.loss_on_data,
            loss_on_ancilla=ablation.loss_on_ancilla,
            exclude_boundary_loss=ablation.exclude_boundary_loss,
            x_error_instead_of_depolarize=ablation.x_error_instead_of_depolarize,
            noiseless_init=ablation.noiseless_init,
            noiseless_final_round=ablation.noiseless_final_round,
        )

    def points(self) -> tuple[Point, ...]:
        """Sweep points, distances x p in listed order, with absolute noise rates."""
        return expand_points(self.sweep.distances, self.sweep.p, self.noise)
