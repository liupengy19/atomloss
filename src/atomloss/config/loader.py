"""Strict TOML/dict -> Config loader, and the reverse (``dump_toml``, ``save_config``).

Rules: unknown keys are errors at every level (with a spelling suggestion); int fields reject
bool; float fields accept int and reject NaN/inf; enums are matched exactly (Envelope and
DecoderType by their lower-case value, all others by member name); lists become tuples; a
missing required key is an error. Conversion is driven by the dataclass annotations, so a new
field only needs to be declared in ``schema.py`` / ``decoders.py``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import os
import re
import tomllib
import types
import typing
import warnings
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from pathlib import Path
from typing import Any, Literal, cast

from atomloss.circuits.spec import NoiseRates
from atomloss.config.decoders import (
    DECODER_CONFIGS,
    DecoderConfig,
    EnvelopeBPConfig,
    detector_bases,
)
from atomloss.config.enums import DecoderType, EnvelopeBPMode, Experiment, Variant
from atomloss.config.schema import (
    SCHEMA,
    AblationSpec,
    CodeSpec,
    Config,
    ConfigError,
    ConfigWarning,
    Meta,
    PatternSpec,
    RuntimeSpec,
    SamplingSpec,
    StoppingSpec,
    SweepSpec,
    enum_token,
    field_default,
)

KeyPath = tuple[str, ...]

_TYPE_NAMES: Mapping[Any, str] = {
    str: "a string",
    int: "an integer",
    float: "a number",
    bool: "a bool",
}

SECTIONS: Mapping[str, type] = {
    "meta": Meta,
    "code": CodeSpec,
    "noise": NoiseRates,
    "sweep": SweepSpec,
    "sampling": SamplingSpec,
    "stopping": StoppingSpec,
    "ablation": AblationSpec,
    "runtime": RuntimeSpec,
}
TOP_LEVEL_KEYS = ("schema", *SECTIONS, "decoders")

# Sections whose applicable keys depend on another field: class -> (field, inapplicable keys).
_DISCRIMINATORS: Mapping[type, tuple[str, Callable[[Any], dict[str, str]]]] = {
    CodeSpec: ("experiment", CodeSpec.inapplicable_keys),
    PatternSpec: ("type", PatternSpec.inapplicable_keys),
    EnvelopeBPConfig: ("mode", EnvelopeBPConfig.inapplicable_keys),
}


def load_config(src: str | os.PathLike[str] | Mapping[str, Any]) -> Config:
    """Load and validate a config from a TOML file or an already-parsed dict.

    When loading a file without ``meta.name``, the name defaults to the file stem.
    Raises ConfigError (a ValueError) whose message starts with the offending key path.
    """
    if isinstance(src, Mapping):
        return _warn_suspicious(config_from_dict(src))
    path = Path(src)
    with path.open("rb") as f:
        try:
            raw = tomllib.load(f)
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"invalid TOML: {exc}") from exc
    cfg = config_from_dict(raw)
    if not cfg.meta.name:
        cfg = dataclasses.replace(cfg, meta=dataclasses.replace(cfg.meta, name=path.stem))
    return _warn_suspicious(cfg)


def config_from_dict(raw: Mapping[str, Any]) -> Config:
    """Build a Config from a parsed TOML document (no file-name defaults, no warnings)."""
    if not isinstance(raw, Mapping):
        raise ConfigError(f"expected a table at the top level, got {_describe(raw)}")
    _expect_table(raw, ())
    if "schema" not in raw:
        raise ConfigError(f"missing required key; expected schema = {SCHEMA!r}", "schema")
    if raw["schema"] != SCHEMA:
        raise ConfigError(f"unsupported schema {raw['schema']!r}; expected {SCHEMA!r}", "schema")
    _check_keys(raw, (), TOP_LEVEL_KEYS)
    sections = {
        name: build_section(cls, raw.get(name, {}), (name,)) for name, cls in SECTIONS.items()
    }
    decoders = _build_decoders(raw.get("decoders"), ("decoders",))
    return _construct(Config, {**sections, "decoders": decoders}, ())


def dump_toml(cfg: Config) -> str:
    """The normalized config as TOML text.

    Sections and decoder tables become ``[headers]``; arrays and leaf tables (tags, weights,
    gurobi_params, patterns) stay inline. Scalars are formatted by tomli_w.
    """
    return "\n".join(_toml_lines(cfg.to_dict(), "")) + "\n"


def _toml_lines(table: Mapping[str, Any], name: str) -> list[str]:
    tables_only = all(isinstance(v, Mapping) for v in table.values())

    def is_header(value: Any) -> bool:
        return isinstance(value, Mapping) and (
            not name or tables_only or any(isinstance(v, Mapping) for v in value.values())
        )

    inline = [(k, v) for k, v in table.items() if not is_header(v)]
    lines = [f"[{name}]"] if name and (inline or not table) else []
    lines += [f"{toml_key(k)} = {toml_value(v)}" for k, v in inline]
    for key, value in table.items():
        if is_header(value):
            if lines:
                lines.append("")
            lines += _toml_lines(value, f"{name}.{toml_key(key)}" if name else toml_key(key))
    return lines


def toml_key(key: str) -> str:
    """``key`` as a TOML key: bare when it can be, else quoted."""
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else toml_value(key)


def toml_value(value: Any) -> str:
    """``value`` as a one-line TOML value (tables inline)."""
    if isinstance(value, Mapping):
        items = ", ".join(f"{toml_key(k)} = {toml_value(v)}" for k, v in value.items())
        return f"{{ {items} }}" if items else "{}"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(toml_value(v) for v in value) + "]"
    import tomli_w

    return tomli_w.dumps({"v": value})[len("v = ") : -1]


def save_config(cfg: Config, path: str | os.PathLike[str]) -> None:
    """Write ``dump_toml(cfg)`` to ``path`` atomically."""
    from atomloss.util.atomic import write_text_atomic

    write_text_atomic(path, dump_toml(cfg))


# ---------------------------------------------------------------------------------------------
# Tables


def build_section[T](cls: type[T], raw: Any, path: KeyPath, *, context: str = "") -> T:
    """Construct dataclass ``cls`` from table ``raw`` located at ``path``."""
    table = _expect_table(raw, path)
    init_fields = {f.name: f for f in dataclasses.fields(cast(Any, cls)) if f.init}
    _check_keys(table, path, tuple(init_fields), context=context)
    hints = _hints(cls)

    if cls in _DISCRIMINATORS:
        name, inapplicable_keys = _DISCRIMINATORS[cls]
        value = (
            _convert(table[name], hints[name], (*path, name))
            if name in table
            else field_default(cls, name)
        )
        inapplicable = inapplicable_keys(value)
        for key in table:
            if key in inapplicable:
                raise ConfigError(inapplicable[key], (*path, key))

    kwargs: dict[str, Any] = {}
    missing: list[str] = []
    for name, f in init_fields.items():
        if name in table:
            kwargs[name] = _convert(table[name], hints[name], (*path, name), f.metadata)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            missing.append(name)
    if len(missing) == 1:
        raise ConfigError("missing required key", (*path, missing[0]))
    if missing:
        raise ConfigError(f"missing required keys: {', '.join(missing)}", path)
    return _construct(cls, kwargs, path)


def _build_decoders(raw: Any, path: KeyPath) -> dict[str, DecoderConfig]:
    if raw is None or (isinstance(raw, Mapping) and not raw):
        raise ConfigError("at least one [decoders.<label>] table is required", path)
    out: dict[str, DecoderConfig] = {}
    for label, sub in _expect_table(raw, path).items():
        sub_path = (*path, label)
        table = _expect_table(sub, sub_path)
        if "type" not in table:
            choices = ", ".join(t.value for t in DecoderType)
            raise ConfigError(f"missing required key (one of {choices})", (*sub_path, "type"))
        kind = _convert(table["type"], DecoderType, (*sub_path, "type"))
        out[label] = build_section(
            DECODER_CONFIGS[kind], table, sub_path, context=f" for type {kind.value!r}"
        )
    return out


def _construct[T](cls: type[T], kwargs: dict[str, Any], path: KeyPath) -> T:
    try:
        return cls(**kwargs)
    except ConfigError as exc:
        raise exc.within(*path) from None
    except ValueError as exc:
        raise ConfigError(str(exc), path) from exc


def _expect_table(raw: Any, path: KeyPath) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"expected a table, got {_describe(raw)}", path)
    for key in raw:
        if not isinstance(key, str):
            raise ConfigError(f"keys must be strings, got {key!r}", path)
    return raw


def _check_keys(
    table: Mapping[str, Any], path: KeyPath, allowed: tuple[str, ...], *, context: str = ""
) -> None:
    for key in table:
        if key not in allowed:
            hint = did_you_mean(key, allowed) or context
            raise ConfigError(f"unknown key{hint}", (*path, key))


@functools.cache
def _hints(cls: type) -> dict[str, Any]:
    return typing.get_type_hints(cls)


# ---------------------------------------------------------------------------------------------
# Values


def _convert(value: Any, tp: Any, path: KeyPath, meta: Mapping[str, Any] | None = None) -> Any:
    """Convert a TOML value to the annotated field type ``tp`` (strictly)."""
    if tp is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"expected a bool, got {_describe(value)}", path)
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"expected an integer, got {_describe(value)}", path)
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"expected a number, got {_describe(value)}", path)
        try:
            number = float(value)
        except OverflowError:
            raise ConfigError(f"must be finite, got {_describe(value)}", path) from None
        if not math.isfinite(number):
            raise ConfigError(f"must be finite, got {value!r}", path)
        return number + 0.0  # -0.0 -> 0.0
    if tp is str:
        if not isinstance(value, str):
            raise ConfigError(f"expected a string, got {_describe(value)}", path)
        return value
    if isinstance(tp, type) and issubclass(tp, Enum):
        return _convert_enum(value, tp, path)
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return build_section(tp, value, path)

    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is Literal:
        if value not in args or not isinstance(value, str):
            choices = ", ".join(repr(a) for a in args)
            raise ConfigError(f"must be one of {choices}, got {_describe(value)}", path)
        return value
    if origin is types.UnionType:
        errors: list[ConfigError] = []
        for member in args:
            try:
                return _convert(value, member, path)
            except ConfigError as exc:
                errors.append(exc)
        for exc in errors:  # a member of the right type rejected the value itself
            if not exc.reason.startswith("expected"):
                raise exc
        names = [_TYPE_NAMES.get(a, getattr(a, "__name__", str(a))) for a in args]
        expected = ", ".join(names[:-1]) + f" or {names[-1]}" if len(names) > 1 else names[0]
        raise ConfigError(f"expected {expected}, got {_describe(value)}", path)
    if origin in (tuple, frozenset):
        if not isinstance(value, list | tuple):
            raise ConfigError(f"expected a list, got {_describe(value)}", path)
        if not value and (meta or {}).get("non_empty"):
            raise ConfigError("must be a non-empty list", path)
        if origin is tuple and not (len(args) == 2 and args[1] is Ellipsis):
            if len(value) != len(args):
                raise ConfigError(f"expected a list of {len(args)} items, got {len(value)}", path)
            item_types = args
        else:
            item_types = (args[0],) * len(value)
        pairs = enumerate(zip(value, item_types, strict=True))
        items = tuple(_convert(v, t, _indexed(path, i)) for i, (v, t) in pairs)
        if origin is tuple:
            return items
        if len(set(items)) != len(items):
            raise ConfigError(f"entries must be unique, got {list(value)}", path)
        return frozenset(items)
    if origin is Mapping:
        return _convert_mapping(value, args, path, (meta or {}).get("key_prefix", ""))
    raise TypeError(f"{'.'.join(path)}: unsupported field type {tp!r}")


def _convert_enum(value: Any, tp: type[Enum], path: KeyPath) -> Enum:
    if isinstance(value, tp):
        return value
    tokens = {enum_token(m): m for m in tp}
    if isinstance(value, str) and value in tokens:
        return tokens[value]
    choices = ", ".join(tokens)
    if not isinstance(value, str):
        raise ConfigError(f"expected one of {choices}, got {_describe(value)}", path)
    reason = (
        f"unknown {tp.__name__} {value!r}{did_you_mean(value, tuple(tokens))} (one of {choices})"
    )
    raise ConfigError(reason, path)


def _convert_mapping(
    value: Any, args: tuple[Any, ...], path: KeyPath, key_prefix: str
) -> dict[Any, Any]:
    key_type, value_type = args
    out: dict[Any, Any] = {}
    for key, item in _expect_table(value, path).items():
        sub_path = (*path, key)
        if key_type is int:
            match = re.fullmatch(rf"{re.escape(key_prefix)}(\d+)", key)
            if match is None:
                raise ConfigError(f"expected a key like '{key_prefix}5'", sub_path)
            parsed: Any = int(match.group(1))
            if parsed in out:
                raise ConfigError(f"duplicate key for {key_prefix}{parsed}", sub_path)
        else:
            if not key:
                raise ConfigError("keys must be non-empty", path)
            parsed = key
        out[parsed] = _convert(item, value_type, sub_path)
    return out


def _indexed(path: KeyPath, i: int) -> KeyPath:
    return (*path[:-1], f"{path[-1]}[{i}]") if path else (f"[{i}]",)


def did_you_mean(word: str, candidates: Iterable[str]) -> str:
    """``"; did you mean 'x'?"`` for the closest candidate (case-insensitive match first), or
    ``""``."""
    candidates = list(candidates)
    folded = [c for c in candidates if c.lower() == word.lower()]
    if not folded:
        import difflib

        folded = difflib.get_close_matches(word, candidates, n=1, cutoff=0.6)
    return f"; did you mean {folded[0]!r}?" if folded else ""


def _describe(value: Any) -> str:
    text = repr(value)
    return f"{type(value).__name__} {text if len(text) <= 40 else text[:37] + '...'}"


def _warn_suspicious(cfg: Config) -> Config:
    noise = cfg.noise
    if noise.herald_flip > 0 and noise.loss == 0 and noise.idle_loss == 0:
        warnings.warn(
            "noise.herald_flip > 0 but loss == idle_loss == 0: every herald is a false flag",
            ConfigWarning,
            stacklevel=3,
        )
    schedule = _long_loss_schedule(cfg.code) if noise.loss or noise.idle_loss else ""
    if schedule:
        for label, decoder in cfg.decoders.items():
            if decoder.type is DecoderType.ENVELOPE_MLE:
                warnings.warn(
                    f"decoders.{label}: Envelope-MLE on {schedule} exceeds its loss-pattern limit "
                    "(a lost atom stays lost for many rounds there: millions of pattern "
                    "combinations per measurement already at d = 3), so preparing the decoder "
                    "fails with PatternLimitError; use alternating CNOT orders (e.g. x_order = "
                    "['N0', 'N3'], z_order = ['Z0', 'Z3']) on SWAP / MIDSWAP, or another decoder",
                    ConfigWarning,
                    stacklevel=3,
                )
            elif isinstance(decoder, EnvelopeBPConfig) and _enumerates_patterns(
                decoder, max(cfg.sweep.distances)
            ):
                warnings.warn(
                    f"decoders.{label}: Envelope-BP mode '{decoder.mode.value}' enumerates the "
                    f"row patterns of every loss class, which exceeds the pattern limit on "
                    f"{schedule}, so preparing the decoder fails with PatternLimitError; use mode "
                    "'belief_matching' or alternating CNOT orders",
                    ConfigWarning,
                    stacklevel=3,
                )
    return cfg


def _enumerates_patterns(decoder: EnvelopeBPConfig, d_max: int) -> bool:
    """Envelope-BP modes that enumerate the row subsets of every loss class beyond the limit on
    the long-loss schedules: relay (classes over the decoder's detectors: both bases from d = 3
    on, a single-basis ``detectors`` filter from d = 5 on) and the class searches with the
    pattern objective (classes over the matching detectors, from d = 5 on)."""
    if decoder.mode is EnvelopeBPMode.RELAY:
        return len(detector_bases(decoder.detectors)) != 1 or d_max >= 5
    search = decoder.mode in (EnvelopeBPMode.ICM, EnvelopeBPMode.PRIOR_ICM)
    return search and decoder.icm_objective == "pattern" and d_max >= 5


def _long_loss_schedule(code: CodeSpec) -> str:
    """Describe ``code`` if Envelope-MLE is known to exceed its pattern limit on it (with loss),
    else "".

    Measured with ``atomloss.decoders.patterns.subset_counts`` for d = 3, 5, 7 and both
    envelopes: ROTATED memory and transversal CNOT (any orders), and SWAP / MIDSWAP memory and
    transversal CNOT with a CNOT order that never changes, need 4e6 to 1e26 subset combinations
    per measurement (limit 65536); alternating orders, METEOR, METEORSWAP, TORIC_MIDSWAP and
    TELEPORTATION need at most a few thousand.
    """
    if code.experiment not in (Experiment.MEMORY, Experiment.TRANSVERSAL_CNOT):
        return ""
    what = f"{code.variant.name} {code.experiment.name}"
    if code.variant is Variant.ROTATED:
        return what
    fixed = len(set(code.x_order)) == 1 and len(set(code.z_order)) == 1
    if code.variant in (Variant.SWAP, Variant.MIDSWAP) and fixed:
        return f"{what} with a fixed CNOT order"
    return ""
