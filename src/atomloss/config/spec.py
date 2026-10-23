"""Declarative experiment specs (schema ``atomloss.spec/1``): a campaign as axes of partial configs.

A spec expands into ``atomloss/1`` configs (``atomloss gen``). Every config starts from ``[base]``;
each *axis* contributes one of its entries, and the Cartesian product of the axes (in file order,
the first axis outermost) is the set of combinations::

    schema = "atomloss.spec/1"
    description = "..."                                   # default meta.description
    out = "configs/demo/{variant}/{composition}{dset.suffix}.toml"
    manifest = "configs/demo/manifest.txt"                # optional: one config path per line
    combine_axes_into_decoders = ["decoder"]              # optional

    [tables]                                              # lookup tables (relative to the spec)
    grids = "tables/demo_grids.toml"

    [base]                                                # partial config, deep-merged first
    sampling = { seed = 48 }
    sweep.p = { lookup = "grids", key = ["{variant}", "{composition}"] }

    [axes.variant]                                        # explicit entries: key = partial config
    swap = { code = { variant = "SWAP", x_order = ["N0", "N3"], z_order = ["Z0", "Z3"] } }
    meteor = { code = { variant = "METEOR" }, vars = { family = "meteor" } }

    [axes.composition]                                    # built-in generator
    type = "pauli_loss_mix"
    pauli = [0.0, 0.5, 1.0]

    [axes.dset]
    base = { sweep.distances = [3, 5, 7], vars.suffix = "" }
    d9 = { sweep.distances = [9], vars.suffix = "_d9" }

    [axes.decoder]
    mle = { decoders.envelope_mle = { type = "envelope_mle" } }

    [[exclude]]                                           # drop combinations (AND over axes)
    variant = ["meteor"]
    dset = ["d9"]

    [[override]]                                          # deep-merge `set` where `when` matches
    when = { variant = ["meteor"] }
    set = { "sweep.distances" = [3, 5, 7, 9], "decoders.*.time_limit" = 120.0 }

Rules:

- **Merge.** ``[base]``, then the entry of every axis in axis order, then every matching
  ``[[override]]`` in file order are deep-merged: tables merge key by key, any other value
  (lists included) replaces. Keys of ``set`` are dotted paths; ``decoders.*`` applies to every
  decoder of the combination. Lookups and grids (below) are values: they replace, never merge.
- **Templates.** ``out``, lookup keys and generator names are ``str.format`` templates over the
  axes: ``{axis}`` is the entry key, ``{axis.var}`` a var of the entry (``vars`` table of an
  explicit entry; ``X``, ``Y``, ``pauli``, ``loss``, ``weight`` of a ``pauli_loss_mix`` entry);
  format specs work (``{composition.X:.1f}``). Unknown names are errors.
- **Generator ``pauli_loss_mix``.** One entry per Pauli share ``X`` (``pauli``; loss share
  ``Y = 1 - X`` or the list ``loss``): ``reset = gate1 = gate2 = measure = idle_pauli = X``
  (``pauli_floor``, default 1e-8, when ``X = 0``: a regulariser that keeps the MILP decoders
  feasible) and ``loss = idle_loss = herald_flip = Y * loss_factor`` (default 0.5, so the loss
  probability is ``Y p / 2``). Entry key ``name`` (default ``"p{X}_l{Y}"``); vars ``X``, ``Y``,
  ``pauli`` and ``loss`` (the multipliers) and ``weight = pauli + loss``.
- **Lookups.** ``{ lookup = NAME, key = TEMPLATE | [TEMPLATE, ...] }`` anywhere in a partial config
  is replaced by the value of table ``NAME`` at that key (a list of templates walks nested
  tables). Optional: ``select = FIELD | [FIELD, ...]`` (a field of the found table, or a list of
  fields), ``default`` (used when the key is missing) and ``per_distance = true``, which builds a
  ``{ d<d> = value }`` table over ``sweep.distances`` with ``{d}`` available in the key (the
  Envelope-Matching ``weights`` format). ``optional = true`` (only with ``per_distance``, not
  with ``default``) leaves out the distances whose key is missing, so a table without any of them
  gives ``{}``: the normalized config is then the same as without the key (for ``weights``: the
  decoder's default weights at every distance).
- **Grids.** ``sweep.p`` may be an explicit list, a lookup, or a centred grid
  ``{ center = NUMBER | LOOKUP, offsets = [...], step = NUMBER, normalize = "none" | AXIS }``:
  ``p_k = center + offsets[k] * step / w``, where ``w`` is the ``weight`` (Pauli + loss
  multiplier) of the entry of the ``pauli_loss_mix`` axis named by ``normalize`` (1 for
  ``"none"``), so the grid has the same spacing in total physical error rate ``w * p`` for every
  composition (with the default ``loss_factor`` the steps are ``step / (X + Y/2)``).
- **Tags and names.** Every axis not combined into decoders tags its configs with ``meta.tags.
  <axis> = <entry key>`` (a ``pauli_loss_mix`` axis adds ``pauli_share`` / ``loss_share``) unless
  the partial config sets that tag. ``meta.name`` defaults to the output file stem,
  ``meta.description`` to the spec's ``description``.
- **combine_axes_into_decoders.** Combinations that differ only in the listed axes become one
  multi-decoder config (decoders share their samples); everything but ``decoders`` must then be
  equal, and ``out`` must not use those axes. Decoder labels must not clash.

Expansion is deterministic, every config is validated by :func:`atomloss.config.load_config`
(config warnings are re-emitted with the output path), and two configs with one output path
are an error. Stdlib-only, like the rest of :mod:`atomloss.config`.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import math
import os
import re
import string
import tomllib
import warnings
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, NoReturn

from atomloss.config.hashing import canonical_json
from atomloss.config.loader import SECTIONS, did_you_mean, load_config, save_config
from atomloss.config.schema import SCHEMA, Config, ConfigError, ConfigWarning
from atomloss.util.atomic import write_text_atomic

__all__ = [
    "SPEC_SCHEMA",
    "Axis",
    "AxisEntry",
    "GenReport",
    "Override",
    "Rule",
    "Spec",
    "SpecError",
    "expand",
    "load_spec",
    "manifest_text",
    "output_root",
    "spec_from_dict",
    "write",
]

SPEC_SCHEMA = "atomloss.spec/1"
SPEC_KEYS = (
    "schema",
    "description",
    "out",
    "manifest",
    "combine_axes_into_decoders",
    "tables",
    "base",
    "axes",
    "exclude",
    "override",
)
PARTIAL_KEYS = (*SECTIONS, "decoders")  # top-level keys of a partial config
GENERATORS = ("pauli_loss_mix",)
MIX_KEYS = ("type", "pauli", "loss", "loss_factor", "pauli_floor", "name")
MIX_NOISE_PAULI = ("reset", "gate1", "gate2", "measure", "idle_pauli")
MIX_NOISE_LOSS = ("loss", "idle_loss", "herald_flip")
LOOKUP_KEYS = ("lookup", "key", "select", "default", "per_distance", "optional")
GRID_KEYS = ("center", "offsets", "step", "normalize")
ENTRY_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")  # axis entry keys end up in file paths
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
KeyPath = tuple[str, ...]


class SpecError(ConfigError):
    """An invalid spec, or a combination that expands to an invalid config."""


def _fail(reason: str, *path: str) -> NoReturn:
    raise SpecError(reason, path)


# ---------------------------------------------------------------------------------------------
# Spec value objects


@dataclass(frozen=True, slots=True)
class AxisEntry:
    """One value of an axis: a partial config plus template vars and automatic tags."""

    key: str
    config: Mapping[str, Any]  # partial config (nested dicts; never mutated)
    vars: Mapping[str, Any] = field(default_factory=dict)
    tags: Mapping[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Axis:
    name: str
    kind: Literal["table", "pauli_loss_mix"]
    entries: tuple[AxisEntry, ...]

    def entry(self, key: str) -> AxisEntry:
        for e in self.entries:
            if e.key == key:
                return e
        raise KeyError(key)


@dataclass(frozen=True, slots=True)
class Rule:
    """``axis -> allowed entry keys``; matches a combination if every listed axis matches."""

    when: Mapping[str, frozenset[str]]

    def matches(self, keys: Mapping[str, str]) -> bool:
        return all(keys[axis] in allowed for axis, allowed in self.when.items())


@dataclass(frozen=True, slots=True)
class Override:
    rule: Rule
    set: Mapping[str, Any]  # partial config (dotted keys expanded; '*' under decoders)


@dataclass(frozen=True, slots=True)
class Spec:
    """A loaded ``atomloss.spec/1`` file (see the module docstring)."""

    name: str  # spec file stem
    root: Path  # directory that table paths are relative to
    out: str
    manifest: str = ""
    description: str = ""
    combine: tuple[str, ...] = ()
    tables: Mapping[str, Path] = field(default_factory=dict)
    base: Mapping[str, Any] = field(default_factory=dict)
    axes: tuple[Axis, ...] = ()
    excludes: tuple[Rule, ...] = ()
    overrides: tuple[Override, ...] = ()

    def axis(self, name: str) -> Axis:
        for a in self.axes:
            if a.name == name:
                return a
        raise KeyError(name)


# ---------------------------------------------------------------------------------------------
# Loading


def load_spec(path: str | os.PathLike[str]) -> Spec:
    """Load and check a spec file. Raises SpecError (a ConfigError) with the key path."""
    path = Path(path)
    try:
        raw = tomllib.loads(path.read_text())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
        raise SpecError(f"invalid TOML: {exc}") from exc
    return spec_from_dict(raw, name=path.stem, root=path.parent)


def spec_from_dict(raw: Mapping[str, Any], *, name: str = "spec", root: Path = Path()) -> Spec:
    """Build a Spec from a parsed spec document (``root``: base of relative table paths)."""
    _table(raw, ())
    if raw.get("schema") != SPEC_SCHEMA:
        found = f"unsupported schema {raw['schema']!r}" if "schema" in raw else "missing"
        _fail(f"{found}; expected schema = {SPEC_SCHEMA!r}", "schema")
    _check_keys(raw, (), SPEC_KEYS)
    out = _string(raw.get("out", ""), ("out",))
    if not out:
        _fail(
            "missing required key (the output path template, e.g. 'configs/x/{axis}.toml')", "out"
        )
    _check_rel_path(out, ("out",), ".toml")
    manifest = _string(raw.get("manifest", ""), ("manifest",))
    if manifest:
        _check_rel_path(manifest, ("manifest",), "")
    tables = {
        key: root / _string(value, ("tables", key))
        for key, value in _table(raw.get("tables", {}), ("tables",)).items()
    }
    base = _partial(raw.get("base", {}), ("base",))
    axes = tuple(
        _axis(axis, value, ("axes", axis))
        for axis, value in _table(raw.get("axes", {}), ("axes",)).items()
    )
    names = [a.name for a in axes]
    combine = tuple(
        _string(v, ("combine_axes_into_decoders",))
        for v in _list(raw.get("combine_axes_into_decoders", []), ("combine_axes_into_decoders",))
    )
    for axis in combine:
        if axis not in names:
            _fail(f"no axis {axis!r}{did_you_mean(axis, names)}", "combine_axes_into_decoders")
    excludes = tuple(
        _rule(r, axes, ("exclude", f"[{i}]"))
        for i, r in enumerate(_list(raw.get("exclude", []), ("exclude",)))
    )
    overrides = tuple(
        _override(o, axes, ("override", f"[{i}]"))
        for i, o in enumerate(_list(raw.get("override", []), ("override",)))
    )
    spec = Spec(
        name=name,
        root=root,
        out=out,
        manifest=manifest,
        description=_string(raw.get("description", ""), ("description",)),
        combine=combine,
        tables=tables,
        base=base,
        axes=axes,
        excludes=excludes,
        overrides=overrides,
    )
    _check_references(spec)
    return spec


def _axis(name: str, raw: Any, path: KeyPath) -> Axis:
    if not NAME.fullmatch(name):
        _fail("axis names must be identifiers (letters, digits, '_')", *path)
    table = _table(raw, path)
    if "type" in table:
        kind = table["type"]
        if kind not in GENERATORS:
            _fail(f"unknown generator {kind!r} (one of {', '.join(GENERATORS)})", *path, "type")
        return Axis(name, "pauli_loss_mix", _mix_entries(name, table, path))
    entries: list[AxisEntry] = []
    for key, value in table.items():
        if not ENTRY_KEY.fullmatch(key):
            _fail(
                "entry keys may use letters, digits and '_.+-' (they become file names)", *path, key
            )
        entry = dict(_table(value, (*path, key)))
        variables = _table(entry.pop("vars", {}), (*path, key, "vars"))
        for var in variables:
            if not NAME.fullmatch(var):
                _fail("var names must be identifiers", *path, key, "vars", var)
        entries.append(AxisEntry(key, _partial(entry, (*path, key)), dict(variables)))
    if not entries:
        _fail("an axis needs at least one entry", *path)
    return Axis(name, "table", tuple(entries))


def _mix_entries(axis: str, table: Mapping[str, Any], path: KeyPath) -> tuple[AxisEntry, ...]:
    _check_keys(table, path, MIX_KEYS)
    xs = [
        _number(x, (*path, f"pauli[{i}]"))
        for i, x in enumerate(_list(table.get("pauli"), (*path, "pauli")))
    ]
    if not xs:
        _fail("must be a non-empty list of Pauli shares", *path, "pauli")
    if "loss" in table:
        ys = [
            _number(y, (*path, f"loss[{i}]"))
            for i, y in enumerate(_list(table["loss"], (*path, "loss")))
        ]
        if len(ys) != len(xs):
            _fail(f"must have one loss share per Pauli share ({len(xs)})", *path, "loss")
    else:
        ys = [round(1.0 - x, 12) + 0.0 for x in xs]
    factor = _number(table.get("loss_factor", 0.5), (*path, "loss_factor"))
    floor = _number(table.get("pauli_floor", 1e-8), (*path, "pauli_floor"))
    for name, value in (("loss_factor", factor), ("pauli_floor", floor)):
        if value < 0:
            _fail("must be >= 0", *path, name)
    template = _string(table.get("name", "p{X}_l{Y}"), (*path, "name"))
    entries: list[AxisEntry] = []
    for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
        if x < 0 or y < 0:
            _fail(f"shares must be >= 0, got X = {x!r}, Y = {y!r}", *path, f"pauli[{i}]")
        pauli = x if x > 0 else floor
        loss = y * factor
        values = {"X": x, "Y": y, "pauli": pauli, "loss": loss, "weight": pauli + loss}
        key = _format(template, values, (*path, "name"))
        if not ENTRY_KEY.fullmatch(key):
            _fail(f"generated entry key {key!r} is not a valid file name", *path, "name")
        if any(e.key == key for e in entries):
            _fail(f"two shares give the entry key {key!r}", *path, "name")
        noise = dict.fromkeys(MIX_NOISE_PAULI, pauli) | dict.fromkeys(MIX_NOISE_LOSS, loss)
        tags = {axis: key, "pauli_share": x, "loss_share": y}
        entries.append(AxisEntry(key, {"noise": noise}, values, tags))
    return tuple(entries)


def _rule(raw: Any, axes: Sequence[Axis], path: KeyPath) -> Rule:
    when: dict[str, frozenset[str]] = {}
    for axis, value in _table(raw, path).items():
        when[axis] = _keys_of(axis, value, axes, (*path, axis))
    return Rule(when)


def _override(raw: Any, axes: Sequence[Axis], path: KeyPath) -> Override:
    table = _table(raw, path)
    _check_keys(table, path, ("when", "set"))
    if "set" not in table:
        _fail("missing required key", *path, "set")
    rule = _rule(table.get("when", {}), axes, (*path, "when"))
    patch = _expand_dotted(_table(table["set"], (*path, "set")), (*path, "set"))
    return Override(rule, _partial(patch, (*path, "set"), wildcards=True))


def _keys_of(axis: str, value: Any, axes: Sequence[Axis], path: KeyPath) -> frozenset[str]:
    names = [a.name for a in axes]
    if axis not in names:
        _fail(f"no axis {axis!r}{did_you_mean(axis, names)}", *path)
    keys = [value] if isinstance(value, str) else _list(value, path)
    found = next(a for a in axes if a.name == axis)
    known = [e.key for e in found.entries]
    for key in keys:
        if not isinstance(key, str) or key not in known:
            _fail(f"axis {axis!r} has no entry {key!r}{did_you_mean(str(key), known)}", *path)
    return frozenset(keys)


def _partial(raw: Any, path: KeyPath, *, wildcards: bool = False) -> dict[str, Any]:
    """A partial config: known top-level keys; lookups and grids well-formed; ``*`` keys only
    as decoder labels of an override (``wildcards``)."""
    table = dict(_table(raw, path))
    _check_keys(table, path, PARTIAL_KEYS)
    _check_values(table, path, (), wildcards)
    return table


def _check_values(value: Any, path: KeyPath, rel: KeyPath, wildcards: bool) -> None:
    """Check every lookup and grid object nested in ``value`` (``rel``: the config key path)."""
    if isinstance(value, Mapping):
        if "lookup" in value:
            _check_lookup(value, path)
        elif rel == ("sweep", "p"):
            _check_grid(value, path)
        elif _is_grid(value):
            _fail("a centred grid is only allowed at sweep.p", *path)
        else:
            for k, v in value.items():
                if k == "*" and not (wildcards and rel == ("decoders",)):
                    _fail("'*' is only allowed in [[override]] set paths decoders.*.<key>", *path)
                _check_values(v, (*path, str(k)), (*rel, str(k)), wildcards)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            _check_values(v, (*path, f"[{i}]"), rel, wildcards)


def _check_lookup(table: Mapping[str, Any], path: KeyPath) -> None:
    _check_keys(table, path, LOOKUP_KEYS)
    _string(table["lookup"], (*path, "lookup"))
    if "key" not in table:
        _fail("missing required key", *path, "key")
    keys = table["key"]
    if isinstance(keys, list):
        if not keys or not all(isinstance(k, str) for k in keys):
            _fail("expected a template string or a non-empty list of them", *path, "key")
    else:
        _string(keys, (*path, "key"))
    select = table.get("select", "")
    if not (
        isinstance(select, str)
        or (isinstance(select, list) and all(isinstance(s, str) for s in select))
    ):
        _fail("expected a field name or a list of field names", *path, "select")
    for flag in ("per_distance", "optional"):
        if not isinstance(table.get(flag, False), bool):
            _fail("expected a bool", *path, flag)
    if table.get("optional", False):
        if not table.get("per_distance", False):
            _fail("only allowed with per_distance = true", *path, "optional")
        if "default" in table:
            _fail("a lookup is either optional or has a default, not both", *path, "optional")


def _check_grid(table: Mapping[str, Any], path: KeyPath) -> None:
    _check_keys(table, path, GRID_KEYS)
    for key in ("center", "offsets", "step"):
        if key not in table:
            _fail("missing required key of a centred p grid", *path, key)
    center = table["center"]
    if isinstance(center, Mapping):
        if "lookup" not in center:
            _fail("expected a number or a lookup table", *path, "center")
        _check_lookup(center, (*path, "center"))
        if center.get("per_distance"):
            _fail("a grid centre cannot be per distance", *path, "center", "per_distance")
    else:
        _number(center, (*path, "center"))
    offsets = _list(table["offsets"], (*path, "offsets"))
    if not offsets:
        _fail("must be a non-empty list", *path, "offsets")
    for i, o in enumerate(offsets):
        _number(o, (*path, f"offsets[{i}]"))
    if _number(table["step"], (*path, "step")) <= 0:
        _fail("must be > 0", *path, "step")
    _string(table.get("normalize", "none"), (*path, "normalize"))


def _check_references(spec: Spec) -> None:
    """Lookup tables, normalize axes and template names that the spec refers to exist."""
    names = {a.name for a in spec.axes}
    mixes = {a.name for a in spec.axes if a.kind == "pauli_loss_mix"}

    def walk(value: Any, path: KeyPath) -> None:
        if isinstance(value, Mapping):
            if "lookup" in value:
                table = value["lookup"]
                if table not in spec.tables:
                    hint = did_you_mean(table, spec.tables)
                    _fail(f"no table {table!r} in [tables]{hint}", *path, "lookup")
                keys = value["key"] if isinstance(value["key"], list) else [value["key"]]
                extra = {"d"} if value.get("per_distance") else set()
                for template in keys:
                    _check_template(template, names | extra, (*path, "key"))
                return
            if "center" in value and "offsets" in value:
                normalize = value.get("normalize", "none")
                if normalize != "none" and normalize not in mixes:
                    axes = ", ".join(sorted(mixes)) or "none defined"
                    reason = f"expected 'none' or a pauli_loss_mix axis ({axes}), got {normalize!r}"
                    _fail(reason, *path, "normalize")
            for k, v in value.items():
                walk(v, (*path, str(k)))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, (*path, f"[{i}]"))

    walk(spec.base, ("base",))
    for axis in spec.axes:
        for entry in axis.entries:
            walk(entry.config, ("axes", axis.name, entry.key))
    for i, ov in enumerate(spec.overrides):
        walk(ov.set, ("override", f"[{i}]", "set"))
    _check_template(spec.out, names - set(spec.combine), ("out",), combined=set(spec.combine))


def _check_template(
    template: str, names: set[str], path: KeyPath, *, combined: Collection[str] = ()
) -> None:
    try:
        fields = [f for _, f, _, _ in string.Formatter().parse(template) if f is not None]
    except ValueError as exc:
        _fail(f"invalid template {template!r}: {exc}", *path)
    for f in fields:
        head = f.split(".", 1)[0].split("[", 1)[0].split("!", 1)[0]
        if head in combined:
            _fail(
                f"uses axis {head!r}, which combine_axes_into_decoders merges into one file", *path
            )
        if head not in names:
            _fail(
                f"unknown name {{{head}}} in {template!r} (axes: {', '.join(sorted(names))})", *path
            )


# ---------------------------------------------------------------------------------------------
# Small checked accessors


def _table(raw: Any, path: KeyPath) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        _fail(f"expected a table, got {type(raw).__name__} {raw!r}"[:120], *path)
    return raw


def _list(raw: Any, path: KeyPath) -> list[Any]:
    if not isinstance(raw, list):
        _fail(f"expected a list, got {raw!r}"[:120], *path)
    return raw


def _string(raw: Any, path: KeyPath) -> str:
    if not isinstance(raw, str):
        _fail(f"expected a string, got {raw!r}"[:120], *path)
    return raw


def _number(raw: Any, path: KeyPath) -> float:
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not math.isfinite(raw):
        _fail(f"expected a finite number, got {raw!r}"[:120], *path)
    return float(raw) + 0.0


def _check_keys(table: Mapping[str, Any], path: KeyPath, allowed: Sequence[str]) -> None:
    for key in table:
        if key not in allowed:
            _fail(f"unknown key{did_you_mean(key, allowed)}", *path, key)


def _check_rel_path(template: str, path: KeyPath, suffix: str) -> None:
    pure = PurePosixPath(template)
    if pure.is_absolute() or ".." in pure.parts or "\\" in template:
        _fail(f"must be a relative POSIX path without '..', got {template!r}", *path)
    if suffix and not template.endswith(suffix):
        _fail(f"must end with {suffix!r}, got {template!r}", *path)


def _expand_dotted(table: Mapping[str, Any], path: KeyPath) -> dict[str, Any]:
    """``{"a.b": 1, "a": {"c": 2}}`` -> ``{"a": {"b": 1, "c": 2}}`` (lookups stay values)."""
    out: dict[str, Any] = {}
    for key, value in table.items():
        parts = key.split(".")
        if not all(parts):
            _fail("empty component in a dotted key", *path, key)
        if isinstance(value, Mapping) and "lookup" not in value and not _is_grid(value):
            value = _expand_dotted(value, (*path, key))
        node = out
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                _fail("conflicting keys", *path, key)
            node = child
        last = parts[-1]
        if isinstance(node.get(last), dict) and isinstance(value, dict) and not _atomic(value):
            _merge_plain(node[last], value)
        else:
            node[last] = value
    return out


def _merge_plain(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    """Deep-merge without wildcard semantics (for building ``set`` tables)."""
    for key, value in src.items():
        current = dst.get(key)
        if isinstance(current, dict) and isinstance(value, dict) and not _atomic(value):
            _merge_plain(current, value)
        else:
            dst[key] = value


# ---------------------------------------------------------------------------------------------
# Expansion


@dataclass(frozen=True, slots=True)
class _Combination:
    keys: dict[str, str]  # axis -> entry key
    entries: dict[str, AxisEntry]

    def describe(self) -> str:
        return ", ".join(f"{a}={k}" for a, k in self.keys.items())


def expand(spec: Spec) -> list[tuple[str, Config]]:
    """``(output path relative to the output dir, config)`` for every config of ``spec``."""
    tables = _Tables(spec)
    combined = set(spec.combine)
    groups: dict[tuple[str, ...], list[tuple[_Combination, Config]]] = {}
    paths: dict[tuple[str, ...], str] = {}
    issued: list[tuple[str, str]] = []
    for combo in _combinations(spec):
        raw = _merged(spec, combo)
        group = tuple(k for a, k in combo.keys.items() if a not in combined)
        names = {a: _AxisValue(e) for a, e in combo.entries.items() if a not in combined}
        rel = paths.get(group) or _format(spec.out, names, ("out",))
        _check_rel_path(rel, ("out",), ".toml")
        paths[group] = rel
        raw = {"schema": SCHEMA, **_resolve(raw, combo, tables)}
        _fill_meta(raw, spec, combo, rel)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConfigWarning)
            try:
                cfg = load_config(raw)
            except ConfigError as exc:
                raise SpecError(f"{rel} ({combo.describe()}): {exc}") from None
        issued += [(rel, str(w.message)) for w in caught if issubclass(w.category, ConfigWarning)]
        groups.setdefault(group, []).append((combo, cfg))
    out: list[tuple[str, Config]] = []
    seen: dict[str, tuple[str, ...]] = {}
    for group, members in groups.items():
        rel = paths[group]
        if rel in seen:
            first, second = ", ".join(seen[rel]), ", ".join(group)
            reason = f"two configs would be written to {rel!r} ({first} and {second})"
            _fail(f"{reason}; make 'out' distinguish them", "out")
        seen[rel] = group
        out.append((rel, _combine(rel, members)))
    for rel, message in dict.fromkeys(issued):
        warnings.warn(f"{rel}: {message}", ConfigWarning, stacklevel=2)
    return out


def _combinations(spec: Spec) -> Iterable[_Combination]:
    for entries in itertools.product(*(axis.entries for axis in spec.axes)):
        keys = {axis.name: e.key for axis, e in zip(spec.axes, entries, strict=True)}
        if any(rule.matches(keys) for rule in spec.excludes):
            continue
        yield _Combination(keys, {axis.name: e for axis, e in zip(spec.axes, entries, strict=True)})


def _merged(spec: Spec, combo: _Combination) -> dict[str, Any]:
    raw: dict[str, Any] = copy.deepcopy(dict(spec.base))
    for entry in combo.entries.values():
        _merge(raw, entry.config)
    for ov in spec.overrides:
        if ov.rule.matches(combo.keys):
            _merge(raw, ov.set)
    return raw


def _atomic(value: Any) -> bool:
    return isinstance(value, Mapping) and ("lookup" in value or _is_grid(value))


def _is_grid(value: Mapping[str, Any]) -> bool:
    return "center" in value and "offsets" in value


def _merge(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    """Deep-merge ``src`` into ``dst``; ``"*"`` keys apply to every existing key of ``dst``."""
    for key, value in src.items():
        targets = list(dst) if key == "*" else [key]
        for target in targets:
            mergeable = isinstance(value, Mapping) and not _atomic(value)
            current = dst.get(target)
            if mergeable and isinstance(current, dict) and not _atomic(current):
                _merge(current, value)
            else:
                dst[target] = copy.deepcopy(value) if not mergeable else _fresh(value)


def _fresh(value: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    _merge(out, {k: v for k, v in value.items() if k != "*"})
    return out


def _fill_meta(raw: dict[str, Any], spec: Spec, combo: _Combination, rel: str) -> None:
    meta = raw.setdefault("meta", {})
    if not isinstance(meta, dict):
        return  # load_config reports it
    meta.setdefault("name", PurePosixPath(rel).stem)
    meta.setdefault(
        "description", spec.description or f"Generated by 'atomloss gen' from {spec.name}.toml"
    )
    tags = meta.setdefault("tags", {})
    if not isinstance(tags, dict):
        return
    for axis, entry in combo.entries.items():
        if axis in spec.combine:
            continue
        for key, value in ({axis: entry.key} | dict(entry.tags)).items():
            tags.setdefault(key, value)


def _combine(rel: str, members: list[tuple[_Combination, Config]]) -> Config:
    """One config from members that differ only in their decoders."""
    first_combo, first = members[0]
    if len(members) == 1:
        return first
    reference = {k: v for k, v in first.to_dict().items() if k != "decoders"}
    decoders = dict(first.decoders)
    owner = dict.fromkeys(first.decoders, first_combo)
    for combo, cfg in members[1:]:
        data = {k: v for k, v in cfg.to_dict().items() if k != "decoders"}
        if data != reference:
            diff = _differences(reference, data)
            _fail(
                f"{rel}: combine_axes_into_decoders merges {first_combo.describe()} and "
                f"{combo.describe()}, but they differ in {', '.join(diff[:6])}"
                + (" ..." if len(diff) > 6 else ""),
                "combine_axes_into_decoders",
            )
        for label, dec in cfg.decoders.items():
            if label in decoders and decoders[label] != dec:
                _fail(
                    f"{rel}: decoder label {label!r} means different decoders in "
                    f"{owner[label].describe()} and {combo.describe()}",
                    "combine_axes_into_decoders",
                )
            decoders.setdefault(label, dec)
            owner.setdefault(label, combo)
    return dataclasses.replace(first, decoders=decoders)


def _differences(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        out: list[str] = []
        for key in dict.fromkeys([*a, *b]):
            sub = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                out.append(sub)
            else:
                out += _differences(a[key], b[key], sub)
        return out
    return [] if a == b else [path]


# ---------------------------------------------------------------------------------------------
# Templates


class _AxisValue:
    """An axis entry seen by a template: formats as its key, ``.var`` reads its vars."""

    __slots__ = ("entry",)

    def __init__(self, entry: AxisEntry) -> None:
        self.entry = entry

    def __format__(self, spec: str) -> str:
        return format(self.entry.key, spec)


class _Formatter(string.Formatter):
    def __init__(self, names: Mapping[str, Any], path: KeyPath) -> None:
        self.names = names
        self.path = path

    def get_field(self, field_name: str, args: Sequence[Any], kwargs: Mapping[str, Any]) -> Any:
        parts = field_name.split(".")
        if len(parts) > 2 or not all(NAME.fullmatch(p) for p in parts):
            _fail(f"unsupported field {{{field_name}}}: use {{name}} or {{axis.var}}", *self.path)
        head = parts[0]
        if head not in self.names:
            known = ", ".join(sorted(self.names))
            _fail(f"unknown name {{{head}}} (known: {known})", *self.path)
        value = self.names[head]
        if len(parts) == 2:
            variables = value.entry.vars if isinstance(value, _AxisValue) else {}
            if parts[1] not in variables:
                owner = (
                    f"entry {value.entry.key!r} of axis {head!r}"
                    if isinstance(value, _AxisValue)
                    else repr(head)
                )
                known = ", ".join(sorted(variables)) or "none"
                _fail(f"{owner} has no var {parts[1]!r} (vars: {known})", *self.path)
            value = variables[parts[1]]
        return value, field_name

    def check_unused_args(self, used_args: Any, args: Any, kwargs: Any) -> None:
        return None


def _format(template: str, names: Mapping[str, Any], path: KeyPath) -> str:
    try:
        return _Formatter(names, path).format(template)
    except (ValueError, IndexError, KeyError) as exc:
        _fail(f"cannot format {template!r}: {exc}", *path)


# ---------------------------------------------------------------------------------------------
# Lookups and grids


class _Tables:
    """Lazily loaded lookup tables of a spec."""

    def __init__(self, spec: Spec) -> None:
        self.spec = spec
        self.cache: dict[str, Mapping[str, Any]] = {}

    def get(self, name: str, path: KeyPath) -> Mapping[str, Any]:
        if name not in self.cache:
            file = self.spec.tables[name]
            try:
                self.cache[name] = tomllib.loads(file.read_text())
            except OSError as exc:
                _fail(f"cannot read table {name!r} ({file}): {exc.strerror or exc}", *path)
            except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
                _fail(f"table {name!r} ({file}) is not valid TOML: {exc}", *path)
        return self.cache[name]


def _resolve(raw: dict[str, Any], combo: _Combination, tables: _Tables) -> dict[str, Any]:
    """Replace lookups and grids by their values ([sweep] first: per-distance lookups need it)."""
    names: dict[str, Any] = {a: _AxisValue(e) for a, e in combo.entries.items()}
    ctx = _Context(combo, names, tables)
    out = dict(raw)
    if isinstance(raw.get("sweep"), Mapping):
        sweep = dict(raw["sweep"])
        if "distances" in sweep:
            sweep["distances"] = ctx.value(sweep["distances"], ("sweep", "distances"))
        if "p" in sweep:
            p = sweep["p"]
            sweep["p"] = (
                ctx.grid(p)
                if isinstance(p, Mapping) and _is_grid(p)
                else ctx.value(p, ("sweep", "p"))
            )
        out["sweep"] = {
            k: v if k in ("distances", "p") else ctx.value(v, ("sweep", k))
            for k, v in sweep.items()
        }
        ctx.distances = out["sweep"].get("distances")
    for key, value in raw.items():
        if key != "sweep":
            out[key] = ctx.value(value, (key,))
    return out


_MISSING: Any = object()  # what _find returns for a missing key of an optional lookup


class _Context:
    def __init__(self, combo: _Combination, names: dict[str, Any], tables: _Tables) -> None:
        self.combo = combo
        self.names = names
        self.tables = tables
        self.distances: Any = None

    def value(self, value: Any, path: KeyPath) -> Any:
        if isinstance(value, Mapping):
            if "lookup" in value:
                return self.lookup(value, path)
            if _is_grid(value):
                _fail("a centred grid is only allowed at sweep.p", *path)
            return {k: self.value(v, (*path, str(k))) for k, v in value.items()}
        if isinstance(value, list):
            return [self.value(v, path) for v in value]
        return value

    def lookup(self, spec: Mapping[str, Any], path: KeyPath) -> Any:
        if not spec.get("per_distance", False):
            return self._find(spec, self.names, path)
        distances = self.distances
        if not isinstance(distances, list) or not all(isinstance(d, int) for d in distances):
            _fail("a per-distance lookup needs sweep.distances (a list of integers)", *path)
        found = {f"d{d}": self._find(spec, {**self.names, "d": d}, path) for d in distances}
        return {k: v for k, v in found.items() if v is not _MISSING}

    def _find(self, spec: Mapping[str, Any], names: Mapping[str, Any], path: KeyPath) -> Any:
        name = spec["lookup"]
        templates = spec["key"] if isinstance(spec["key"], list) else [spec["key"]]
        keys = [_format(t, names, (*path, "key")) for t in templates]
        node: Any = self.tables.get(name, path)
        for depth, key in enumerate(keys):
            if not isinstance(node, Mapping) or key not in node:
                if "default" in spec:
                    return copy.deepcopy(spec["default"])
                if spec.get("optional", False):
                    return _MISSING
                where = "".join(f"[{k!r}]" for k in keys[: depth + 1])
                hint = did_you_mean(key, node) if isinstance(node, Mapping) else ""
                _fail(f"table {name!r} has no entry {where} ({self.combo.describe()}){hint}", *path)
            node = node[key]
        select = spec.get("select", "")
        if select:
            fields = [select] if isinstance(select, str) else list(select)
            if not isinstance(node, Mapping) or not all(f in node for f in fields):
                missing = [f for f in fields if not isinstance(node, Mapping) or f not in node]
                _fail(f"table {name!r} entry {keys} has no field {missing[0]!r}", *path, "select")
            picked = [node[f] for f in fields]
            node = picked[0] if isinstance(select, str) else picked
        return copy.deepcopy(node)

    def grid(self, spec: Mapping[str, Any]) -> list[float]:
        path = ("sweep", "p")
        center_raw = spec["center"]
        center = (
            self.lookup(center_raw, (*path, "center"))
            if isinstance(center_raw, Mapping)
            else center_raw
        )
        center = _number(center, (*path, "center"))
        step = _number(spec["step"], (*path, "step"))
        normalize = spec.get("normalize", "none")
        weight = 1.0
        if normalize != "none":
            weight = float(self.combo.entries[normalize].vars["weight"])
            if weight <= 0:
                _fail(f"composition weight is {weight!r}; cannot normalize", *path, "normalize")
        return [center + _number(o, (*path, "offsets")) * step / weight for o in spec["offsets"]]


# ---------------------------------------------------------------------------------------------
# Writing


@dataclass(frozen=True, slots=True)
class GenReport:
    """What :func:`write` did (or, with ``check``, found) for one spec.

    Paths are relative to the output directory. ``differs``: existing files whose config is not
    the planned one (left alone unless ``force``); ``extra``: ``*.toml`` files under the output
    root (the static prefix of ``out``) that the spec does not plan.
    """

    spec: str
    check: bool
    planned: tuple[str, ...]
    written: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()
    differs: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    manifest: str = ""
    manifest_status: Literal["", "written", "unchanged", "differs", "missing"] = ""

    @property
    def ok(self) -> bool:
        """Check: the files are exactly the planned ones. Write: no overwrite was refused
        (``extra`` files are only reported)."""
        manifest_ok = self.manifest_status in ("", "written", "unchanged")
        stale = bool(self.extra) and self.check
        return manifest_ok and not (self.differs or self.missing or stale)


def manifest_text(spec: Spec, rels: Sequence[str]) -> str:
    """The manifest of ``rels``: a comment header, then one config path per line, relative to
    the manifest's directory."""
    base = PurePosixPath(spec.manifest).parent
    lines = [
        f"# Generated by 'atomloss gen' from {spec.name}.toml: {len(rels)} configs.",
        "# Paths are relative to this file's directory.",
    ]
    lines += [PurePosixPath(os.path.relpath(rel, base)).as_posix() for rel in rels]
    return "\n".join(lines) + "\n"


def write(
    spec: Spec, out_dir: str | os.PathLike[str], check: bool = False, *, force: bool = False
) -> GenReport:
    """Write (or with ``check`` only compare) the configs and manifest of ``spec`` under
    ``out_dir``. Existing configs are compared semantically (``load_config(...).to_dict()``);
    equal files are not rewritten and differing ones only with ``force``. Writes are atomic."""
    out_dir = Path(out_dir)
    plan = expand(spec)
    rels = [rel for rel, _ in plan]
    written: list[str] = []
    unchanged: list[str] = []
    differs: list[str] = []
    missing: list[str] = []
    for rel, cfg in plan:
        target = out_dir / rel
        state = _compare(target, cfg)
        if state == "equal":
            unchanged.append(rel)
        elif check:
            (missing if state == "missing" else differs).append(rel)
        elif state == "missing" or force:
            save_config(cfg, target)
            written.append(rel)
        else:
            differs.append(rel)
    status: Literal["", "written", "unchanged", "differs", "missing"] = ""
    if spec.manifest:
        target = out_dir / spec.manifest
        text = manifest_text(spec, rels)
        current = target.read_text() if target.is_file() else None
        if current == text:
            status = "unchanged"
        elif check:
            status = "missing" if current is None else "differs"
        else:
            write_text_atomic(target, text)
            status = "written"
    return GenReport(
        spec=spec.name,
        check=check,
        planned=tuple(rels),
        written=tuple(written),
        unchanged=tuple(unchanged),
        differs=tuple(differs),
        missing=tuple(missing),
        extra=tuple(_extra_files(spec, out_dir, set(rels))),
        manifest=spec.manifest,
        manifest_status=status,
    )


def output_root(spec: Spec) -> str:
    """The directory part of ``out`` before its first template field ("" if none)."""
    static = spec.out.split("{", 1)[0]
    return static.rsplit("/", 1)[0] if "/" in static else ""


def _extra_files(spec: Spec, out_dir: Path, planned: set[str]) -> list[str]:
    root = output_root(spec)
    if root in ("", "."):
        return []
    found = sorted(p.relative_to(out_dir).as_posix() for p in (out_dir / root).rglob("*.toml"))
    return [rel for rel in found if rel not in planned]


def _compare(target: Path, cfg: Config) -> Literal["equal", "differs", "missing"]:
    if not target.is_file():
        return "missing"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConfigWarning)
            existing = load_config(target)
    except (ConfigError, OSError):
        return "differs"
    same = canonical_json(existing.to_dict()) == canonical_json(cfg.to_dict())
    return "equal" if same else "differs"
