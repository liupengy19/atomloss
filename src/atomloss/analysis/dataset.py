"""Tidy view of result files: one :class:`Record` per (file, point, decoder label).

``load_results`` reads ``atomloss.result/1`` files into a :class:`Dataset`, a light column store
with ``select`` / ``group_by`` / ``arrays`` / ``to_csv`` (no pandas). Record columns:

- origin: ``file``, ``dir`` (parent directory of the file), ``name`` (``meta.name``),
  ``config_path`` (as recorded in the provenance), ``rng_layout`` (version of the file's sample
  layout), ``status`` (point status), ``config_hash``, ``physics_hash``;
- grouping keys: ``setup`` (short hash of campaign tag, code, noise, ablation and loss-pattern
  spec: decoder independent) and ``series`` (setup plus ``rng_layout``, decoder label and decoder
  config without the per-distance weights). Records of one series differ only in ``d`` and ``p``,
  also across files (e.g. a separate ``_d9`` run), so ``series`` is the safe default group of the
  fits. Results of the same config under two sample layouts share the ``setup`` (compare them
  point by point) but not the ``series``, so fits never pool them silently;
- every ``meta.tags`` entry (``campaign``, ``composition``, ``pauli_share``, ``loss_share``, ...)
  as a column of its own (fields shadow tags of the same name);
- code: ``variant``, ``experiment``, ``bases``, ``x_order``, ``z_order`` (comma-joined names),
  ``noise`` (tuple of the eight ``[noise]`` multipliers);
- decoder: ``decoder`` (label), ``decoder_type``, ``envelope`` (None for decoders without one);
- point: ``d``, ``p``, ``p_index``, ``rounds`` (the point's real round count);
- statistics: ``n`` (patterns), ``m``, ``N`` (shots), ``E``, ``Q`` (Σ k_i²), ``ler``, ``var``
  (cluster variance), ``se``, ``ci_lo`` / ``ci_hi`` (Wilson 95 %), ``solver_timeouts``,
  ``hard_timeouts``, ``flag_no_candidate``, ``unmatched``, ``decode_seconds``.

Points without decoder statistics and decoders without shots are not records; they are listed in
:attr:`Dataset.skipped`, as are JSON files that are not result files. The tag columns of a
dataset are those of the files it was loaded from; selections keep them, so a sub-selection
accepts a tag none of its records has.
"""

from __future__ import annotations

import csv
import difflib
import glob
import hashlib
import json
import math
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, overload

from atomloss.results import RESULT_FORMAT, ResultFile, strict_json_loads

if TYPE_CHECKING:
    import numpy as np

    from atomloss.results import DecoderStats, PairStats, PointResult

__all__ = [
    "DESCRIBE",
    "Dataset",
    "Group",
    "Record",
    "Skipped",
    "csv_value",
    "expand_paths",
    "load_results",
    "sort_key",
]

NOISE_FIELDS: Final = (
    "reset",
    "gate1",
    "gate2",
    "measure",
    "idle_pauli",
    "loss",
    "idle_loss",
    "herald_flip",
)
DEFAULT_BASES: Final = {
    "MEMORY": ("Z",),
    "TRANSVERSAL_CNOT": ("Z", "Z"),
    "TELEPORTATION": ("Z", "X", "Z"),
}
# Descriptive columns reported with a group when they are constant within it.
DESCRIBE: Final = (
    "campaign",
    "decoder",
    "decoder_type",
    "envelope",
    "variant",
    "experiment",
    "composition",
    "dir",
)
_HASH_CHARS: Final = 12


@dataclass(frozen=True, slots=True, eq=False)
class Record:
    """One decoder at one point of one result file (see the module docstring for the columns).

    ``rec[key]`` / ``rec.get(key)`` look up a field or a ``meta.tags`` entry; ``stats`` and
    ``paired`` (the point's pair statistics, keyed ``"a|b"``) are kept for paired comparisons.
    Records compare and hash by identity.
    """

    file: str
    dir: str
    name: str
    config_path: str
    rng_layout: int
    series: str
    setup: str
    variant: str
    experiment: str
    bases: str
    x_order: str
    z_order: str
    noise: tuple[float, ...]
    decoder: str
    decoder_type: str | None
    envelope: str | None
    d: int
    p: float
    p_index: int
    rounds: int
    n: int
    m: int
    N: int
    E: int
    Q: int
    ler: float
    var: float
    se: float
    ci_lo: float
    ci_hi: float
    solver_timeouts: int
    hard_timeouts: int
    flag_no_candidate: int
    unmatched: int
    decode_seconds: float
    status: str
    config_hash: str
    physics_hash: str
    tags: Mapping[str, Any] = field(default_factory=dict, repr=False)
    stats: DecoderStats | None = field(default=None, repr=False, compare=False)
    paired: Mapping[str, PairStats] = field(default_factory=dict, repr=False, compare=False)

    def __getitem__(self, key: str) -> Any:
        if key in _FIELD_SET:
            return getattr(self, key)
        if key in self.tags:
            return self.tags[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Field or tag ``key``; ``default`` when the record has neither."""
        if key in _FIELD_SET:
            return getattr(self, key)
        return self.tags.get(key, default)

    @property
    def ci95(self) -> tuple[float, float]:
        return (self.ci_lo, self.ci_hi)

    @property
    def timeouts(self) -> int:
        """Shots without a proven optimum (solver plus hard timeouts)."""
        return self.solver_timeouts + self.hard_timeouts

    def to_dict(self) -> dict[str, Any]:
        """Columns (fields, then tags) as a plain dict."""
        out = {name: getattr(self, name) for name in COLUMNS}
        out.update((k, v) for k, v in self.tags.items() if k not in _FIELD_SET)
        return out


_INTERNAL: Final = frozenset({"tags", "stats", "paired"})
COLUMNS: Final = tuple(f.name for f in fields(Record) if f.name not in _INTERNAL)
_FIELD_SET: Final = frozenset(COLUMNS)


@dataclass(frozen=True, slots=True, eq=False)
class Group:
    """One group of :meth:`Dataset.groups`."""

    key: Mapping[str, Any]  # group-by column -> value
    info: Mapping[str, Any]  # descriptive columns constant within the group
    data: Dataset

    def label(self) -> dict[str, Any]:
        """``key`` and ``info`` merged (key first)."""
        return {**self.key, **self.info}


@dataclass(frozen=True, slots=True)
class Skipped:
    """A file, point or decoder that produced no record, and why."""

    file: str
    reason: str  # not_a_result | no_statistics | no_shots
    detail: str = ""


class Dataset(Sequence[Record]):
    """An immutable, ordered collection of :class:`Record`; operations return new datasets."""

    __slots__ = ("_records", "_skipped", "_tags")

    def __init__(
        self,
        records: Iterable[Record] = (),
        skipped: Iterable[Skipped] = (),
        *,
        tags: Iterable[str] | None = None,
    ) -> None:
        self._records: tuple[Record, ...] = tuple(records)
        self._skipped: tuple[Skipped, ...] = tuple(skipped)
        # Tag column names (None: those of the records, computed on first use).
        self._tags: tuple[str, ...] | None = None if tags is None else tuple(dict.fromkeys(tags))

    def _derive(self, records: Iterable[Record]) -> Dataset:
        """A dataset of some of these records, with the same skipped list and tag columns."""
        return Dataset(records, self._skipped, tags=self.tag_columns)

    # -- sequence protocol -------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._records)

    def __iter__(self) -> Iterator[Record]:
        return iter(self._records)

    @overload
    def __getitem__(self, index: int) -> Record: ...
    @overload
    def __getitem__(self, index: slice) -> Dataset: ...
    def __getitem__(self, index: int | slice) -> Record | Dataset:
        if isinstance(index, slice):
            return self._derive(self._records[index])
        return self._records[index]

    def __add__(self, other: Dataset) -> Dataset:
        return Dataset(
            self._records + other._records,
            self._skipped + other._skipped,
            tags=self.tag_columns + other.tag_columns,
        )

    def __repr__(self) -> str:
        files = len({r.file for r in self._records})
        return f"Dataset({len(self)} records from {files} files, {len(self._skipped)} skipped)"

    @property
    def records(self) -> tuple[Record, ...]:
        return self._records

    @property
    def skipped(self) -> tuple[Skipped, ...]:
        return self._skipped

    @property
    def tag_columns(self) -> tuple[str, ...]:
        """Tag names of the files the records were loaded from (first-seen order)."""
        if self._tags is None:
            tags: dict[str, None] = {}
            for r in self._records:
                tags.update(dict.fromkeys(k for k in r.tags if k not in _FIELD_SET))
            self._tags = tuple(tags)
        return self._tags

    @property
    def columns(self) -> tuple[str, ...]:
        """Field columns followed by the tag columns."""
        return COLUMNS + self.tag_columns

    # -- selection and grouping --------------------------------------------------------------

    def select(self, **criteria: Any) -> Dataset:
        """Records whose columns match every criterion.

        A criterion value is a callable (predicate on the column value), a list / tuple / set /
        range (membership), or a scalar (equality; floats compare with a relative tolerance of
        1e-9). A tuple-valued column (``noise``) matches when one of its elements does. Unknown
        column names raise ``KeyError`` with suggestions.
        """
        self._check_keys(criteria)
        tests = [(key, _matcher(value)) for key, value in criteria.items()]
        return self._derive(
            r for r in self._records if all(test(r.get(key)) for key, test in tests)
        )

    def where(self, predicate: Callable[[Record], bool]) -> Dataset:
        """Records for which ``predicate(record)`` is true."""
        return self._derive(r for r in self._records if predicate(r))

    def group_by(self, *keys: str) -> dict[tuple[Any, ...], Dataset]:
        """``{key values: sub-dataset}``, sorted by the key values (None first)."""
        self._check_keys(keys)
        groups: dict[tuple[Any, ...], list[Record]] = {}
        for r in self._records:
            groups.setdefault(tuple(_hashable(r.get(k)) for k in keys), []).append(r)
        return {key: self._derive(groups[key]) for key in sorted(groups, key=sort_key)}

    def groups(self, by: Sequence[str], describe: Sequence[str] = DESCRIBE) -> list[Group]:
        """:meth:`group_by` as :class:`Group` objects carrying the key as a dict and the
        ``describe`` columns that are constant within each group."""
        keys = tuple(by)
        rest = [c for c in describe if c not in keys]
        return [
            Group(dict(zip(keys, values, strict=True)), sub.constant(rest), sub)
            for values, sub in self.group_by(*keys).items()
        ]

    def sorted(self, *keys: str) -> Dataset:
        """Records sorted by ``keys`` (stable; None first)."""
        self._check_keys(keys)
        return self._derive(
            sorted(self._records, key=lambda r: sort_key(tuple(r.get(k) for k in keys)))
        )

    def unique(self, key: str) -> list[Any]:
        """Sorted distinct values of column ``key``."""
        self._check_keys((key,))
        return sorted({_hashable(r.get(key)) for r in self._records}, key=lambda v: sort_key((v,)))

    def constant(self, keys: Iterable[str]) -> dict[str, Any]:
        """``{key: value}`` for the columns of ``keys`` that take a single value (dataset non-empty)."""
        out: dict[str, Any] = {}
        if not self._records:
            return out
        for key in keys:
            values = {_hashable(r.get(key)) for r in self._records}
            if len(values) == 1:
                out[key] = values.pop()
        return out

    # -- columns ------------------------------------------------------------------------------

    def column(self, key: str) -> np.ndarray:
        """Column ``key`` as an array: bool, int64, float64 (None -> nan) or object."""
        import numpy as np

        self._check_keys((key,))
        values = [r.get(key) for r in self._records]
        if not values:
            return np.empty(0, dtype=np.float64)
        if all(isinstance(v, bool) for v in values):
            return np.asarray(values, dtype=np.bool_)
        if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            return np.asarray(values, dtype=np.int64)
        numbers = all(
            v is None or (isinstance(v, int | float) and not isinstance(v, bool)) for v in values
        )
        if numbers and any(v is not None for v in values):
            return np.asarray([math.nan if v is None else v for v in values], dtype=np.float64)
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return out

    def arrays(self, *keys: str) -> tuple[np.ndarray, ...]:
        """One array per column of ``keys`` (see :meth:`column`)."""
        return tuple(self.column(k) for k in keys)

    def rows(self) -> list[dict[str, Any]]:
        """Records as dicts over :attr:`columns` (missing tags are None)."""
        cols = self.columns
        return [{c: r.get(c) for c in cols} for r in self._records]

    def to_csv(self, path: str | os.PathLike[str], columns: Sequence[str] | None = None) -> None:
        """Write the records as CSV (tuples joined with ';', None as empty)."""
        cols = tuple(columns) if columns is not None else self.columns
        self._check_keys(cols)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            for r in self._records:
                writer.writerow([csv_value(r.get(c)) for c in cols])

    # -- helpers ------------------------------------------------------------------------------

    def _check_keys(self, keys: Iterable[str]) -> None:
        known: set[str] | None = None
        for key in keys:
            if key in _FIELD_SET:
                continue
            if known is None:
                known = set(self.columns)
                if not self._records and not self.tag_columns:
                    return  # nothing loaded: tag names are unknown
            if key not in known:
                close = difflib.get_close_matches(key, sorted(known), n=3)
                hint = f"; did you mean {', '.join(map(repr, close))}?" if close else ""
                raise KeyError(f"unknown column {key!r}{hint}")


def csv_value(value: Any) -> str:
    """Text of a cell: '' for None, full-precision repr for floats, ';'-joined sequences."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, tuple | list):
        return ";".join(csv_value(v) for v in value)
    return str(value)


def _matcher(value: Any) -> Callable[[Any], bool]:
    if callable(value):
        return lambda v: bool(value(v))
    if getattr(value, "ndim", 0) and hasattr(value, "tolist"):  # numpy array: its elements
        value = value.tolist()
    elif hasattr(value, "item") and getattr(value, "ndim", None) == 0:  # numpy scalar
        value = value.item()
    options = list(value) if isinstance(value, list | tuple | set | frozenset | range) else [value]

    def test(v: Any) -> bool:
        if isinstance(v, tuple):  # tuple columns (noise): any element matches
            return any(_equal(x, o) for x in v for o in options)
        return any(_equal(v, o) for o in options)

    return test


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, int | float) and isinstance(b, int | float):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=0.0) or a == b
        return False
    return a == b


def _hashable(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, dict):
        return tuple(sorted(value.items()))
    return value


def sort_key(values: tuple[Any, ...]) -> tuple[Any, ...]:
    """Total order over mixed column values: None, then numbers, then everything else as text."""
    out: list[tuple[int, Any]] = []
    for v in values:
        if v is None:
            out.append((0, 0))
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out.append((1, v))
        else:
            out.append((2, str(v)))
    return tuple(out)


# ------------------------------------------------------------------------------------------------
# Loading
# ------------------------------------------------------------------------------------------------


def expand_paths(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> list[Path]:
    """Result files named by ``paths``: files, directories (every ``*.json`` below) and glob
    patterns (``**`` recursive; a directory they match counts as above); de-duplicated, in the
    given order (each glob sorted).

    A plain path that does not exist raises ``FileNotFoundError``; a glob may match nothing.
    """
    items = [paths] if isinstance(paths, str | os.PathLike) else list(paths)
    out: dict[Path, None] = {}
    for item in items:
        text = os.fspath(item)
        if glob.has_magic(text):
            matches = []
            for m in sorted(glob.glob(text, recursive=True)):
                found = Path(m)
                matches += sorted(found.rglob("*.json")) if found.is_dir() else [found]
        elif os.path.isdir(text):
            matches = sorted(Path(text).rglob("*.json"))
        elif os.path.isfile(text):
            matches = [Path(text)]
        else:
            raise FileNotFoundError(f"no such file or directory: {text}")
        for path in matches:
            if path.is_file() and path.suffix == ".json" and not path.name.startswith("."):
                out.setdefault(path, None)
    return list(out)


def load_results(
    paths: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
) -> Dataset:
    """Load result files (see :func:`expand_paths`) into a :class:`Dataset`.

    JSON files that are not ``atomloss.result/1`` files are skipped (listed in
    ``Dataset.skipped``); an invalid result file raises ``ResultFormatError``.
    """
    records: list[Record] = []
    skipped: list[Skipped] = []
    for path in expand_paths(paths):
        data = strict_json_loads(path.read_bytes())
        if not isinstance(data, dict) or data.get("format") != RESULT_FORMAT:
            skipped.append(Skipped(str(path), "not_a_result"))
            continue
        result = ResultFile.from_dict(data)
        _file_records(result, path, records, skipped)
    return Dataset(records, skipped)


def _short_hash(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:_HASH_CHARS]


def _file_records(
    result: ResultFile, path: Path, records: list[Record], skipped: list[Skipped]
) -> None:
    cfg = result.config
    meta = cfg.get("meta", {})
    tags: dict[str, Any] = dict(meta.get("tags", {}))
    code: dict[str, Any] = cfg.get("code", {})
    noise_cfg: dict[str, Any] = cfg.get("noise", {})
    decoders_cfg: dict[str, Any] = cfg.get("decoders", {})
    layout = result.rng_layout
    experiment = str(code.get("experiment", ""))
    bases = code.get("bases") or DEFAULT_BASES.get(experiment, ())
    setup = _short_hash(
        {
            "campaign": tags.get("campaign"),
            "code": code,
            "noise": noise_cfg,
            "ablation": cfg.get("ablation"),
            "patterns": cfg.get("sampling", {}).get("patterns"),
        }
    )
    series: dict[str, str] = {}
    for label, dcfg in decoders_cfg.items():
        reduced = {k: v for k, v in dcfg.items() if k != "weights"}
        series[label] = _short_hash(
            {"setup": setup, "rng_layout": layout, "label": label, "decoder": reduced}
        )
    common = {
        "file": str(path),
        "dir": str(path.parent),
        "name": str(meta.get("name", "")),
        "config_path": str(result.provenance.get("config_path", "")),
        "rng_layout": layout,
        "setup": setup,
        "variant": str(code.get("variant", "")),
        "experiment": experiment,
        "bases": ",".join(bases),
        "x_order": ",".join(code.get("x_order", ())),
        "z_order": ",".join(code.get("z_order", ())),
        "noise": tuple(float(noise_cfg.get(k, math.nan)) for k in NOISE_FIELDS),
        "config_hash": result.config_hash,
        "physics_hash": result.physics_hash,
        "tags": tags,
    }
    for pt in result.points:
        if not pt.decoders:
            skipped.append(Skipped(str(path), "no_statistics", f"d={pt.d} p_index={pt.p_index}"))
            continue
        for label, stats in pt.decoders.items():
            if stats.shots <= 0:
                skipped.append(
                    Skipped(str(path), "no_shots", f"d={pt.d} p_index={pt.p_index} {label}")
                )
                continue
            dcfg = decoders_cfg.get(label, {})
            records.append(
                _record(
                    common,
                    pt,
                    label,
                    stats,
                    dcfg,
                    series.get(label)
                    or _short_hash({"setup": setup, "rng_layout": layout, "label": label}),
                )
            )


def _record(
    common: Mapping[str, Any],
    pt: PointResult,
    label: str,
    stats: DecoderStats,
    dcfg: Mapping[str, Any],
    series: str,
) -> Record:
    lo, hi = stats.ci95
    var = stats.ler_var
    return Record(
        **common,
        series=series,
        decoder=label,
        decoder_type=dcfg.get("type"),
        envelope=dcfg.get("envelope"),
        d=pt.d,
        p=pt.p,
        p_index=pt.p_index,
        rounds=pt.rounds,
        n=stats.patterns,
        m=stats.m,
        N=stats.shots,
        E=stats.errors,
        Q=stats.sum_sq,
        ler=stats.ler,
        var=var,
        se=math.sqrt(var) if var >= 0.0 else math.nan,
        ci_lo=lo,
        ci_hi=hi,
        solver_timeouts=stats.solver_timeouts,
        hard_timeouts=stats.hard_timeouts,
        flag_no_candidate=stats.flag_no_candidate,
        unmatched=stats.unmatched,
        decode_seconds=stats.decode_seconds,
        status=pt.status,
        stats=stats,
        paired=pt.paired,
    )
