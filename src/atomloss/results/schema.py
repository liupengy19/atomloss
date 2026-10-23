"""Result schema ``atomloss.result/1``: per-decoder sufficient statistics, points and result files.

A result file holds one config: the normalized config dict and its hashes, provenance, and one
:class:`PointResult` per ``(d, p)``. Each point stores, per decoder label, the sufficient
statistics of :mod:`atomloss.results.stats` (:class:`DecoderStats`) and, per pair of labels decoded
on the same shots, :class:`PairStats`. Derived values (``ler``, ``ler_se``, ``ci95``) are written
for convenience and ignored on load.

Status strings, for points and files: ``running``, ``done`` (``min_errors`` reached),
``max_shots`` / ``max_time`` (stopped by a guard) and ``failed``.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Final

from atomloss.results import stats as _stats

if TYPE_CHECKING:
    import os

    import numpy as np

__all__ = [
    "RESULT_FORMAT",
    "STATUSES",
    "DecoderStats",
    "PairStats",
    "PointResult",
    "ResultFile",
    "ResultFormatError",
    "pair_key",
]

RESULT_FORMAT: Final = "atomloss.result/1"
STATUSES: Final = ("running", "done", "max_shots", "max_time", "failed")

# Per-shot decoder status codes, mirroring ``atomloss.decoders.base.Status`` (results must not
# import the decoders package). TIMEOUT_INCUMBENT, TIMEOUT_NO_INCUMBENT and WORK_LIMIT are solver
# timeouts.
_SOLVER_TIMEOUT_CODES: Final = (1, 2, 3)
_FLAG_NO_CANDIDATE: Final = 4
_HARD_TIMEOUT: Final = 5
_UNMATCHED: Final = 6
_NUM_STATUS_CODES: Final = 7

# Integer counters of DecoderStats (checked by ``validate``).
_COUNTERS: Final = (
    "patterns",
    "shots",
    "errors",
    "sum_sq",
    "solver_timeouts",
    "hard_timeouts",
    "flag_no_candidate",
    "unmatched",
)

_DERIVED_KEYS: Final = ("ler", "ler_se", "ci95")


class ResultFormatError(ValueError):
    """Data does not follow the ``atomloss.result/1`` schema (message starts with the key path)."""


def pair_key(a: str, b: str) -> str:
    """Key of the paired statistics of decoder labels ``a`` and ``b`` in ``PointResult.paired``."""
    return f"{a}|{b}"


# --------------------------------------------------------------------------------------------
# Sufficient statistics
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class DecoderStats:
    """Sufficient statistics of one decoder at one point; merging sums every field exactly.

    ``k_i`` is the number of failed shots among the ``m`` shots of loss pattern ``i``:
    ``errors = Σ k_i`` and ``sum_sq = Σ k_i²``. The other counters count shots by decoder status;
    ``unmatched`` (matching decoders: no perfect matching, predicted 0) is optional on load and
    reads as 0 when missing.
    """

    patterns: int = 0
    m: int = 1  # shots per pattern
    shots: int = 0  # patterns * m
    errors: int = 0
    sum_sq: int = 0
    solver_timeouts: int = 0  # TIMEOUT_INCUMBENT, TIMEOUT_NO_INCUMBENT, WORK_LIMIT
    hard_timeouts: int = 0  # HARD_TIMEOUT (watchdog kill; naive-matching fallback)
    flag_no_candidate: int = 0  # FLAG_NO_CANDIDATE (shot still solved)
    decode_seconds: float = 0.0
    unmatched: int = 0  # UNMATCHED (syndrome without a perfect matching; predicted 0)

    def __post_init__(self) -> None:
        if isinstance(self.m, bool) or not isinstance(self.m, int) or self.m < 1:
            raise ValueError(f"m must be a positive int, got {self.m!r}")

    def add_chunk(self, errors_per_pattern: np.ndarray, status: np.ndarray, seconds: float) -> None:
        """Accumulate one decoded chunk.

        ``errors_per_pattern``: int [n] failures per pattern (``ShotBatch.errors_per_pattern``);
        ``status``: uint8 [n*m] decoder status per shot; ``seconds``: decoder wall time.
        """
        import numpy as np

        k = np.asarray(errors_per_pattern)
        codes = np.asarray(status)
        if k.ndim != 1 or (k.size and k.dtype.kind not in "iub"):
            raise ValueError(f"errors_per_pattern must be a 1-D int array, got {k.dtype}{k.shape}")
        n = int(k.size)
        if codes.shape != (n * self.m,) or (codes.size and codes.dtype.kind not in "iu"):
            raise ValueError(
                f"status must be an int array of shape ({n * self.m},), got {codes.dtype}{codes.shape}"
            )
        seconds = float(seconds)
        if not (math.isfinite(seconds) and seconds >= 0.0):
            raise ValueError(f"seconds must be finite and >= 0, got {seconds}")
        if n == 0:
            self.decode_seconds += seconds
            return
        k = k.astype(np.int64, copy=False)
        if int(k.min()) < 0 or int(k.max()) > self.m:
            raise ValueError(f"errors per pattern must lie in [0, m={self.m}]")
        counts = np.bincount(codes.astype(np.int64, copy=False), minlength=_NUM_STATUS_CODES)
        if counts.size > _NUM_STATUS_CODES:
            raise ValueError(f"unknown decoder status code {counts.size - 1}")
        self.patterns += n
        self.shots += n * self.m
        self.errors += int(k.sum())
        self.sum_sq += int(np.dot(k, k))
        self.solver_timeouts += int(counts[list(_SOLVER_TIMEOUT_CODES)].sum())
        self.flag_no_candidate += int(counts[_FLAG_NO_CANDIDATE])
        self.hard_timeouts += int(counts[_HARD_TIMEOUT])
        self.unmatched += int(counts[_UNMATCHED])
        self.decode_seconds += seconds

    def merge(self, other: DecoderStats) -> DecoderStats:
        """Exact combination of two disjoint sets of patterns (requires equal ``m``)."""
        if self.m != other.m:
            raise ValueError(f"cannot merge statistics with m={self.m} and m={other.m}")
        return DecoderStats(
            patterns=self.patterns + other.patterns,
            m=self.m,
            shots=self.shots + other.shots,
            errors=self.errors + other.errors,
            sum_sq=self.sum_sq + other.sum_sq,
            solver_timeouts=self.solver_timeouts + other.solver_timeouts,
            hard_timeouts=self.hard_timeouts + other.hard_timeouts,
            flag_no_candidate=self.flag_no_candidate + other.flag_no_candidate,
            decode_seconds=self.decode_seconds + other.decode_seconds,
            unmatched=self.unmatched + other.unmatched,
        )

    @property
    def ler(self) -> float:
        """Logical error rate per shot ``E/N`` (nan without shots)."""
        return self.errors / self.shots if self.shots > 0 else math.nan

    @property
    def ler_var(self) -> float:
        """Cluster variance ``s1²/n`` of :attr:`ler` (see :func:`stats.cluster_variance`)."""
        return _stats.cluster_variance(self.patterns, self.m, self.errors, self.sum_sq)

    @property
    def ler_se(self) -> float:
        return math.sqrt(self.ler_var)

    @property
    def ci95(self) -> tuple[float, float]:
        """95 % Wilson interval with the effective sample size of the cluster variance."""
        if self.shots <= 0:
            return (0.0, 1.0)
        return _stats.wilson_ci(self.errors, self.shots, self.ler_var, patterns=self.patterns)

    @property
    def timeouts(self) -> int:
        """Shots whose prediction is not a proven optimum (solver plus hard timeouts)."""
        return self.solver_timeouts + self.hard_timeouts

    def validate(self) -> None:
        """Raise ``ValueError`` unless the fields are consistent sufficient statistics."""
        for name in _COUNTERS:
            value = getattr(self, name)
            if not _is_int(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        n, m, e, q = self.patterns, self.m, self.errors, self.sum_sq
        if self.shots != n * m:
            raise ValueError(f"shots={self.shots} != patterns*m={n * m}")
        if e > self.shots:
            raise ValueError(f"errors={e} exceed shots={self.shots}")
        # 0 <= k_i <= m implies E <= Q <= min(m E, E²) and n Q >= E².
        if not (e <= q <= min(m * e, e * e) and n * q >= e * e):
            raise ValueError(f"sum_sq={q} is inconsistent with errors={e}, patterns={n}, m={m}")
        flagged = self.solver_timeouts + self.hard_timeouts + self.flag_no_candidate
        if flagged + self.unmatched > self.shots:
            raise ValueError("status counters exceed shots")
        if not (math.isfinite(self.decode_seconds) and self.decode_seconds >= 0.0):
            raise ValueError(f"decode_seconds must be finite and >= 0, got {self.decode_seconds}")

    def to_dict(self) -> dict[str, Any]:
        has_shots = self.shots > 0
        return {
            "patterns": self.patterns,
            "m": self.m,
            "shots": self.shots,
            "errors": self.errors,
            "sum_sq": self.sum_sq,
            "solver_timeouts": self.solver_timeouts,
            "hard_timeouts": self.hard_timeouts,
            "flag_no_candidate": self.flag_no_candidate,
            "unmatched": self.unmatched,
            "decode_seconds": self.decode_seconds,
            # Derived, ignored on load.
            "ler": self.ler if has_shots else None,
            "ler_se": self.ler_se if has_shots else None,
            "ci95": list(self.ci95),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DecoderStats:
        return cls._parse(data, "decoder")

    @classmethod
    def _parse(cls, data: Any, path: str) -> DecoderStats:
        r = _Reader(data, path, ignore=_DERIVED_KEYS)
        m = r.get_int("m")
        if m < 1:
            raise ResultFormatError(f"{path}.m: must be >= 1, got {m}")
        obj = cls(
            patterns=r.get_int("patterns"),
            m=m,
            shots=r.get_int("shots"),
            errors=r.get_int("errors"),
            sum_sq=r.get_int("sum_sq"),
            solver_timeouts=r.get_int("solver_timeouts", 0),
            hard_timeouts=r.get_int("hard_timeouts", 0),
            flag_no_candidate=r.get_int("flag_no_candidate", 0),
            decode_seconds=r.get_float("decode_seconds", 0.0),
            unmatched=r.get_int("unmatched", 0),
        )
        r.finish()
        try:
            obj.validate()
        except ValueError as exc:
            raise ResultFormatError(f"{path}: {exc}") from None
        return obj


@dataclass(slots=True)
class PairStats:
    """Paired statistics of decoders A and B on the same shots (key ``"A|B"``).

    ``a_only`` / ``b_only`` count shots where only A / only B failed (McNemar);
    ``sum_ka_kb = Σ_i k_A,i k_B,i`` over the shared patterns (covariance of the two rates).
    """

    shots: int = 0
    a_only: int = 0
    b_only: int = 0
    sum_ka_kb: int = 0

    def add_chunk(self, failed_a: np.ndarray, failed_b: np.ndarray, m: int) -> None:
        """Accumulate bool [n*m] failure masks in the replica-major ``ShotBatch`` layout."""
        import numpy as np

        if isinstance(m, bool) or not isinstance(m, int) or m < 1:
            raise ValueError(f"m must be a positive int, got {m!r}")
        fa = np.asarray(failed_a, dtype=np.bool_)
        fb = np.asarray(failed_b, dtype=np.bool_)
        if fa.ndim != 1 or fa.shape != fb.shape or fa.size % m:
            raise ValueError(f"failure masks must be equal 1-D arrays of a multiple of m={m} shots")
        ka = fa.reshape(m, -1).sum(axis=0, dtype=np.int64)
        kb = fb.reshape(m, -1).sum(axis=0, dtype=np.int64)
        self.shots += int(fa.size)
        self.a_only += int(np.count_nonzero(fa & ~fb))
        self.b_only += int(np.count_nonzero(fb & ~fa))
        self.sum_ka_kb += int(np.dot(ka, kb))

    def merge(self, other: PairStats) -> PairStats:
        return PairStats(
            shots=self.shots + other.shots,
            a_only=self.a_only + other.a_only,
            b_only=self.b_only + other.b_only,
            sum_ka_kb=self.sum_ka_kb + other.sum_ka_kb,
        )

    def validate(self) -> None:
        for name in ("shots", "a_only", "b_only", "sum_ka_kb"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        if self.a_only + self.b_only > self.shots:
            raise ValueError("a_only + b_only exceed shots")

    def to_dict(self) -> dict[str, Any]:
        return {
            "shots": self.shots,
            "a_only": self.a_only,
            "b_only": self.b_only,
            "sum_ka_kb": self.sum_ka_kb,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PairStats:
        return cls._parse(data, "pair")

    @classmethod
    def _parse(cls, data: Any, path: str) -> PairStats:
        r = _Reader(data, path)
        obj = cls(
            shots=r.get_int("shots"),
            a_only=r.get_int("a_only"),
            b_only=r.get_int("b_only"),
            sum_ka_kb=r.get_int("sum_ka_kb"),
        )
        r.finish()
        try:
            obj.validate()
        except ValueError as exc:
            raise ResultFormatError(f"{path}: {exc}") from None
        return obj


# --------------------------------------------------------------------------------------------
# Points and files
# --------------------------------------------------------------------------------------------


@dataclass(slots=True)
class PointResult:
    """Results of one ``(d, p)`` point for every decoder of the config."""

    d: int
    p: float
    p_index: int
    rounds: int
    status: str = "running"
    circuit: dict[str, Any] = field(default_factory=dict)  # sha256, num_qubits, num_detectors, ...
    loops: int = 0
    loop_shots: list[int] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)  # wall / sample / prepare / ...
    decoders: dict[str, DecoderStats] = field(default_factory=dict)
    paired: dict[str, PairStats] = field(default_factory=dict)  # pair_key(a, b) -> stats
    extra: dict[str, Any] = field(default_factory=dict)  # free-form annotations, round-tripped

    @property
    def key(self) -> tuple[int, int]:
        return (self.d, self.p_index)

    def validate(self) -> None:
        """Raise ``ValueError`` unless fields, decoder statistics and pairs are consistent.

        Every decoder shares ``m``; a pair ``"a|b"`` names two decoders of the point, covers at most
        the shots both decoded (a whole number of patterns) and its counts fit their errors.
        """
        for name in ("d", "p_index", "rounds", "loops"):
            value = getattr(self, name)
            minimum = 1 if name in ("d", "rounds") else 0
            if not _is_int(value) or value < minimum:
                raise ValueError(f"{name} must be an int >= {minimum}, got {value!r}")
        if not (_is_number(self.p) and 0.0 < self.p <= 1.0):
            raise ValueError(f"p must be a number in (0, 1], got {self.p!r}")
        _check_status(self.status, "status")
        shots = self.loop_shots
        # Fast path (plain non-negative ints); the loop below only runs to name the culprit.
        if not (all(type(v) is int for v in shots) and (not shots or min(shots) >= 0)):
            for i, v in enumerate(shots):
                if not _is_int(v) or v < 0:
                    raise ValueError(f"loop_shots[{i}] must be an int >= 0, got {v!r}")
        for key, value in self.seconds.items():
            if not _is_number(value):
                raise ValueError(f"seconds.{key} must be a finite number, got {value!r}")
        for label, stats in self.decoders.items():
            try:
                stats.validate()
            except ValueError as exc:
                raise ValueError(f"decoders.{label}: {exc}") from None
        ms = {stats.m for stats in self.decoders.values()}
        if len(ms) > 1:
            raise ValueError(f"decoders disagree on m (shots per pattern): {sorted(ms)}")
        for key, pair in self.paired.items():
            try:
                pair.validate()
                self._check_pair(key, pair)
            except ValueError as exc:
                raise ValueError(f"paired.{key}: {exc}") from None

    def _check_pair(self, key: str, pair: PairStats) -> None:
        a_label, sep, b_label = key.partition("|")
        a, b = self.decoders.get(a_label), self.decoders.get(b_label)
        if not sep or a is None or b is None or a_label == b_label:
            raise ValueError(f"key must be 'a|b' with two decoder labels of {list(self.decoders)}")
        m = a.m
        if pair.shots % m or pair.shots > min(a.shots, b.shots):
            raise ValueError(
                f"shots={pair.shots} must be a multiple of m={m} and <= the shots of both "
                f"decoders ({a.shots}, {b.shots})"
            )
        if pair.a_only > a.errors or pair.b_only > b.errors:
            raise ValueError(f"a_only/b_only exceed the errors of {a_label!r}/{b_label!r}")
        # k_A k_B <= m min(k_A, k_B); for m = 1, sum_ka_kb counts the shots where both failed.
        if pair.sum_ka_kb > m * min(a.errors, b.errors) or (
            m == 1
            and (pair.a_only + pair.sum_ka_kb > a.errors or pair.b_only + pair.sum_ka_kb > b.errors)
        ):
            raise ValueError(f"sum_ka_kb={pair.sum_ka_kb} is inconsistent with the decoder errors")

    def to_dict(self) -> dict[str, Any]:
        _check_status(self.status, f"point(d={self.d}, p_index={self.p_index}).status")
        return {
            "d": self.d,
            "p": self.p,
            "p_index": self.p_index,
            "rounds": self.rounds,
            "status": self.status,
            "circuit": dict(self.circuit),
            "loops": self.loops,
            "loop_shots": list(self.loop_shots),
            "seconds": dict(self.seconds),
            "decoders": {label: s.to_dict() for label, s in self.decoders.items()},
            "paired": {key: s.to_dict() for key, s in self.paired.items()},
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PointResult:
        return cls._parse(data, "point")

    @classmethod
    def _parse(cls, data: Any, path: str) -> PointResult:
        r = _Reader(data, path)
        status = r.get_str("status")
        _check_status(status, f"{path}.status")
        loop_shots = r.get_list("loop_shots", [])
        if not all(type(v) is int for v in loop_shots):
            for i, v in enumerate(loop_shots):
                _expect_int(v, f"{path}.loop_shots[{i}]")
        seconds = r.get_dict("seconds", {})
        for k, v in seconds.items():
            _expect_float(v, f"{path}.seconds.{k}")
        obj = cls(
            d=r.get_int("d"),
            p=r.get_float("p"),
            p_index=r.get_int("p_index"),
            rounds=r.get_int("rounds"),
            status=status,
            circuit=r.get_dict("circuit", {}),
            loops=r.get_int("loops", 0),
            loop_shots=list(loop_shots),
            seconds={k: float(v) for k, v in seconds.items()},
            decoders={
                label: DecoderStats._parse(v, f"{path}.decoders.{label}")
                for label, v in r.get_dict("decoders", {}).items()
            },
            paired={
                key: PairStats._parse(v, f"{path}.paired.{key}")
                for key, v in r.get_dict("paired", {}).items()
            },
            extra=r.get_dict("extra", {}),
        )
        r.finish()
        try:
            obj.validate()
        except ValueError as exc:
            raise ResultFormatError(f"{path}: {exc}") from None
        return obj


@dataclass(slots=True)
class ResultFile:
    """One result file (``atomloss.result/1``) of one config."""

    format: ClassVar[str] = RESULT_FORMAT
    config: dict[str, Any]  # normalized config (Config.to_dict())
    config_hash: str
    physics_hash: str
    rng_layout: int
    provenance: dict[str, Any] = field(default_factory=dict)
    status: str = "running"
    points: list[PointResult] = field(default_factory=list)

    def validate(self) -> None:
        """Raise ``ValueError`` unless the file is consistent (see ``PointResult.validate``)."""
        _check_status(self.status, "status")
        if not _is_int(self.rng_layout):
            raise ValueError(f"rng_layout must be an int, got {self.rng_layout!r}")
        seen: set[tuple[int, int]] = set()
        for i, pt in enumerate(self.points):
            try:
                pt.validate()
            except ValueError as exc:
                raise ValueError(f"points[{i}]: {exc}") from None
            if pt.key in seen:
                raise ValueError(f"points[{i}]: duplicate point d={pt.d}, p_index={pt.p_index}")
            seen.add(pt.key)

    def point(self, d: int, p_index: int) -> PointResult | None:
        """The point with this distance and sweep index, if present."""
        for pt in self.points:
            if pt.d == d and pt.p_index == p_index:
                return pt
        return None

    def to_dict(self) -> dict[str, Any]:
        _check_status(self.status, "result.status")
        return {
            "format": RESULT_FORMAT,
            "config": self.config,
            "config_hash": self.config_hash,
            "physics_hash": self.physics_hash,
            "rng_layout": self.rng_layout,
            "provenance": self.provenance,
            "status": self.status,
            "points": [pt.to_dict() for pt in self.points],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResultFile:
        path = "result"
        r = _Reader(data, path)
        fmt = r.get_str("format")
        if fmt != RESULT_FORMAT:
            raise ResultFormatError(
                f"{path}.format: unsupported {fmt!r}, expected {RESULT_FORMAT!r}"
            )
        status = r.get_str("status")
        _check_status(status, f"{path}.status")
        obj = cls(
            config=r.get_dict("config"),
            config_hash=r.get_str("config_hash"),
            physics_hash=r.get_str("physics_hash"),
            rng_layout=r.get_int("rng_layout"),
            provenance=r.get_dict("provenance", {}),
            status=status,
            points=[
                PointResult._parse(v, f"{path}.points[{i}]")
                for i, v in enumerate(r.get_list("points", []))
            ],
        )
        r.finish()
        try:
            obj.validate()
        except ValueError as exc:
            raise ResultFormatError(f"{path}.{exc}") from None
        return obj

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write atomically as JSON (see :func:`atomloss.results.io.save_result`)."""
        from atomloss.results.io import save_result

        save_result(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> ResultFile:
        from atomloss.results.io import load_result

        return load_result(path)


# --------------------------------------------------------------------------------------------
# Strict parsing helpers
# --------------------------------------------------------------------------------------------

_MISSING: Final = object()


def _is_int(value: object) -> bool:
    """Python or numpy integer (not bool); numpy scalars are converted when saving."""
    kind = type(value)
    if kind is int:  # fast path: ABC checks (numbers.Integral) cost ~10x more
        return True
    return kind is not bool and isinstance(value, numbers.Integral)


def _is_number(value: object) -> bool:
    """Finite Python or numpy real number (not bool)."""
    if type(value) is float or type(value) is int:
        return math.isfinite(value)
    return isinstance(value, numbers.Real) and type(value) is not bool and math.isfinite(value)


def _check_status(status: object, path: str) -> None:
    if status not in STATUSES:
        raise ResultFormatError(f"{path}: invalid status {status!r}, expected one of {STATUSES}")


def _expect_int(value: object, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResultFormatError(f"{path}: expected an integer, got {value!r}")
    return value


def _expect_float(value: object, path: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ResultFormatError(f"{path}: expected a number, got {value!r}")
    return float(value)


class _Reader:
    """Typed, strict access to one JSON object; unknown keys are errors (see :meth:`finish`)."""

    __slots__ = ("_data", "_path", "_seen")

    def __init__(self, data: Any, path: str, ignore: tuple[str, ...] = ()) -> None:
        if not isinstance(data, Mapping):
            raise ResultFormatError(f"{path}: expected an object, got {type(data).__name__}")
        self._data: Mapping[str, Any] = data
        self._path = path
        self._seen: set[str] = set(ignore)

    def _get(self, key: str, default: Any) -> Any:
        self._seen.add(key)
        if key in self._data:
            return self._data[key]
        if default is _MISSING:
            raise ResultFormatError(f"{self._path}.{key}: missing")
        return default

    def get_int(self, key: str, default: Any = _MISSING) -> int:
        return _expect_int(self._get(key, default), f"{self._path}.{key}")

    def get_float(self, key: str, default: Any = _MISSING) -> float:
        return _expect_float(self._get(key, default), f"{self._path}.{key}")

    def get_str(self, key: str, default: Any = _MISSING) -> str:
        value = self._get(key, default)
        if not isinstance(value, str):
            raise ResultFormatError(f"{self._path}.{key}: expected a string, got {value!r}")
        return value

    def get_dict(self, key: str, default: Any = _MISSING) -> dict[str, Any]:
        value = self._get(key, default)
        if not isinstance(value, Mapping):
            raise ResultFormatError(f"{self._path}.{key}: expected an object, got {value!r}")
        return dict(value)

    def get_list(self, key: str, default: Any = _MISSING) -> list[Any]:
        value = self._get(key, default)
        if not isinstance(value, list):
            raise ResultFormatError(f"{self._path}.{key}: expected a list, got {value!r}")
        return value

    def finish(self) -> None:
        unknown = sorted(set(self._data) - self._seen)
        if unknown:
            raise ResultFormatError(f"{self._path}: unknown keys {unknown}")
