"""Decoder comparisons: error-rate ratios with paired errors, and the McNemar test.

``R = P_A / P_B`` (or the ratio of per-round rates) with the delta-method error of ``ln R``,

    Var(ln R) = V_A/P_A² + V_B/P_B² − 2 C_AB/(P_A P_B),

where ``V`` are the cluster variances and ``C_AB`` the covariance of the two rates
(:func:`atomloss.results.stats.paired_covariance`). The covariance is used when both decoders
decoded the same shots, i.e. their records come from the same point of the same result file and
the point holds their :class:`~atomloss.results.PairStats`; otherwise the samples are independent
and ``C_AB = 0``. Paired comparisons also report McNemar's test on the discordant shots.

:func:`compare` matches the records of two selections on columns ``on`` (default: ``setup``,
``d``, ``p``), which pairs decoders within multi-decoder files and also across files of the same
setup (e.g. single-decoder files).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from atomloss.analysis.dataset import DESCRIBE
from atomloss.analysis.per_round import per_round_derivative, per_round_rate
from atomloss.results.schema import PairStats, pair_key
from atomloss.results.stats import Z95, McNemar, mcnemar, paired_covariance

if TYPE_CHECKING:
    from atomloss.analysis.dataset import Dataset, Record

__all__ = [
    "DEFAULT_ON",
    "Comparison",
    "compare",
    "compare_records",
    "match",
    "pair_stats",
    "ratio_array",
]

DEFAULT_ON: Final = ("setup", "d", "p")
_PAIR_INFO: Final = tuple(c for c in DESCRIBE if c not in ("decoder", "decoder_type", "envelope"))


def pair_stats(a: Record, b: Record) -> PairStats | None:
    """Pair statistics of ``a`` and ``b`` oriented as ``A|B``, when both come from the same point
    of the same file and the point recorded them."""
    if a.file != b.file or a.d != b.d or a.p_index != b.p_index or a.decoder == b.decoder:
        return None
    pair = a.paired.get(pair_key(a.decoder, b.decoder))
    if pair is not None:
        return pair
    pair = a.paired.get(pair_key(b.decoder, a.decoder))
    if pair is None:
        return None
    return PairStats(
        shots=pair.shots, a_only=pair.b_only, b_only=pair.a_only, sum_ka_kb=pair.sum_ka_kb
    )


@dataclass(frozen=True, slots=True, eq=False)
class Comparison:
    """``A`` versus ``B`` at one matched point."""

    key: Mapping[str, Any]  # values of the matching columns
    info: Mapping[str, Any]  # descriptive columns shared by both records
    a: Record
    b: Record
    per_round: bool
    value: float  # R = rate_A / rate_B
    se_log: float  # standard error of ln R
    ci: tuple[float, float]  # exp(ln R ± z se_log)
    cov: float  # Cov(P_A, P_B) used (0 for independent samples)
    pair: PairStats | None
    test: McNemar | None  # paired samples only

    @property
    def paired(self) -> bool:
        return self.pair is not None

    def row(self) -> dict[str, Any]:
        rate_a, rate_b = (
            (_eps(self.a), _eps(self.b)) if self.per_round else (self.a.ler, self.b.ler)
        )
        return {
            **self.key,
            **self.info,
            "a": self.a.decoder,
            "b": self.b.decoder,
            "rate_a": rate_a,
            "rate_b": rate_b,
            "ratio": self.value,
            "se_log": self.se_log,
            "ratio_lo": self.ci[0],
            "ratio_hi": self.ci[1],
            "paired": self.paired,
            "a_only": self.test.a_only if self.test else None,
            "b_only": self.test.b_only if self.test else None,
            "mcnemar_p": self.test.p_exact if self.test else None,
            "per_round": self.per_round,
        }


def _eps(r: Record) -> float:
    return float(per_round_rate(r.ler, r.rounds))


def _log_gain(r: Record) -> float:
    """``d ln ε / d ln P`` at the record's rate (signed: negative above 1/2 where ε is folded)."""
    eps = _eps(r)
    deriv = float(per_round_derivative(r.ler, r.rounds))
    sign = 1.0 if r.ler <= 0.5 else -1.0
    return sign * r.ler * deriv / eps if eps > 0 else math.nan


def compare_records(a: Record, b: Record, *, per_round: bool = False, z: float = Z95) -> Comparison:
    """Ratio of ``a`` to ``b`` (paired when :func:`pair_stats` finds their pair statistics)."""
    pair = pair_stats(a, b)
    cov = 0.0
    if pair is not None and a.stats is not None and b.stats is not None:
        cov = paired_covariance(a.stats, b.stats, pair)
    ga, gb = (_log_gain(a), _log_gain(b)) if per_round else (1.0, 1.0)
    rate_a, rate_b = (_eps(a), _eps(b)) if per_round else (a.ler, b.ler)
    if a.E <= 0 or b.E <= 0:
        value = rate_a / rate_b if rate_b > 0 else (math.inf if rate_a > 0 else math.nan)
        se, ci = math.inf, (0.0, math.inf)
    else:
        var_log = (
            ga * ga * a.var / (a.ler * a.ler)
            + gb * gb * b.var / (b.ler * b.ler)
            - 2.0 * ga * gb * cov / (a.ler * b.ler)
        )
        se = math.sqrt(max(var_log, 0.0)) if math.isfinite(var_log) else math.nan
        value = rate_a / rate_b
        ci = (value * math.exp(-z * se), value * math.exp(z * se))
    return Comparison(
        key={},
        info={},
        a=a,
        b=b,
        per_round=per_round,
        value=value,
        se_log=se,
        ci=ci,
        cov=cov,
        pair=pair,
        test=mcnemar(pair.a_only, pair.b_only) if pair is not None else None,
    )


def _criteria(sel: Mapping[str, Any] | str) -> dict[str, Any]:
    return {"decoder": sel} if isinstance(sel, str) else dict(sel)


def _key_value(value: Any) -> Any:
    if isinstance(value, float):
        return float(f"{value:.10g}")  # p grids written by different configs agree to ~1e-16
    if isinstance(value, list):
        return tuple(value)
    return value


def match(
    ds: Dataset,
    a: Mapping[str, Any] | str,
    b: Mapping[str, Any] | str,
    on: Sequence[str] = DEFAULT_ON,
) -> tuple[list[tuple[dict[str, Any], Record, Record]], int, int]:
    """Records of selection ``a`` and ``b`` (``select`` criteria, or a decoder label) with equal
    ``on`` columns: ``([(key, rec_a, rec_b), ...], unmatched_a, unmatched_b)``.

    Raises ``ValueError`` when a selection has several records with the same key (add columns to
    ``on`` or narrow the selection).
    """
    cols = tuple(on)
    sides = []
    for name, sel in (("a", a), ("b", b)):
        index: dict[tuple[Any, ...], Record] = {}
        for rec in ds.select(**_criteria(sel)):
            key = tuple(_key_value(rec.get(c)) for c in cols)
            if key in index:
                other = index[key]
                raise ValueError(
                    f"selection {name} has several records with {dict(zip(cols, key, strict=True))}"
                    f" ({other.file} [{other.decoder}], {rec.file} [{rec.decoder}]); "
                    "add columns to 'on' or narrow the selection"
                )
            index[key] = rec
        sides.append(index)
    index_a, index_b = sides
    pairs = [
        (dict(zip(cols, key, strict=True)), ra, index_b[key])
        for key, ra in index_a.items()
        if key in index_b and index_b[key] is not ra
    ]
    matched = {id(ra) for _, ra, _ in pairs}, {id(rb) for _, _, rb in pairs}
    return (
        pairs,
        sum(1 for r in index_a.values() if id(r) not in matched[0]),
        sum(1 for r in index_b.values() if id(r) not in matched[1]),
    )


def compare(
    ds: Dataset,
    a: Mapping[str, Any] | str,
    b: Mapping[str, Any] | str,
    *,
    on: Sequence[str] = DEFAULT_ON,
    per_round: bool = False,
    z: float = Z95,
) -> list[Comparison]:
    """:func:`compare_records` for every matched pair of :func:`match` (order of ``a``)."""
    out: list[Comparison] = []
    for key, ra, rb in match(ds, a, b, on)[0]:
        cmp = compare_records(ra, rb, per_round=per_round, z=z)
        info = {
            c: ra.get(c)
            for c in _PAIR_INFO
            if c not in key and _key_value(ra.get(c)) == _key_value(rb.get(c))
        }
        out.append(
            Comparison(
                key=key,
                info=info,
                a=ra,
                b=rb,
                per_round=per_round,
                value=cmp.value,
                se_log=cmp.se_log,
                ci=cmp.ci,
                cov=cmp.cov,
                pair=cmp.pair,
                test=cmp.test,
            )
        )
    return out


def ratio_array(comparisons: Sequence[Comparison]) -> tuple[np.ndarray, np.ndarray]:
    """``(ratio, se_log)`` arrays of a list of comparisons (for plotting)."""
    return (
        np.array([c.value for c in comparisons], dtype=np.float64),
        np.array([c.se_log for c in comparisons], dtype=np.float64),
    )
