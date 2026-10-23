"""Analysis of result files: tidy dataset, per-round rates, fits, thresholds, comparisons.

>>> from atomloss import analysis as qa
>>> ds = qa.load_results("results/near_threshold/**/*.json")
>>> mle = ds.select(decoder="envelope_mle", variant="MIDSWAP", experiment="MEMORY")
>>> fits = qa.threshold(mle)                     # one collapse fit per series
>>> slopes = qa.effective_distance(mle)          # per series and distance

Modules: :mod:`~atomloss.analysis.dataset` (``load_results``, ``Dataset``),
:mod:`~atomloss.analysis.per_round`, :mod:`~atomloss.analysis.fits` (WLS, binomial GLM),
:mod:`~atomloss.analysis.effective_distance`, :mod:`~atomloss.analysis.threshold` (collapse,
crossings), :mod:`~atomloss.analysis.distance_scaling`, :mod:`~atomloss.analysis.compare`,
:mod:`~atomloss.analysis.timeouts`, :mod:`~atomloss.analysis.table`. Imports numpy; scipy only when
a threshold is fitted.
"""

from __future__ import annotations

from atomloss.analysis.compare import Comparison, compare, compare_records, match, pair_stats
from atomloss.analysis.dataset import DESCRIBE, Dataset, Group, Record, Skipped, load_results
from atomloss.analysis.distance_scaling import (
    DistanceScaling,
    distance_scaling,
    fit_distance_scaling,
)
from atomloss.analysis.effective_distance import (
    EffectiveDistance,
    RelativeDistance,
    effective_distance,
    fit_effective_distance,
    mean_relative_distance,
)
from atomloss.analysis.fits import LinearFit, dispersion, per_round_glm, weighted_linear_fit
from atomloss.analysis.per_round import (
    PerRound,
    fold,
    ler_from_per_round,
    per_round,
    per_round_ci,
    per_round_derivative,
    per_round_rate,
    per_round_se,
)
from atomloss.analysis.table import format_table, write_rows
from atomloss.analysis.threshold import (
    CollapseFit,
    Crossing,
    CrossingFit,
    ThresholdFit,
    collapse_model,
    crossing_point,
    crossings,
    fit_crossing,
    fit_threshold,
    threshold,
)
from atomloss.analysis.timeouts import TimeoutBounds, timeout_bounds, timeouts

__all__ = [
    "DESCRIBE",
    "CollapseFit",
    "Comparison",
    "Crossing",
    "CrossingFit",
    "Dataset",
    "DistanceScaling",
    "EffectiveDistance",
    "Group",
    "LinearFit",
    "PerRound",
    "Record",
    "RelativeDistance",
    "Skipped",
    "ThresholdFit",
    "TimeoutBounds",
    "collapse_model",
    "compare",
    "compare_records",
    "crossing_point",
    "crossings",
    "dispersion",
    "distance_scaling",
    "effective_distance",
    "fit_crossing",
    "fit_distance_scaling",
    "fit_effective_distance",
    "fit_threshold",
    "fold",
    "format_table",
    "ler_from_per_round",
    "load_results",
    "match",
    "mean_relative_distance",
    "pair_stats",
    "per_round",
    "per_round_ci",
    "per_round_derivative",
    "per_round_glm",
    "per_round_rate",
    "per_round_se",
    "threshold",
    "timeout_bounds",
    "timeouts",
    "weighted_linear_fit",
    "write_rows",
]
