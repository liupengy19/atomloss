"""Result schema, statistics, I/O, resume ledger and provenance (``atomloss.result/1``).

Importing this package does not import numpy; only ``DecoderStats.add_chunk`` and
``PairStats.add_chunk`` import it when called.
"""

from __future__ import annotations

from atomloss.results import provenance, stats
from atomloss.results.io import (
    ResultPathWarning,
    load_result,
    result_path,
    save_result,
    shots_dir,
    strict_json_loads,
)
from atomloss.results.ledger import (
    LEDGER_VERSION,
    Ledger,
    LedgerError,
    LedgerLocked,
    LedgerMismatch,
    LedgerWarning,
    ledger_locked,
    ledger_path,
    replay,
)
from atomloss.results.merge import MergeError, merge_key, merge_results
from atomloss.results.provenance import collect as collect_provenance
from atomloss.results.schema import (
    RESULT_FORMAT,
    STATUSES,
    DecoderStats,
    PairStats,
    PointResult,
    ResultFile,
    ResultFormatError,
    pair_key,
)
from atomloss.results.stats import (
    Z95,
    McNemar,
    Ratio,
    cluster_variance,
    effective_shots,
    mcnemar,
    paired_covariance,
    ratio,
    timeout_bounds,
    wilson_ci,
    wilson_interval,
)

__all__ = [
    "LEDGER_VERSION",
    "RESULT_FORMAT",
    "STATUSES",
    "Z95",
    "DecoderStats",
    "Ledger",
    "LedgerError",
    "LedgerLocked",
    "LedgerMismatch",
    "LedgerWarning",
    "McNemar",
    "MergeError",
    "PairStats",
    "PointResult",
    "Ratio",
    "ResultFile",
    "ResultFormatError",
    "ResultPathWarning",
    "cluster_variance",
    "collect_provenance",
    "effective_shots",
    "ledger_locked",
    "ledger_path",
    "load_result",
    "mcnemar",
    "merge_key",
    "merge_results",
    "pair_key",
    "paired_covariance",
    "provenance",
    "ratio",
    "replay",
    "result_path",
    "save_result",
    "shots_dir",
    "stats",
    "strict_json_loads",
    "timeout_bounds",
    "wilson_ci",
    "wilson_interval",
]
