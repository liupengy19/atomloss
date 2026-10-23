"""Paper figures from result files, built on :mod:`atomloss.analysis`.

>>> from atomloss import analysis as qa, plotting as qp
>>> ds = qa.load_results("results/near_threshold/*/*/p*_l*.json")
>>> with qp.style.paper_style():
...     fig = qp.threshold_vs_composition(ds.select(decoder_type=["envelope_mle", "average_mle"]))
...     fig.savefig("thresholds.pdf")

Every figure function takes a :class:`~atomloss.analysis.Dataset` (narrowed with ``select``) and
returns a ``matplotlib.figure.Figure`` built without ``pyplot`` (no global state, any backend);
single-panel figures also draw into a given ``ax`` so panels compose into combined figures.
Colours follow the decoder and markers the code everywhere (:mod:`~atomloss.plotting.names`);
error bars are 95 % intervals. The paper style is opt-in (:mod:`~atomloss.plotting.style`).

Modules: :mod:`~atomloss.plotting.names` and :mod:`~atomloss.plotting.style` (light, no matplotlib
at import), :mod:`~atomloss.plotting.rates` (rates against p), :mod:`~atomloss.plotting.threshold`
(thresholds, collapse, threshold tables), :mod:`~atomloss.plotting.distance` (effective distance,
distance scaling), :mod:`~atomloss.plotting.compare` (decoder ratios),
:mod:`~atomloss.plotting.cube` (configuration cube, square, panels). The figure functions are
re-exported here and imported on first use.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from atomloss.plotting import names, style

if TYPE_CHECKING:
    from atomloss.plotting.common import SeriesInfo, result_rows, save_figure, series_info
    from atomloss.plotting.compare import decoder_ratios
    from atomloss.plotting.cube import (
        PAPER_VERTICES,
        Vertex,
        configuration_cube,
        configuration_panels,
        cube_edges,
        cube_records,
        cube_rows,
        decoder_schedule_ablation,
    )
    from atomloss.plotting.distance import (
        distance_scaling,
        effective_distance_vs_composition,
        effective_distance_vs_distance,
        effective_distances,
        relative_distance_vs_composition,
        relative_distances,
    )
    from atomloss.plotting.rates import ler_vs_p, per_round_vs_p
    from atomloss.plotting.threshold import (
        collapse,
        fit_thresholds,
        threshold_rows,
        threshold_table,
        threshold_vs_composition,
        write_thresholds,
    )

_LAZY: dict[str, str] = {
    "SeriesInfo": "common",
    "result_rows": "common",
    "save_figure": "common",
    "series_info": "common",
    "decoder_ratios": "compare",
    "PAPER_VERTICES": "cube",
    "Vertex": "cube",
    "configuration_cube": "cube",
    "configuration_panels": "cube",
    "cube_edges": "cube",
    "cube_records": "cube",
    "cube_rows": "cube",
    "decoder_schedule_ablation": "cube",
    "distance_scaling": "distance",
    "effective_distance_vs_composition": "distance",
    "effective_distance_vs_distance": "distance",
    "effective_distances": "distance",
    "relative_distance_vs_composition": "distance",
    "relative_distances": "distance",
    "ler_vs_p": "rates",
    "per_round_vs_p": "rates",
    "collapse": "threshold",
    "fit_thresholds": "threshold",
    "threshold_rows": "threshold",
    "threshold_table": "threshold",
    "threshold_vs_composition": "threshold",
    "write_thresholds": "threshold",
}

__all__ = [
    "PAPER_VERTICES",
    "SeriesInfo",
    "Vertex",
    "collapse",
    "configuration_cube",
    "configuration_panels",
    "cube_edges",
    "cube_records",
    "cube_rows",
    "decoder_ratios",
    "decoder_schedule_ablation",
    "distance_scaling",
    "effective_distance_vs_composition",
    "effective_distance_vs_distance",
    "effective_distances",
    "fit_thresholds",
    "ler_vs_p",
    "names",
    "per_round_vs_p",
    "relative_distance_vs_composition",
    "relative_distances",
    "result_rows",
    "save_figure",
    "series_info",
    "style",
    "threshold_rows",
    "threshold_table",
    "threshold_vs_composition",
    "write_thresholds",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'atomloss.plotting' has no attribute {name!r}")
    value = getattr(importlib.import_module(f"atomloss.plotting.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
