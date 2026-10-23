"""atomloss.decoders: loss-aware decoders on ``atomloss.loss.ShotBatch`` input.

Light on import (no numpy, scipy, gurobipy or pymatching); the names below load lazily. Layers:
``base`` (Status, DecodeResult, protocols, shot inputs), ``problem`` (LossProblem), ``dem``
(SparseDEM), ``rows`` (EventRows), ``cache`` (PrepCache), ``gurobi`` (the MILP backend; the only
gurobipy user), ``registry`` (prepare_decoder) and one module per decoder type.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from atomloss.decoders.base import (
        DecodeResult,
        DecoderSession,
        PreparedDecoder,
        ProblemView,
        Status,
    )
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.dem import SparseDEM
    from atomloss.decoders.problem import LossProblem
    from atomloss.decoders.registry import prepare_decoder
    from atomloss.decoders.rows import EventRows

__all__ = [
    "DecodeResult",
    "DecoderSession",
    "EventRows",
    "LossProblem",
    "PrepCache",
    "PreparedDecoder",
    "ProblemView",
    "SparseDEM",
    "Status",
    "prepare_decoder",
]

_LAZY = {
    "DecodeResult": "atomloss.decoders.base",
    "DecoderSession": "atomloss.decoders.base",
    "PreparedDecoder": "atomloss.decoders.base",
    "ProblemView": "atomloss.decoders.base",
    "Status": "atomloss.decoders.base",
    "PrepCache": "atomloss.decoders.cache",
    "SparseDEM": "atomloss.decoders.dem",
    "LossProblem": "atomloss.decoders.problem",
    "prepare_decoder": "atomloss.decoders.registry",
    "EventRows": "atomloss.decoders.rows",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
