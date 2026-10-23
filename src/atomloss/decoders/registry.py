"""Decoder registry: ``prepare_decoder`` dispatches on ``cfg.type`` to ``decoders/<type>.py``.

Every decoder module exposes ``prepare(problem, cfg, *, map_fn, cache) -> PreparedDecoder`` and is
imported only when a decoder of its type is prepared, so loading configs or the registry never
imports gurobipy or pymatching.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from atomloss.config.enums import DecoderType

if TYPE_CHECKING:
    from atomloss.config.decoders import DecoderConfig
    from atomloss.decoders.base import MapFn, PreparedDecoder
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem

__all__ = ["DECODER_MODULES", "prepare_decoder"]

DECODER_MODULES: Mapping[DecoderType, str] = MappingProxyType(
    {t: f"atomloss.decoders.{t.value}" for t in DecoderType}
)


def prepare_decoder(
    problem: LossProblem,
    cfg: DecoderConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> PreparedDecoder:
    """Prepare decoder ``cfg`` on ``problem`` (in the parent process, before forking workers).

    ``problem`` must have been built with the config's filters (``cfg.detectors``,
    ``cfg.observable``); ``map_fn`` parallelises expensive precomputations (e.g. ``Pool.imap``)
    and ``cache`` stores them on disk (None: no disk cache).
    """
    if set(problem.detectors) != set(cfg.detectors) or problem.observable != cfg.observable:
        raise ValueError(
            f"decoder filters (detectors {list(cfg.detectors)}, observable {cfg.observable!r}) "
            f"differ from the problem's ({list(problem.detectors)}, {problem.observable!r})"
        )
    module = importlib.import_module(DECODER_MODULES[cfg.type])
    return module.prepare(problem, cfg, map_fn=map_fn, cache=cache)
