"""Loss-pattern strategies (``[sampling.patterns]``) as bool matrices for ``LossSampler(forced=)``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

from atomloss.config.enums import PatternType

if TYPE_CHECKING:
    from atomloss.config.schema import PatternSpec


class _HasLossProb(Protocol):
    @property
    def loss_prob(self) -> np.ndarray: ...


def draw_patterns(
    model: _HasLossProb, n_patterns: int, rng: np.random.Generator, spec: PatternSpec
) -> np.ndarray:
    """bool [n_patterns, L] loss patterns drawn according to ``spec``.

    - BERNOULLI: every loss event independently with its probability (``LossSampler`` draws these
      itself when ``forced`` is None; this form is for tests and the reference sampler).
    - FIXED_COUNT: ``spec.count`` distinct events per pattern, a uniform subset.
    - FIXED_POSITION: the events ``spec.positions`` in every pattern.

    ``model`` is a ``LossModel`` (or ``LossSampler``: anything with ``loss_prob``).
    """
    if n_patterns < 0:
        raise ValueError(f"n_patterns must be >= 0, got {n_patterns}")
    prob = np.asarray(model.loss_prob, dtype=np.float64)
    num_loss = len(prob)
    match spec.type:
        case PatternType.BERNOULLI:
            return rng.random((n_patterns, num_loss)) < prob
        case PatternType.FIXED_COUNT:
            count = spec.count
            if not 0 <= count <= num_loss:
                raise ValueError(f"FIXED_COUNT count {count} exceeds the {num_loss} loss events")
            out = np.zeros((n_patterns, num_loss), dtype=np.bool_)
            if count and n_patterns:
                keys = rng.random((n_patterns, num_loss))
                chosen = np.argpartition(keys, count - 1, axis=1)[:, :count]
                np.put_along_axis(out, chosen, True, axis=1)
            return out
        case PatternType.FIXED_POSITION:
            positions = np.asarray(spec.positions, dtype=np.int64)
            if len(positions) and (positions.min() < 0 or positions.max() >= num_loss):
                raise ValueError(
                    f"FIXED_POSITION positions must lie in [0, {num_loss}), got {spec.positions}"
                )
            out = np.zeros((n_patterns, num_loss), dtype=np.bool_)
            out[:, positions] = True
            return out
    raise ValueError(f"unknown pattern type {spec.type}")
