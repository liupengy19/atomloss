"""draw_patterns: BERNOULLI, FIXED_COUNT and FIXED_POSITION loss-pattern strategies."""

from __future__ import annotations

import numpy as np
import pytest
import stim

from atomloss.config.enums import PatternType
from atomloss.config.schema import PatternSpec
from atomloss.loss import LossModel, LossSampler, draw_patterns

CIRCUIT = stim.Circuit(
    """
    R 0 1 2 3
    I_ERROR[loss](0.1) 0 1
    I_ERROR[loss](0.3) 2 3
    CX 0 1 2 3
    I_ERROR[loss](0.2) 0 1 2 3
    M 0 1 2 3
    DETECTOR rec[-1]
    """
)
MODEL = LossModel.from_circuit(CIRCUIT)


def test_bernoulli_rates() -> None:
    n = 200_000
    patterns = draw_patterns(MODEL, n, np.random.default_rng(1), PatternSpec())
    assert patterns.shape == (n, MODEL.num_loss) and patterns.dtype == np.bool_
    z = (patterns.mean(0) - MODEL.loss_prob) / np.sqrt(MODEL.loss_prob * (1 - MODEL.loss_prob) / n)
    assert np.abs(z).max() < 5


def test_fixed_count_is_a_uniform_subset() -> None:
    n, count = 100_000, 3
    spec = PatternSpec(type=PatternType.FIXED_COUNT, count=count)
    patterns = draw_patterns(MODEL, n, np.random.default_rng(2), spec)
    assert (patterns.sum(1) == count).all()
    p = count / MODEL.num_loss
    z = (patterns.mean(0) - p) / np.sqrt(p * (1 - p) / n)
    assert np.abs(z).max() < 5
    # All C(8, 3) = 56 subsets appear about equally often.
    codes = patterns @ (1 << np.arange(MODEL.num_loss))
    freq = np.unique(codes, return_counts=True)[1]
    assert len(freq) == 56
    assert np.abs(freq - n / 56).max() < 5 * np.sqrt(n / 56)


def test_fixed_position() -> None:
    spec = PatternSpec(type=PatternType.FIXED_POSITION, positions=(5, 1))
    patterns = draw_patterns(MODEL, 7, np.random.default_rng(3), spec)
    assert patterns.shape == (7, MODEL.num_loss)
    assert (patterns.nonzero()[1].reshape(7, 2) == [1, 5]).all()


def test_errors() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="exceeds"):
        draw_patterns(MODEL, 2, rng, PatternSpec(type=PatternType.FIXED_COUNT, count=9))
    with pytest.raises(ValueError, match="positions"):
        draw_patterns(MODEL, 2, rng, PatternSpec(type=PatternType.FIXED_POSITION, positions=(8,)))


def test_patterns_feed_the_sampler() -> None:
    spec = PatternSpec(type=PatternType.FIXED_COUNT, count=2)
    forced = draw_patterns(MODEL, 13, np.random.default_rng(4), spec)
    batch = LossSampler(CIRCUIT, 0.0).sample(13, 2, 5, forced=forced, return_patterns=True)
    assert batch.loss_patterns is not None
    got = np.unpackbits(batch.loss_patterns, axis=1, count=13, bitorder="little").T
    np.testing.assert_array_equal(got, forced)
