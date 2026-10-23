"""atomloss.sim.seeds: the block seeds that define the sample layout."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from atomloss.sim.seeds import (
    PATTERN_STREAM,
    RNG_LAYOUT,
    SALT,
    block_seed,
    block_seed_sequence,
    pattern_generator,
    point_key,
)


def test_constants() -> None:
    assert RNG_LAYOUT == 1
    assert SALT == 0x51EC


def test_point_key_is_the_bits_of_p() -> None:
    (bits,) = struct.unpack("<Q", struct.pack("<d", 0.0103))
    assert point_key(5, 0.0103) == (5, bits >> 32, bits & 0xFFFFFFFF)
    assert point_key(3, 0.5) == (3, 0x3FE00000, 0)


def test_block_seed_matches_the_documented_seed_sequence() -> None:
    d, p, loop, block = 7, 0.0109, 2, 11
    hi, lo = point_key(d, p)[1:]
    ss = np.random.SeedSequence(50, spawn_key=(SALT, d, hi, lo, loop, block))
    assert block_seed(50, d, p, loop, block) == int(ss.generate_state(1, np.uint64)[0])
    assert block_seed_sequence(50, d, p, loop, block).spawn_key == (SALT, d, hi, lo, loop, block)


def test_block_seed_is_deterministic_and_a_uint64() -> None:
    seeds = [block_seed(1, 3, 0.005, k, b) for k in range(3) for b in range(5)]
    assert seeds == [block_seed(1, 3, 0.005, k, b) for k in range(3) for b in range(5)]
    assert all(isinstance(s, int) and 0 <= s < 2**64 for s in seeds)


def test_block_seed_regression_values() -> None:
    # Pinned: a change here changes every sample stream (bump RNG_LAYOUT instead).
    assert block_seed(1, 3, 0.005, 0, 0) == 841895322548994695
    assert block_seed(50, 9, 0.0131, 4, 17) == 8788318759664866447
    assert block_seed(2**63 - 1, 5, 0.5, 0, 0) == 12206020837249671193
    assert pattern_generator(1, 3, 0.005, 0, 0).integers(0, 2**32, 2).tolist() == [
        3455721306,
        3142542297,
    ]


@pytest.mark.parametrize(
    "other",
    [
        (2, 5, 0.01, 0, 0),  # root
        (1, 7, 0.01, 0, 0),  # d
        (1, 5, np.nextafter(0.01, 1.0), 0, 0),  # p by one ulp
        (1, 5, 0.01, 1, 0),  # loop
        (1, 5, 0.01, 0, 1),  # block
        (1, 5, 0.01, 0, 2**32),  # large block index
    ],
)
def test_block_seed_is_sensitive_to_every_input(other: tuple[int, int, float, int, int]) -> None:
    assert block_seed(1, 5, 0.01, 0, 0) != block_seed(*other)


def test_block_seeds_are_distinct_over_a_grid() -> None:
    seeds = {
        block_seed(root, d, p, k, b)
        for root in (0, 1)
        for d in (3, 5, 7)
        for p in (0.001, 0.002, 0.003)
        for k in range(4)
        for b in range(16)
    }
    assert len(seeds) == 2 * 3 * 3 * 4 * 16


def test_negative_indices_are_rejected() -> None:
    with pytest.raises(ValueError):
        block_seed(1, 3, 0.01, -1, 0)
    with pytest.raises(ValueError):
        block_seed(1, 3, 0.01, 0, -1)


def test_pattern_generator_is_the_first_child_stream() -> None:
    child = block_seed_sequence(9, 5, 0.02, 1, 3).spawn(1)[0]
    assert child.spawn_key[-1] == PATTERN_STREAM
    a = pattern_generator(9, 5, 0.02, 1, 3).random(8)
    b = np.random.default_rng(child).random(8)
    np.testing.assert_array_equal(a, b)
    c = pattern_generator(9, 5, 0.02, 1, 4).random(8)
    assert not np.array_equal(a, c)
