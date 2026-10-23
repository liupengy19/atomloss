"""Seeds of the sample stream: one ``SeedSequence`` per (point, loop, block).

The block is the unit of the RNG: block ``b`` of loop ``k`` of point ``(d, p)`` is always sampled
from ``block_seed(seed, d, p, k, b)``, so results do not depend on the number of workers, on how
blocks are split into tasks or on the order in which tasks run, and a resumed run reproduces the
data of an uninterrupted one. ``p`` enters through the bits of its IEEE-754 double, so every point
of a sweep gets its own stream and configs sharing ``(seed, d, p)`` share samples.

Bump ``RNG_LAYOUT`` whenever the mapping from (config, point, loop, block) to samples changes.
"""

from __future__ import annotations

import struct
from typing import Final

import numpy as np

__all__ = [
    "PATTERN_STREAM",
    "RNG_LAYOUT",
    "SALT",
    "block_seed",
    "block_seed_sequence",
    "pattern_generator",
    "point_key",
]

RNG_LAYOUT: Final = 1
SALT: Final = 0x51EC
# Extra spawn-key entry of the loss-pattern stream of non-BERNOULLI pattern specs; equal to the
# first child of the block's SeedSequence (``block_seed_sequence(...).spawn(1)[0]``).
PATTERN_STREAM: Final = 0


def point_key(d: int, p: float) -> tuple[int, int, int]:
    """``(d, high 32 bits, low 32 bits)`` of the double ``p``."""
    (bits,) = struct.unpack("<Q", struct.pack("<d", float(p)))
    return (int(d), bits >> 32, bits & 0xFFFFFFFF)


def _spawn_key(d: int, p: float, loop: int, block: int) -> tuple[int, ...]:
    if loop < 0 or block < 0:
        raise ValueError(f"loop and block must be >= 0, got {loop} and {block}")
    return (SALT, *point_key(d, p), int(loop), int(block))


def block_seed_sequence(
    root: int, d: int, p: float, loop: int, block: int
) -> np.random.SeedSequence:
    """``SeedSequence(root, spawn_key=(SALT, d, p_hi32, p_lo32, loop, block))``."""
    return np.random.SeedSequence(int(root), spawn_key=_spawn_key(d, p, loop, block))


def block_seed(root: int, d: int, p: float, loop: int, block: int) -> int:
    """uint64 seed of ``LossSampler.sample`` for one block."""
    state = block_seed_sequence(root, d, p, loop, block).generate_state(1, np.uint64)
    return int(state[0])


def pattern_generator(root: int, d: int, p: float, loop: int, block: int) -> np.random.Generator:
    """Generator of the block's loss patterns for non-BERNOULLI specs (``draw_patterns``)."""
    key = (*_spawn_key(d, p, loop, block), PATTERN_STREAM)
    return np.random.default_rng(np.random.SeedSequence(int(root), spawn_key=key))
