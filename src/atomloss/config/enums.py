"""Enumerations shared by config, circuits and decoders (stdlib only)."""

from __future__ import annotations

from enum import Enum


class Variant(Enum):
    ROTATED = "ROTATED"
    SWAP = "SWAP"
    MIDSWAP = "MIDSWAP"
    METEOR = "METEOR"
    METEORSWAP = "METEORSWAP"
    TORIC_MIDSWAP = "TORIC_MIDSWAP"

    @property
    def is_toric(self) -> bool:
        return self is Variant.TORIC_MIDSWAP


class Experiment(Enum):
    MEMORY = "MEMORY"
    TRANSVERSAL_CNOT = "TRANSVERSAL_CNOT"
    TELEPORTATION = "TELEPORTATION"


class Basis(Enum):
    X = "X"
    Z = "Z"


class Side(Enum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


# Offsets (dx, dy) from an ancilla to its data partner; y grows downwards.
TOP_LEFT = (-1, -1)
TOP_RIGHT = (1, -1)
BOTTOM_LEFT = (-1, 1)
BOTTOM_RIGHT = (1, 1)


class Order(Enum):
    """CNOT layer order of a stabilizer: one data offset per layer.

    "Z" orders visit the two top data qubits first (horizontal), "N" orders the two left ones
    (vertical). Z3/N3 are the exact reversals of Z0/N0.
    """

    Z0 = (TOP_LEFT, TOP_RIGHT, BOTTOM_LEFT, BOTTOM_RIGHT)
    Z1 = (TOP_RIGHT, TOP_LEFT, BOTTOM_RIGHT, BOTTOM_LEFT)
    Z2 = (BOTTOM_LEFT, BOTTOM_RIGHT, TOP_LEFT, TOP_RIGHT)
    Z3 = (BOTTOM_RIGHT, BOTTOM_LEFT, TOP_RIGHT, TOP_LEFT)
    N0 = (TOP_LEFT, BOTTOM_LEFT, TOP_RIGHT, BOTTOM_RIGHT)
    N1 = (TOP_RIGHT, BOTTOM_RIGHT, TOP_LEFT, BOTTOM_LEFT)
    N2 = (BOTTOM_LEFT, TOP_LEFT, BOTTOM_RIGHT, TOP_RIGHT)
    N3 = (BOTTOM_RIGHT, TOP_RIGHT, BOTTOM_LEFT, TOP_LEFT)

    @property
    def offsets(self) -> tuple[tuple[int, int], ...]:
        return self.value


class Envelope(Enum):
    """How a loss event is turned into Pauli errors for decoding."""

    PAULI = "pauli"  # Pauli Envelope
    REMOVE_GATES = "remove_gates"  # Remove Gates


class DecoderType(Enum):
    ENVELOPE_MLE = "envelope_mle"
    AVERAGE_MLE = "average_mle"
    ENVELOPE_MATCHING = "envelope_matching"
    MARGINAL_MATCHING = "marginal_matching"
    NAIVE_MATCHING = "naive_matching"


class PatternType(Enum):
    BERNOULLI = "BERNOULLI"
    FIXED_COUNT = "FIXED_COUNT"
    FIXED_POSITION = "FIXED_POSITION"
