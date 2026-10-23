"""Logical operations of an experiment (patch-level program)."""

from __future__ import annotations

from dataclasses import dataclass

from atomloss.config.enums import Basis, Order

type Patches = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class InitOp:
    """Initialize ``patches`` in ``basis``: reset data, one round measuring the random checks only."""

    patches: Patches
    basis: Basis
    x_order: Order
    z_order: Order
    noiseless: bool = False


@dataclass(frozen=True, slots=True)
class RoundOp:
    """One syndrome-extraction round over ``patches``."""

    patches: Patches
    x_order: Order
    z_order: Order
    noiseless: bool = False


@dataclass(frozen=True, slots=True)
class CnotOp:
    """Transversal CNOT between patches; ``ideal`` = noiseless feed-forward correction."""

    control: int
    target: int
    ideal: bool = False


@dataclass(frozen=True, slots=True)
class SwapPatchesOp:
    """Transversal shuttling swap of the data atoms of two patches (exchanges their states)."""

    a: int
    b: int


@dataclass(frozen=True, slots=True)
class MeasureOp:
    """Transversal data measurement of ``patches`` in ``bases``.

    ``x_from[i]`` / ``z_from[i]`` list the patches whose previous X / Z check records are XORed
    into patch ``i``'s final detectors. ``compare_prev`` XORs each detector with the previous
    measurement detector at the same coordinate (teleportation).
    """

    patches: Patches
    bases: tuple[Basis, ...]
    include_observable: bool = True
    x_from: tuple[Patches, ...] | None = None
    z_from: tuple[Patches, ...] | None = None
    compare_prev: bool = False


type LogicalOp = InitOp | RoundOp | CnotOp | SwapPatchesOp | MeasureOp
