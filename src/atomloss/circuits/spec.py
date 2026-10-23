"""Inputs of circuit generation: what to build (CircuitSpec) and with which absolute rates (NoiseRates)."""

from __future__ import annotations

from dataclasses import dataclass, field

from atomloss.config.enums import Basis, Experiment, Order, Side, Variant


@dataclass(frozen=True, slots=True, kw_only=True)
class CircuitSpec:
    variant: Variant
    experiment: Experiment = Experiment.MEMORY
    bases: tuple[Basis, ...] = (Basis.Z,)
    rounds_per_distance: int = 3  # rounds = rounds_per_distance * d (TELEPORTATION: d cycles)
    x_order: tuple[Order, ...] = (Order.N0,)  # round r uses x_order[r % len]; init uses [0]
    z_order: tuple[Order, ...] = (Order.Z0,)
    cnot_pairs: tuple[tuple[int, int], ...] = ((0, 1),)  # TRANSVERSAL_CNOT only
    # Physics ablations.
    loss_on_data: bool = True
    loss_on_ancilla: bool = True
    exclude_boundary_loss: frozenset[Side] = field(default_factory=frozenset)
    x_error_instead_of_depolarize: bool = False
    noiseless_init: bool = False
    noiseless_final_round: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class NoiseRates:
    """Absolute probabilities (config multipliers already multiplied by the sweep p)."""

    reset: float
    gate1: float
    gate2: float
    measure: float
    idle_pauli: float
    loss: float
    idle_loss: float
    herald_flip: float  # flip probability of each loss herald; used by the sampler, not the circuit

    @classmethod
    def scaled(cls, multipliers: NoiseRates, p: float) -> NoiseRates:
        return cls(
            reset=multipliers.reset * p,
            gate1=multipliers.gate1 * p,
            gate2=multipliers.gate2 * p,
            measure=multipliers.measure * p,
            idle_pauli=multipliers.idle_pauli * p,
            loss=multipliers.loss * p,
            idle_loss=multipliers.idle_loss * p,
            herald_flip=multipliers.herald_flip * p,
        )
