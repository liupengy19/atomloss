"""Small hand-configured circuits as syrupy snapshots (``__snapshots__/test_circuit_snapshots.ambr``).

Each case builds a distance-3 circuit with its own noise and round count (``refill_upon_measurement``
regenerates it under one loss event) and compares its text with the snapshot;
``backpropagation`` snapshots the observable frames of a transversal-CNOT plan. After an intended
change: ``uv run pytest tests/golden/test_circuit_snapshots.py -n0 --snapshot-update``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.circuits.experiments import EXPERIMENTS
from atomloss.circuits.tags import backpropagate
from atomloss.config.enums import Basis, Experiment, Variant
from atomloss.loss import circuit_from_loss_events

pytestmark = pytest.mark.golden


def noise(**kw: float) -> NoiseRates:
    base = dict.fromkeys(
        ("reset", "gate1", "gate2", "measure", "idle_pauli", "loss", "idle_loss", "herald_flip"),
        0.0,
    )
    return NoiseRates(**(base | kw))


E = 0.001
NO_LOSS = noise(reset=E, gate1=E, gate2=E, measure=E, idle_pauli=E, idle_loss=E)
IDLE = noise(reset=E, gate1=E, gate2=E, measure=E, loss=E, idle_pauli=0.005, idle_loss=E)
ALL_01 = noise(**dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.1),
               loss=0.1, idle_loss=0.1, herald_flip=0.1)  # fmt: skip
SELECTIVE = noise(reset=0.01, gate1=E, gate2=0.002, measure=0.005, loss=0.003, idle_pauli=E,
                  idle_loss=E)  # fmt: skip
REFILL = noise(reset=E, gate1=E, gate2=E, measure=E, loss=0.1, idle_pauli=E, idle_loss=E)
UNIFORM = noise(reset=E, gate1=E, gate2=E, measure=E, loss=E, idle_pauli=E, idle_loss=E)
ZZ = (Basis.Z, Basis.Z)
CNOT = CircuitSpec(variant=Variant.ROTATED, experiment=Experiment.TRANSVERSAL_CNOT, bases=ZZ)


@dataclass(frozen=True)
class Case:
    spec: CircuitSpec
    noise: NoiseRates
    rounds: int | None  # None: the experiment's default
    loss_events: tuple[int, ...] | None = None  # snapshot circuit_from_loss_events(...)


CASES: dict[str, Case] = {
    "rotated_memory": Case(CircuitSpec(variant=Variant.ROTATED), NO_LOSS, 3),
    "swap_memory": Case(CircuitSpec(variant=Variant.SWAP), NO_LOSS, 3),
    "rotated_transversal_cnot": Case(CNOT, NO_LOSS, 2),
    "meteor_memory": Case(CircuitSpec(variant=Variant.METEOR), ALL_01, 3),
    "meteorswap_memory": Case(CircuitSpec(variant=Variant.METEORSWAP), ALL_01, 3),
    "idling_memory": Case(CircuitSpec(variant=Variant.ROTATED), IDLE, 2),
    "idling_transversal_cnot": Case(CNOT, IDLE, 2),
    "teleportation": Case(
        CircuitSpec(
            variant=Variant.ROTATED,
            experiment=Experiment.TELEPORTATION,
            bases=(Basis.Z, Basis.X, Basis.Z),
        ),
        UNIFORM,
        None,
    ),
    "refill_upon_measurement": Case(
        CircuitSpec(variant=Variant.ROTATED), REFILL, 2, loss_events=(0,)
    ),
}
for _name, _data, _anc in [
    ("loss_on_all_qubits", True, True),
    ("loss_off_data_qubits", False, True),
    ("loss_off_ancilla_qubits", True, False),
    ("loss_off_all_qubits", False, False),
]:
    CASES[_name] = Case(
        CircuitSpec(variant=Variant.SWAP, loss_on_data=_data, loss_on_ancilla=_anc), SELECTIVE, 3
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_circuit_snapshot(name: str, snapshot: Any) -> None:
    case = CASES[name]
    circuit = build_circuit(case.spec, 3, case.noise, rounds=case.rounds).circuit
    if case.loss_events is not None:
        circuit = circuit_from_loss_events(circuit, case.loss_events)
    assert str(circuit) == snapshot


def test_backpropagation_snapshot(snapshot: Any) -> None:
    """Observable frames (X / Z patches of each observable) at every round of a 5-round
    transversal-CNOT plan."""
    frames = backpropagate(EXPERIMENTS[CNOT.experiment].plan(CNOT, 3, 5))
    got = {i: [(sorted(f.x), sorted(f.z)) for f in fs] for i, fs in frames.items()}
    assert got == snapshot
