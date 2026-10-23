"""LossModel tables: a hand-checked example, edge cases, and a direct per-atom computation."""

from __future__ import annotations

import numpy as np
import pytest
import stim

from atomloss.loss import Csr, LossModel, circuit_from_loss_events, strip_pauli_noise
from atomloss.loss.model import flat_instructions

# Example circuit: loss after every reset and gate, then a loss-resolving readout.
EXAMPLE_CIRCUIT = """
QUBIT_COORDS(0, 0, 0, 0) 0
QUBIT_COORDS(1, 0, 0, 0) 1
QUBIT_COORDS(2, 0, 0, 0) 2
R 0 1
DEPOLARIZE1(0.0015) 0 1
I_ERROR[loss](0.001) 0 1
H 0
DEPOLARIZE1(0.001) 0
I_ERROR[loss](0.001) 0
CX 0 1
DEPOLARIZE2(0.001) 0 1
I_ERROR[loss](0.001) 0 1
M[LOSS_RESOLVING_READOUT](0.001) 0 1
"""


def reference_tables(circuit: stim.Circuit) -> dict[str, list[list[int]]]:
    """The loss tables computed directly, with the set of pending loss events per atom."""
    atoms: list[set[int]] = [set() for _ in range(circuit.num_qubits)]
    loss_to_gate: list[list[int]] = []
    loss_to_meas: list[list[int]] = []
    g = k = 0
    for op in flat_instructions(circuit):
        qs = [t.value for t in op.targets_copy()]
        if op.tag == "loss":
            for q in qs:
                atoms[q].add(len(loss_to_gate))
                loss_to_gate.append([])
                loss_to_meas.append([])
        elif op.name in {"H", "S", "X", "Y", "Z", "S_DAG", "SQRT_Y", "SQRT_Y_DAG"}:
            for q in qs:
                for e in atoms[q]:
                    loss_to_gate[e].append(g)
                g += 1
        elif op.name in {"CX", "CZ", "SWAP"} and op.tag != "SHUTTLING_SWAP":
            for a, b in zip(qs[0::2], qs[1::2], strict=True):
                for e in atoms[a] | atoms[b]:
                    loss_to_gate[e].append(g)
                g += 1
        elif op.name == "SWAP":
            for a, b in zip(qs[0::2], qs[1::2], strict=True):
                atoms[a], atoms[b] = atoms[b], atoms[a]
                g += 1
        elif op.tag == "REFILL":
            for q in qs:
                atoms[q] = set()
        elif op.name in {"M", "MX", "MR"}:
            for q in qs:
                for e in atoms[q]:
                    loss_to_meas[e].append(k)
                k += 1
                atoms[q] = set()
    gate_to_loss: list[list[int]] = [[] for _ in range(g)]
    meas_to_loss: list[list[int]] = [[] for _ in range(k)]
    for e, gates in enumerate(loss_to_gate):
        for gate in sorted(gates):
            gate_to_loss[gate].append(e)
    for e, meas in enumerate(loss_to_meas):
        for mm in meas:
            meas_to_loss[mm].append(e)
    return {
        "loss_to_gate": [sorted(x) for x in loss_to_gate],
        "gate_to_loss": gate_to_loss,
        "loss_to_measurement": loss_to_meas,
        "measurement_to_loss": meas_to_loss,
    }


def per_target_regen(model: LossModel, events: list[int]) -> stim.Circuit:
    """The circuit seen by ``events``, built by per-target appends (stim fuses neighbours).

    Walks the input instructions (loss and refill skipped), so the randomization of a lost
    measurement lands right before its own instruction even where removing a loss instruction
    merges two measurements of one qubit.
    """
    lost = set(events)
    gate_to_loss = model.gate_to_loss.to_lists()
    meas_to_loss = model.measurement_to_loss.to_lists()
    out = stim.Circuit()
    g = k = 0
    for op in flat_instructions(model.circuit):
        if op.tag == "loss" or (op.tag == "REFILL" and op.name in {"R", "RX"}):
            continue
        targets = op.targets_copy()
        if op.name in {"M", "MX", "MR"}:
            for t in targets:
                if lost.intersection(meas_to_loss[k]):
                    out.append("X_ERROR", [t.value], 0.5)
                    out.append("Z_ERROR", [t.value], 0.5)
                k += 1
            out.append(op)
        elif op.name in {"H", "S", "X", "Y", "Z", "S_DAG", "SQRT_Y", "SQRT_Y_DAG"}:
            for t in targets:
                if not lost.intersection(gate_to_loss[g]):
                    out.append(op.name, [t], tag=op.tag)
                g += 1
        elif op.name in {"CX", "CZ", "SWAP"}:
            for a, b in zip(targets[0::2], targets[1::2], strict=True):
                if not lost.intersection(gate_to_loss[g]):
                    out.append(op.name, [a.value, b.value], tag=op.tag)
                g += 1
        else:
            out.append(op)
    return out


def random_loss_circuit(rng: np.random.Generator, num_qubits: int = 6, length: int = 60) -> str:
    """A random flat loss circuit exercising duplicates, shuttles, refills and 1q gates."""
    lines = [f"R {' '.join(map(str, range(num_qubits)))}"]

    def qubits(n: int, distinct: bool = True) -> str:
        return " ".join(map(str, rng.choice(num_qubits, size=n, replace=not distinct)))

    def pairs(n: int) -> str:
        out = []
        for _ in range(n):
            a, b = rng.choice(num_qubits, size=2, replace=False)
            out += [a, b]
        return " ".join(map(str, out))

    for _ in range(length):
        kind = rng.integers(10)
        n = int(rng.integers(1, 4))
        if kind <= 2:
            lines.append(f"I_ERROR[loss](0.1) {qubits(n, distinct=False)}")
        elif kind == 3:
            lines.append(f"{rng.choice(['CX', 'SWAP', 'CZ'])} {pairs(n)}")
        elif kind == 4:
            lines.append(f"SWAP[SHUTTLING_SWAP] {pairs(n)}")
        elif kind == 5:
            lines.append(f"{rng.choice(['H', 'S'])} {qubits(n, distinct=False)}")
        elif kind == 6:
            lines.append(f"{rng.choice(['M', 'MX', 'MR'])} {qubits(n, distinct=False)}")
        elif kind == 7:
            lines.append(f"R[REFILL] {qubits(n)}")
        elif kind == 8:
            lines.append(f"DEPOLARIZE1(0.01) {qubits(n)}")
        else:
            lines.append(rng.choice(["TICK", f"RX {qubits(n)}", f"X_ERROR(0.02) {qubits(n)}"]))
    lines.append(f"M {' '.join(map(str, range(num_qubits)))}")
    return "\n".join(lines)


def test_csr_helpers() -> None:
    csr = Csr.from_pairs(np.array([2, 0, 2, 0]), np.array([5, 1, 3, 7]), 4)
    assert csr.to_lists() == [[1, 7], [], [3, 5], []]
    assert csr.indptr.dtype == np.int64 and csr.indices.dtype == np.int32
    assert csr.num_rows == 4 and csr.nnz == 4
    assert csr.row(2).tolist() == [3, 5]
    assert csr.take(np.array([2, 1, 0])).tolist() == [3, 5, 1, 7]
    assert csr.mask(np.array([0]), 8).nonzero()[0].tolist() == [1, 7]
    assert csr.lengths().tolist() == [2, 0, 2, 0]
    again = Csr.from_lists(csr.to_lists())
    np.testing.assert_array_equal(again.indptr, csr.indptr)
    np.testing.assert_array_equal(again.indices, csr.indices)


def test_example_tables() -> None:
    model = LossModel.from_circuit(stim.Circuit(EXAMPLE_CIRCUIT))
    assert model.loss_to_gate.to_lists() == [[0, 1], [1], [1], [], []]
    assert model.loss_to_measurement.to_lists() == [[0], [1], [0], [0], [1]]
    assert model.measurement_to_loss.to_lists() == [[0, 2, 3], [1, 4]]
    assert model.gate_to_loss.to_lists() == [[0], [0, 1, 2]]
    assert model.loss_prob.tolist() == [0.001] * 5
    assert (model.num_loss, model.num_gates, model.num_measurements) == (5, 2, 2)


def test_derived_circuits() -> None:
    model = LossModel.from_circuit(stim.Circuit(EXAMPLE_CIRCUIT + "R[REFILL] 0\nZ_ERROR(0.1) 1"))
    without = str(model.circuit_without_loss)
    assert "loss" not in without and "REFILL" not in without
    assert "M[LOSS_RESOLVING_READOUT](0.001) 0 1" in without
    free = str(model.pauli_free_circuit)
    assert "DEPOLARIZE" not in free and "Z_ERROR" not in free
    assert "I_ERROR[loss](0.001) 0 1" in free and "R[REFILL] 0" in free
    assert "\nM 0 1\n" in free  # measurement flip probability and tag stripped
    assert str(strip_pauli_noise(model.circuit)) == free


def test_shuttle_refill_and_measurement_semantics() -> None:
    circuit = stim.Circuit(
        """
        R 0 1 2
        I_ERROR[loss](0.1) 0
        SWAP[SHUTTLING_SWAP] 0 1
        CX 2 1 2 0
        SWAP 1 2
        CX 1 2
        I_ERROR[loss](0.2) 2
        R[REFILL] 2
        CX 0 2
        I_ERROR[loss](0.3) 0
        M 0 0
        CX 0 1
        R 1
        CX 1 2
        M 1
        """
    )
    model = LossModel.from_circuit(circuit)
    # Gates: 0 shuttle, 1 CX 2-1, 2 CX 2-0, 3 SWAP 1-2, 4 CX 1-2, 5 CX 0-2, 6 CX 0-1, 7 CX 1-2.
    # Loss 0 moves to qubit 1 and stays there (physical SWAP and plain R do not move/clear it).
    assert model.loss_to_gate.to_lists() == [[1, 3, 4, 6, 7], [], []]
    assert model.loss_to_measurement.to_lists() == [[2], [], [0]]
    assert model.measurement_to_loss.to_lists() == [[2], [], [0]]
    assert model.gate_to_loss.to_lists() == [[], [0], [], [0], [0], [], [0], [0]]
    assert model.loss_prob.tolist() == [0.1, 0.2, 0.3]


@pytest.mark.parametrize("seed", range(40))
def test_tables_match_reference_on_random_circuits(seed: int) -> None:
    circuit = stim.Circuit(random_loss_circuit(np.random.default_rng(seed)))
    model = LossModel.from_circuit(circuit)
    want = reference_tables(circuit)
    for name, rows in want.items():
        assert getattr(model, name).to_lists() == rows, name
    assert model.num_gates == len(want["gate_to_loss"])
    assert model.num_measurements == len(want["measurement_to_loss"])


def test_repeat_blocks_are_flattened() -> None:
    body = "I_ERROR[loss](0.1) 0\nCX 0 1\nM 0"
    flat = LossModel.from_circuit(stim.Circuit(f"R 0 1\n{body}\n{body}"))
    nested = LossModel.from_circuit(stim.Circuit(f"R 0 1\nREPEAT 2 {{\n{body}\n}}"))
    assert nested.loss_to_gate.to_lists() == flat.loss_to_gate.to_lists() == [[0], [1]]
    assert nested.loss_to_measurement.to_lists() == [[0], [1]]


@pytest.mark.parametrize(
    "text",
    [
        "CX rec[-1] 0",
        "MPP X0*X1",
        "MY 0",
        "RY 0",
        "X_ERROR[loss](0.1) 0",
        "CX[SHUTTLING_SWAP] 0 1",
        "HERALDED_ERASE(0.1) 0",
    ],
)
def test_rejects_unsupported(text: str) -> None:
    with pytest.raises(ValueError, match=r"unsupported|only allowed"):
        LossModel.from_circuit(stim.Circuit("M 0\n" + text))


@pytest.mark.parametrize("seed", range(40))
def test_regen_matches_per_target_regen_on_random_circuits(seed: int) -> None:
    rng = np.random.default_rng(seed)
    circuit = stim.Circuit(random_loss_circuit(rng, length=80))
    model = LossModel.from_circuit(circuit)
    for density in (0.1, 0.3, 1.0):
        events = np.flatnonzero(rng.random(model.num_loss) < density).tolist()
        assert str(circuit_from_loss_events(model, events)) == str(per_target_regen(model, events))
