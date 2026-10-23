"""circuit_from_loss_events on hand-checked circuits; gauge_tolerant_dem."""

from __future__ import annotations

import numpy as np
import pytest
import stim

from atomloss.loss import LossModel, circuit_from_loss_events, gauge_tolerant_dem

# Example circuit (loss after every reset and gate, then a loss-resolving readout) and its circuit
# for loss event 2, the loss of qubit 0 after H: the CX is dropped, qubit 0's readout randomized.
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
EXAMPLE_REGEN = """QUBIT_COORDS(0, 0, 0, 0) 0
QUBIT_COORDS(1, 0, 0, 0) 1
QUBIT_COORDS(2, 0, 0, 0) 2
R 0 1
DEPOLARIZE1(0.0015) 0 1
H 0
DEPOLARIZE1(0.001) 0
DEPOLARIZE2(0.001) 0 1
X_ERROR(0.5) 0
Z_ERROR(0.5) 0
M[LOSS_RESOLVING_READOUT](0.001) 0 1"""


def test_example_regen() -> None:
    circuit = stim.Circuit(EXAMPLE_CIRCUIT)
    assert str(circuit_from_loss_events(circuit, [2])) == EXAMPLE_REGEN
    model = LossModel.from_circuit(circuit)
    assert str(circuit_from_loss_events(model, [])) == str(model.circuit_without_loss)
    assert str(circuit_from_loss_events(model, (2, 2))) == EXAMPLE_REGEN


def test_shuttle_fusion_and_tags() -> None:
    circuit = stim.Circuit(
        """
        R 0 1 2 3
        I_ERROR[loss](0.1) 1
        CX[t] 0 1 2 3
        I_ERROR[loss](0.1) 2
        CX[t] 0 3
        CX 2 3
        SWAP[SHUTTLING_SWAP] 1 2
        M 0 1 2 3
        """
    )
    model = LossModel.from_circuit(circuit)
    assert str(model.circuit_without_loss).splitlines()[1] == "CX[t] 0 1 2 3 0 3"
    regen = str(circuit_from_loss_events(model, [0, 1]))
    assert "CX[t] 2 3 0 3\n" in regen and "\nCX 2 3\n" not in regen
    assert "X_ERROR(0.5) 2\nZ_ERROR(0.5) 2\nM 0 1 2 3" in regen  # loss 0 shuttled 1 -> 2


def test_lost_measurement_merged_with_an_earlier_one() -> None:
    # Removing the loss instruction merges both M instructions in circuit_without_loss; the
    # randomization of the lost second measurement of qubit 0 must not precede the first one.
    circuit = stim.Circuit(
        """
        R 0 1
        M 0
        I_ERROR[loss](0.1) 0
        M 0 1
        MR 1
        I_ERROR[loss](0.1) 1
        MR 1
        DETECTOR rec[-5]
        DETECTOR rec[-2]
        """
    )
    model = LossModel.from_circuit(circuit)
    assert str(model.circuit_without_loss).splitlines()[1:3] == ["M 0 0 1", "MR 1 1"]
    regen = circuit_from_loss_events(model, [0, 1])
    assert str(regen).splitlines()[:9] == [
        "R 0 1",
        "M 0",
        "X_ERROR(0.5) 0",
        "Z_ERROR(0.5) 0",
        "M 0 1",
        "MR 1",
        "X_ERROR(0.5) 1",
        "Z_ERROR(0.5) 1",
        "MR 1",
    ]
    assert not np.any(regen.compile_detector_sampler(seed=1).sample(256))  # unlost: always 0
    # Merged instructions without a lost repeat stay merged.
    assert str(circuit_from_loss_events(model, [1])).splitlines()[1:6] == [
        "M 0 0 1",
        "MR 1",
        "X_ERROR(0.5) 1",
        "Z_ERROR(0.5) 1",
        "MR 1",
    ]


def test_rejects_bad_event_ids() -> None:
    model = LossModel.from_circuit(stim.Circuit(EXAMPLE_CIRCUIT))
    with pytest.raises(ValueError, match="loss ids"):
        circuit_from_loss_events(model, [5])
    with pytest.raises(ValueError, match="loss ids"):
        circuit_from_loss_events(model, [-1])


def errors(dem: stim.DetectorErrorModel) -> list[str]:
    return [str(inst) for inst in dem if inst.type == "error"]


def test_gauge_tolerant_dem_single_observable() -> None:
    # Losing qubit 1 drops the CX: measurement 0 of |+> makes D0 and L0 gauge (error(0.5)).
    circuit = stim.Circuit(
        """
        RX 0
        R 1 2
        X_ERROR(0.125) 2
        I_ERROR[loss](0.1) 1
        CX 0 1
        M 0 1 2
        DETECTOR(1, 2) rec[-3] rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]
        """
    )
    regen = circuit_from_loss_events(circuit, [0])
    with pytest.raises(ValueError, match="non-deterministic observables"):
        regen.detector_error_model(allow_gauge_detectors=True)
    dem = gauge_tolerant_dem(regen)
    assert str(dem).splitlines() == [
        "error(0.5) D0 L0",
        "error(0.125) D1 L0",
        "detector(1, 2) D0",
        "logical_observable L0",
    ]
    plain = circuit_from_loss_events(circuit, [])
    errors = [str(i) for i in gauge_tolerant_dem(plain) if i.type == "error"]
    assert errors == [str(i) for i in plain.detector_error_model() if i.type == "error"]


def test_gauge_tolerant_dem_several_observables() -> None:
    circuit = stim.Circuit(
        """
        R 0 1
        X_ERROR(0.25) 0
        X_ERROR(0.125) 1
        M 0 1
        OBSERVABLE_INCLUDE(1) rec[-1]
        DETECTOR rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-2]
        """
    )
    dem = gauge_tolerant_dem(circuit)
    assert dem.num_observables == 2 and dem.num_detectors == 1  # detector ids as in the circuit
    text = str(dem)
    assert "error(0.25) D0 L0" in text and "error(0.125) L1" in text
    assert "logical_observable L1" in text and "logical_observable L0" in text
    assert errors(dem) == errors(circuit.detector_error_model())  # deterministic: plain DEM
    # Several includes of one observable accumulate (rec[-1] twice cancels).
    more = circuit + stim.Circuit("OBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-1]")
    assert errors(gauge_tolerant_dem(more)) == errors(more.detector_error_model())


def test_gauge_tolerant_dem_keeps_detector_ids_of_mid_circuit_observables() -> None:
    circuit = stim.Circuit(
        """
        R 0 1 2
        X_ERROR(0.25) 0
        X_ERROR(0.125) 1
        I_ERROR[loss](0.1) 2
        CX 1 2
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-2]
        DETECTOR(4) rec[-1]
        X_ERROR(0.0625) 2
        M 2
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """
    )
    regen = circuit_from_loss_events(circuit, [])
    plain = gauge_tolerant_dem(regen)
    assert errors(plain) == errors(regen.detector_error_model())
    assert "detector(4) D0" in str(plain)
    lost = str(gauge_tolerant_dem(circuit_from_loss_events(circuit, [0])))
    # The lost target is randomized: D1 and L0 share a gauge mechanism; D0 keeps its id.
    assert "error(0.5) D1 L0" in lost and "error(0.125) D0 D1" in lost
    assert "detector(4) D0" in lost
