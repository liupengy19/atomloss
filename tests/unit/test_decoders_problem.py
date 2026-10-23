"""atomloss.decoders.problem: filtering facts every decoder relies on."""

from __future__ import annotations

import pickle
from functools import cache

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit, exact_text
from atomloss.config.enums import Basis, Experiment, Order, Variant
from atomloss.decoders.dem import SparseDEM
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossModel, gauge_tolerant_dem

MIX = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.0025,
    idle_loss=0.0015,
    herald_flip=0.002,
)
X_ALT = (Order.N0, Order.N3)
Z_ALT = (Order.Z0, Order.Z3)


@cache
def memory_bundle() -> CircuitBundle:
    spec = CircuitSpec(variant=Variant.MIDSWAP, x_order=X_ALT, z_order=Z_ALT)
    return build_circuit(spec, 3, MIX)


@cache
def cnot_bundle() -> CircuitBundle:
    spec = CircuitSpec(
        variant=Variant.MIDSWAP,
        experiment=Experiment.TRANSVERSAL_CNOT,
        bases=(Basis.Z, Basis.Z),
        x_order=X_ALT,
        z_order=Z_ALT,
    )
    return build_circuit(spec, 3, MIX)


FILTERS = [
    (memory_bundle, (), ""),
    (memory_bundle, ("Z_0",), ""),
    (memory_bundle, ("X_0",), "Z_0"),
    (cnot_bundle, (), "Z_1"),
    (cnot_bundle, ("Z_1",), "Z_1"),
    (cnot_bundle, ("Z_0", "X_1"), "Z_0"),
]


@pytest.mark.parametrize(("bundle_fn", "detectors", "observable"), FILTERS)
def test_filtered_detectors_are_det_columns(bundle_fn, detectors, observable) -> None:
    bundle = bundle_fn()
    problem = LossProblem.build(bundle, detectors, observable)
    cols = problem.det_columns
    assert problem.num_detectors == problem.circuit.num_detectors == len(cols)
    np.testing.assert_array_equal(cols, bundle.detector_columns(detectors))
    # Same seed, same noise instructions: the filtered circuit samples the selected columns.
    full = bundle.circuit.compile_detector_sampler(seed=5)
    part = problem.circuit.compile_detector_sampler(seed=5)
    det_full, obs_full = full.sample(400, separate_observables=True)
    det_part, obs_part = part.sample(400, separate_observables=True)
    np.testing.assert_array_equal(det_part, det_full[:, cols])
    # Observable indices are kept; only the problem's observable survives the filter.
    k = problem.obs_index
    np.testing.assert_array_equal(obs_part[:, k], obs_full[:, k])
    assert problem.circuit.num_observables == k + 1
    assert not np.any(np.delete(obs_part, k, axis=1))
    full_coords = bundle.circuit.get_detector_coordinates()
    coords = problem.detector_coords()
    assert coords.shape == (len(cols), 5)
    for i, c in enumerate(cols.tolist()):
        assert coords[i].tolist() == full_coords[c]


@pytest.mark.parametrize(("bundle_fn", "detectors", "observable"), FILTERS)
def test_measurement_and_loss_ids_unchanged(bundle_fn, detectors, observable) -> None:
    bundle = bundle_fn()
    problem = LossProblem.build(bundle, detectors, observable)
    full = LossModel.from_circuit(bundle.circuit)
    model = problem.model
    assert model.num_measurements == full.num_measurements == problem.num_measurements
    assert model.num_loss == full.num_loss == problem.num_loss
    np.testing.assert_array_equal(model.loss_prob, full.loss_prob)
    for table in ("loss_to_measurement", "measurement_to_loss", "loss_to_gate"):
        a, b = getattr(model, table), getattr(full, table)
        np.testing.assert_array_equal(a.indptr, b.indptr)
        np.testing.assert_array_equal(a.indices, b.indices)
    view = problem.view
    assert view.num_batch_detectors == bundle.num_detectors
    assert view.num_measurements == full.num_measurements
    np.testing.assert_array_equal(view.has_candidate, full.measurement_to_loss.lengths() > 0)
    assert view is problem.view  # memoised


def test_unrenumbered_observables() -> None:
    problem = LossProblem.build(cnot_bundle(), (), "Z_1")
    assert problem.obs_index == 1
    assert problem.circuit.num_observables == 2  # L0 is declared by index only
    dem = problem.loss_free_dem()
    assert dem.obs.any()
    assert problem.matching_dem().num_observables == 2


def test_build_errors() -> None:
    with pytest.raises(ValueError, match="selects no detector"):
        LossProblem.build(memory_bundle(), ("Q_7",), "")
    with pytest.raises(TypeError):
        LossProblem.build(memory_bundle(), "Z_0", "")
    with pytest.raises(ValueError, match="observables"):
        LossProblem.build(cnot_bundle(), (), "")


def test_detectors_normalised() -> None:
    a = LossProblem.build(cnot_bundle(), ("Z_1", "Z_0", "Z_1"), "Z_0")
    assert a.detectors == ("Z_0", "Z_1")
    assert a.observable == "Z_0"


def test_pickle_rebuilds_exactly() -> None:
    problem = LossProblem.build(memory_bundle(), ("Z_0",), "")
    problem.loss_free_dem()
    clone = pickle.loads(pickle.dumps(problem))
    assert exact_text(clone.circuit) == exact_text(problem.circuit)
    assert exact_text(clone.model.pauli_free_circuit) == exact_text(problem.pauli_free_circuit)
    np.testing.assert_array_equal(clone.det_columns, problem.det_columns)
    assert (clone.obs_index, clone.detectors, clone.observable) == (0, ("Z_0",), "")
    assert not clone._memo  # derived products are recomputed, not shipped


def test_derived_products() -> None:
    problem = LossProblem.build(memory_bundle(), (), "")
    dem = problem.loss_free_dem()
    assert dem is problem.loss_free_dem()
    ref = SparseDEM.from_stim(gauge_tolerant_dem(problem.circuit_without_loss), problem.obs_index)
    assert dem.column_keys() == ref.column_keys()
    np.testing.assert_array_equal(dem.p, ref.p)
    assert dem.num_detectors == problem.num_detectors
    mdem = problem.matching_dem()
    assert isinstance(mdem, stim.DetectorErrorModel)
    assert mdem == problem.circuit_without_loss.detector_error_model(decompose_errors=True)
    assert problem.memo("x", lambda: [1]) is problem.memo("x", lambda: [2])
