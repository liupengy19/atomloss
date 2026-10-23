"""atomloss.decoders.dem: SparseDEM parsing, merging, ordering and the observable transform."""

from __future__ import annotations

import math

import numpy as np
import pytest
import stim

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config.enums import Basis, Experiment, Variant
from atomloss.decoders.dem import (
    GAUGE_DEM_OPTIONS,
    SparseDEM,
    csc_from_columns,
    logit_weights,
    observables_as_detectors,
    parse_errors,
    xor_probability,
)
from atomloss.loss import LossModel, gauge_tolerant_dem

DEM = stim.DetectorErrorModel(
    """
    error(0.1) D0 D1
    error(0.2) D1 ^ D0 L0
    error(0) D3
    error(0.3) D0 D1
    error(0.05) D2 L1
    error[t](0.4) D1 D0
    error(0.15) D1 ^ D1 D2
    error(0.25) L0
    detector(1, 2) D3
    """
)
NOISE = NoiseRates(
    reset=0.007,
    gate1=0.003,
    gate2=0.011,
    measure=0.009,
    idle_pauli=0.004,
    loss=0.0025,
    idle_loss=0.0015,
    herald_flip=0.002,
)


def test_from_stim_hyperedges() -> None:
    dem = SparseDEM.from_stim(DEM, 0)
    assert dem.num_detectors == 4 and dem.num_errors == 7 and len(dem) == 7
    assert dem.column_keys() == [
        ((0, 1), False),
        ((0, 1), True),  # separators are XOR-combined
        ((0, 1), False),
        ((2,), False),  # L1 is not the decoder's observable
        ((0, 1), False),
        ((2,), False),  # D1 ^ D1 D2 -> D2
        ((), True),
    ]
    np.testing.assert_array_equal(dem.p, [0.1, 0.2, 0.3, 0.05, 0.4, 0.15, 0.25])
    assert dem.H.dtype == np.uint8 and dem.H.has_sorted_indices
    np.testing.assert_array_equal(dem.column(1), [0, 1])
    other = SparseDEM.from_stim(DEM, 1)
    assert [o for _, o in other.column_keys()] == [False, False, False, True, False, False, False]
    assert SparseDEM.from_stim(DEM, 0, num_detectors=10).num_detectors == 10


def test_from_stim_decomposed() -> None:
    dem = SparseDEM.from_stim(DEM, 0, decompose=True)
    assert dem.column_keys() == [
        ((0, 1), False),
        ((1,), False),
        ((0,), True),
        ((0, 1), False),
        ((2,), False),
        ((0, 1), False),
        ((1,), False),
        ((1, 2), False),
    ]  # the detector-free component L0 is dropped (no matching edge)
    np.testing.assert_array_equal(dem.p, [0.1, 0.2, 0.2, 0.3, 0.05, 0.4, 0.15, 0.15])


def test_merged_folds_in_dem_order() -> None:
    dem = SparseDEM.from_stim(DEM, 0, decompose=True)
    merged = dem.merged()
    assert merged.column_keys() == [
        ((0, 1), False),
        ((1,), False),
        ((0,), True),
        ((2,), False),
        ((1, 2), False),
    ]
    p01 = xor_probability(xor_probability(0.1, 0.3), 0.4)
    p1 = 0.2 * (1 - 0.15) + 0.15 * (1 - 0.2)
    assert merged.p.tolist() == [float(p01), p1, 0.2, 0.05, 0.15]
    assert merged.merged() is merged
    ordered = merged.sorted()
    assert ordered.column_keys() == sorted(merged.column_keys())
    np.testing.assert_array_equal(
        ordered.p, [merged.p[merged.column_keys().index(k)] for k in sorted(merged.column_keys())]
    )


def test_select_and_columns() -> None:
    dem = SparseDEM.from_stim(DEM, 0)
    sub = dem.select(np.array([6, 1]))
    assert sub.column_keys() == [((), True), ((0, 1), True)]
    assert dem.select(slice(2, 4)).column_keys() == dem.column_keys()[2:4]
    assert dem.column_lists() == [list(k[0]) for k in dem.column_keys()]
    built = SparseDEM.from_columns([[3, 1], [], [2]], [True, False, True], [0.1, 0.2, 0.3], 4)
    assert built.column_keys() == [((1, 3), True), ((), False), ((2,), True)]
    with pytest.raises(ValueError):
        SparseDEM(built.H, built.obs[:2], built.p)
    with pytest.raises(ValueError):
        csc_from_columns([[0, 4]], 4)


def test_logit_weights() -> None:
    p = np.array([0.5, 0.1, 1e-9, 0.9])
    np.testing.assert_allclose(logit_weights(p), np.log((1 - p) / p))
    assert logit_weights(p)[0] == 0.0
    for bad in ([0.0], [1.0], [math.nan]):
        with pytest.raises(ValueError):
            logit_weights(np.array(bad))
    assert logit_weights(np.zeros(0)).shape == (0,)


def test_parse_errors_tags_and_observable_detector() -> None:
    parsed = parse_errors(DEM, obs_detector=1)
    assert parsed.dets[0] == [0] and parsed.obs[0] is True  # D1 is the observable
    assert parsed.tags[4] == "t"
    assert len(parsed.dets) == len(parsed.obs) == len(parsed.p) == 7


@pytest.mark.parametrize("experiment", [Experiment.MEMORY, Experiment.TRANSVERSAL_CNOT])
@pytest.mark.parametrize("strip", [False, True])
def test_observables_as_detectors_matches_gauge_tolerant_dem(
    experiment: Experiment, strip: bool
) -> None:
    bases = (Basis.Z,) if experiment is Experiment.MEMORY else (Basis.Z, Basis.Z)
    bundle = build_circuit(
        CircuitSpec(variant=Variant.MIDSWAP, experiment=experiment, bases=bases), 3, NOISE
    )
    circuit = LossModel.from_circuit(bundle.circuit).circuit_without_loss
    converted, observable_of = observables_as_detectors(circuit, bare_detectors=strip)
    assert sorted(observable_of.values()) == list(range(circuit.num_observables))
    assert min(observable_of) == circuit.num_detectors  # existing detector ids are kept
    raw = converted.detector_error_model(**GAUGE_DEM_OPTIONS)
    ref = gauge_tolerant_dem(circuit)
    for det_id, k in observable_of.items():
        a = parse_errors(raw, obs_detector=det_id)
        b = parse_errors(ref, obs_index=k)
        assert len(a.dets) == len(b.dets)
        # other observables' detectors stay listed in ``a``; drop them before comparing
        others = set(observable_of) - {det_id}
        assert [[d for d in x if d not in others] for x in a.dets] == b.dets
        assert a.obs == b.obs and a.p == b.p
    if strip:
        assert not any(i.type == "detector" for i in raw)
