"""atomloss.decoders.naive_matching: predictions, selections, fallback object and pickling."""

from __future__ import annotations

import pickle
from functools import cache

import numpy as np
import pymatching
import pytest
import stim

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config.decoders import NaiveMatchingConfig
from atomloss.config.enums import Basis, Experiment, Variant
from atomloss.decoders.base import PreparedDecoder, Status
from atomloss.decoders.naive_matching import NaiveFallback, prepare
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler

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


@cache
def bundle(experiment: Experiment = Experiment.MEMORY) -> CircuitBundle:
    bases = (Basis.Z,) if experiment is Experiment.MEMORY else (Basis.Z, Basis.Z)
    spec = CircuitSpec(variant=Variant.MIDSWAP, experiment=experiment, bases=bases)
    return build_circuit(spec, 3, NOISE)


@cache
def batch(experiment: Experiment = Experiment.MEMORY):
    return LossSampler(bundle(experiment).circuit, NOISE.herald_flip).sample(150, 2, seed=11)


@pytest.mark.parametrize(
    ("experiment", "detectors", "observable"),
    [
        (Experiment.MEMORY, ("Z_0",), ""),
        (Experiment.MEMORY, (), ""),
        (Experiment.TRANSVERSAL_CNOT, ("Z_1",), "Z_1"),
        (Experiment.TRANSVERSAL_CNOT, (), "Z_0"),
    ],
)
def test_predictions_match_pymatching(experiment, detectors, observable) -> None:
    problem = LossProblem.build(bundle(experiment), detectors, observable)
    cfg = NaiveMatchingConfig(detectors=detectors, observable=observable)
    prepared: PreparedDecoder = prepare(problem, cfg)
    assert prepared.kind == "matching"
    shots = batch(experiment)
    session = prepared.open()
    result = session.decode(shots)
    assert result.pred.dtype == np.bool_ and result.pred.shape == (shots.num_shots,)
    assert result.status.dtype == np.uint8 and not result.status.any()
    assert result.objective is None and result.seconds >= 0
    dem = problem.circuit_without_loss.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    det = shots.det_bool(problem.det_columns)
    expected = np.asarray(matching.decode_batch(det))[:, problem.obs_index].astype(bool)
    np.testing.assert_array_equal(result.pred, expected)
    errors = int(np.sum(result.pred != shots.obs_bool()[:, problem.obs_index]))
    assert errors < shots.num_shots // 2  # better than guessing
    session.close()


def test_selections_and_hard_timeouts() -> None:
    problem = LossProblem.build(bundle(), ("Z_0",), "")
    session = prepare(problem, NaiveMatchingConfig(detectors=("Z_0",))).open()
    shots = batch()
    full = session.decode(shots)
    for sel in (slice(10, 40), np.array([299, 0, 7, 7]), np.zeros(0, dtype=np.int64)):
        part = session.decode(shots, sel, hard_timeout=[0] if len(np.arange(300)[sel]) else ())
        idx = np.arange(shots.num_shots)[sel]
        np.testing.assert_array_equal(part.pred, full.pred[idx])
        if len(idx):
            assert part.status[0] == Status.HARD_TIMEOUT and not part.status[1:].any()


def test_fallback_pickles_without_the_graph() -> None:
    problem = LossProblem.build(bundle(), (), "")
    fallback = NaiveFallback.from_problem(problem)
    det = batch().det_bool(problem.det_columns)
    before = fallback.predict(det)
    assert fallback._matching is not None
    blob = pickle.dumps(fallback)
    assert len(blob) < 10 * len(fallback.dem_text)
    clone = pickle.loads(blob)
    assert clone._matching is None and clone.obs_index == 0
    np.testing.assert_array_equal(clone.predict(det), before)
    assert stim.DetectorErrorModel(clone.dem_text) == problem.matching_dem()  # exact text
    assert clone.predict(np.zeros((0, problem.num_detectors), bool)).shape == (0,)
    with pytest.raises(ValueError):
        clone.predict(np.zeros(3, bool))
    prepared = pickle.loads(pickle.dumps(prepare(problem, NaiveMatchingConfig())))
    np.testing.assert_array_equal(prepared.open().decode(batch()).pred, before)


def test_unflippable_observable_predicts_zero() -> None:
    dem = stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) D1\nerror(0.1) D0")
    fallback = NaiveFallback(dem, 3)
    det = np.array([[1, 1], [1, 0], [0, 0]], dtype=bool)
    np.testing.assert_array_equal(fallback.predict(det), [False, False, False])


def test_unmatchable_syndromes_predict_zero() -> None:
    """Without Pauli noise (pure-loss configs) the loss-free DEM has no mechanism at all; a
    detection event from a lost measurement cannot be matched: such shots predict 0 (counted in
    ``unmatched``) instead of failing the whole batch, the other shots are decoded normally."""
    pure_loss = NoiseRates(
        reset=0.0,
        gate1=0.0,
        gate2=0.0,
        measure=0.0,
        idle_pauli=0.0,
        loss=0.01,
        idle_loss=0.005,
        herald_flip=0.0,
    )
    circuit = build_circuit(CircuitSpec(variant=Variant.MIDSWAP), 3, pure_loss)
    problem = LossProblem.build(circuit, ("Z_0",), "")
    shots = LossSampler(circuit.circuit, 0.0).sample(64, 1, seed=4)
    det = shots.det_bool(problem.det_columns)
    noisy = det.any(axis=1)
    assert noisy.any() and not noisy.all()
    session = prepare(problem, NaiveMatchingConfig(detectors=("Z_0",))).open()
    result = session.decode(shots)
    assert not result.pred.any()
    np.testing.assert_array_equal(result.status, np.where(noisy, Status.UNMATCHED, Status.OK))
    assert session.unmatched == session.fallback.unmatched == int(noisy.sum())
    killed = int(np.flatnonzero(noisy)[0])  # the engine's hard timeout wins over UNMATCHED
    again = session.decode(shots, hard_timeout=[killed])
    assert again.status[killed] == Status.HARD_TIMEOUT
    assert int((again.status == Status.UNMATCHED).sum()) == int(noisy.sum()) - 1
    # a graph with mechanisms: only the unmatchable shot of a batch predicts 0
    dem = stim.DetectorErrorModel("error(0.1) D0 L0\nerror(0.1) D0 D1\nerror(0.1) D2 D3")
    fallback = NaiveFallback(dem, 0)
    det = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0]], dtype=bool)
    np.testing.assert_array_equal(fallback.predict(det), [True, False, True])
    assert fallback.unmatched == 1
    pred, unmatched = fallback.predict_masked(det)
    np.testing.assert_array_equal(pred, [True, False, True])
    np.testing.assert_array_equal(unmatched, [False, True, False])
    assert fallback.unmatched == 2
    assert pickle.loads(pickle.dumps(fallback)).unmatched == 0
    with pytest.raises(ValueError, match="columns"):  # other pymatching errors still propagate
        fallback.predict(np.zeros((2, 3), dtype=bool))
