"""Envelope-Matching option ``zero_own_flip`` (the published rule's own measurement-flip edge):
``measurement_flips`` against stim's measurement-to-detection converter, the own-flip mask of the
envelope edges, the log factors and predictions of the decoder (against the per-shot pymatching
procedure with weight 0 on those edges), and the config field (left out of the normalized table
at its default, so existing hashes stay)."""

from __future__ import annotations

import dataclasses
import pickle
from functools import cache

import numpy as np
import pytest
from test_marginal_matching import (
    Contribution,
    memory_problem,
    per_shot_decode,
    shots,
    transversal_problem,
)

from atomloss.config import ConfigError, config_hash, load_config
from atomloss.config.decoders import EnvelopeMatchingConfig
from atomloss.config.enums import Experiment
from atomloss.decoders.envelope_matching import (
    PreparedEnvelopeMatching,
    measurement_flips,
    own_flip_mask,
    prepare,
)
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder

WEIGHTS = {3: (0.25, 0.5)}


def problem_of(which: str) -> LossProblem:
    return memory_problem() if which == "memory" else transversal_problem()


def config(problem: LossProblem, *, zero_own_flip: bool) -> EnvelopeMatchingConfig:
    return EnvelopeMatchingConfig(
        detectors=problem.detectors,
        observable=problem.observable,
        weights=WEIGHTS,
        zero_own_flip=zero_own_flip,
    )


@cache
def prepared(which: str, zero_own_flip: bool) -> PreparedEnvelopeMatching:
    problem = problem_of(which)
    return prepare(problem, config(problem, zero_own_flip=zero_own_flip))


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_measurement_flips_match_stim(which: str) -> None:
    """Flipping measurement m alone flips exactly ``measurement_flips(problem)[m]`` (stim's
    measurements-to-detections converter, relative to the all-zero record)."""
    problem = problem_of(which)
    circuit = problem.circuit_without_loss
    converter = circuit.compile_m2d_converter()
    m = problem.num_measurements
    records = np.zeros((m + 1, m), dtype=np.bool_)
    records[np.arange(1, m + 1), np.arange(m)] = True
    det, obs = converter.convert(measurements=records, separate_observables=True)
    det = det[1:] ^ det[0]
    obs = obs[1:] ^ obs[0]
    flips = measurement_flips(problem)
    assert len(flips) == m
    for k, (dets, o) in enumerate(flips):
        assert dets == tuple(np.flatnonzero(det[k]).tolist())
        assert o == bool(obs[k, problem.obs_index])
    assert any(dets for dets, _ in flips) and any(o for _, o in flips)


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_own_flip_mask(which: str) -> None:
    problem = problem_of(which)
    prep = prepared(which, True)
    mask = prep.own_flip
    assert mask is not None
    assert np.array_equal(mask, own_flip_mask(problem, prep.edges))
    table = prep.edges.table
    flips = measurement_flips(problem)
    per_meas = np.add.reduceat(mask.astype(np.int64), table.meas_ptr[:-1])
    per_meas[np.diff(table.meas_ptr) == 0] = 0
    assert per_meas.max() == 1  # at most one own-flip edge per measurement
    for m in range(table.num_measurements):
        lo = int(table.meas_ptr[m])
        for i, edge in enumerate(table.measurement_edges(m)):
            assert mask[lo + i] == (bool(flips[m][0]) and edge == flips[m])
    # every measurement whose flip touches the matching graph has its flip edge among its
    # envelope edges (the loss of its atom just before it randomizes the bit)
    has = np.diff(table.meas_ptr) > 0
    touched = np.array([bool(d) for d, _ in flips])
    assert np.array_equal(per_meas.astype(bool), touched & has)
    assert int(per_meas.sum()) > 0


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_log_factors_and_weights(which: str) -> None:
    on, off = prepared(which, True), prepared(which, False)
    assert off.own_flip is None
    mask = on.own_flip
    assert mask is not None
    lf_on, lf_off = on.log_factors(), off.log_factors()
    assert np.all(np.isneginf(lf_on[mask]))
    assert np.array_equal(lf_on[~mask], lf_off[~mask])
    assert np.all(np.isfinite(lf_off))
    # with_weights (atomloss tune) keeps the rule
    moved = on.with_weights(0.3, 0.4)
    assert moved.own_flip is mask
    assert np.all(np.isneginf(moved.log_factors()[mask]))


def contributions(prep: PreparedEnvelopeMatching) -> list[list[Contribution]]:
    """What a herald of each measurement adds, with weight 0 on its own-flip edge."""
    edges = prep.edges
    table = edges.table
    w_time, w_space = prep.weights
    avg = table.base.avg_weight
    mask = prep.own_flip
    out: list[list[Contribution]] = []
    for m in range(table.num_measurements):
        lo = int(table.meas_ptr[m])
        row: list[Contribution] = []
        for i, (dets, obs) in enumerate(table.measurement_edges(m)):
            k = lo + i
            w = (w_time if edges.time_like[k] else w_space) * prep.scale * avg
            if mask is not None and mask[k]:
                w = 0.0
            row.append((dets, obs, w, int(edges.mult[k])))
        out.append(row)
    return out


@pytest.mark.parametrize("which", ["memory", "transversal"])
def test_predictions_equal_per_shot_procedure(which: str) -> None:
    prep = prepared(which, True)
    problem = problem_of(which)
    batch = shots(Experiment.MEMORY if which == "memory" else Experiment.TRANSVERSAL_CNOT)
    result = prep.open().decode(batch)
    assert not result.status.any()
    np.testing.assert_array_equal(result.pred, per_shot_decode(problem, batch, contributions(prep)))
    # the rule changes the weights of heralded shots (not necessarily the predictions)
    assert not np.array_equal(prep.log_factors(), prepared(which, False).log_factors())


def test_registry_and_pickle() -> None:
    problem = memory_problem()
    prep = prepare_decoder(problem, config(problem, zero_own_flip=True))
    assert isinstance(prep, PreparedEnvelopeMatching) and prep.own_flip is not None
    clone = pickle.loads(pickle.dumps(prep))
    batch = shots()
    np.testing.assert_array_equal(clone.open().decode(batch).pred, prep.open().decode(batch).pred)


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------


def raw(**decoder: object) -> dict[str, object]:
    return {
        "schema": "atomloss/1",
        "code": {"variant": "MIDSWAP", "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]},
        "noise": dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5)
        | {"loss": 0.25, "idle_loss": 0.25, "herald_flip": 0.25},
        "sweep": {"distances": [3], "p": [0.01]},
        "sampling": {"seed": 1},
        "decoders": {
            "em": {
                "type": "envelope_matching",
                "detectors": ["Z_0"],
                "weights": {"d3": [0.25, 0.5]},
            }
            | decoder
        },
    }


def test_config_field_is_left_out_at_its_default() -> None:
    default = load_config(raw())
    explicit = load_config(raw(zero_own_flip=False))
    assert "zero_own_flip" not in default.decoders["em"].to_dict()
    assert explicit == default and config_hash(explicit) == config_hash(default)
    on = load_config(raw(zero_own_flip=True))
    table = on.decoders["em"].to_dict()
    assert table["zero_own_flip"] is True
    assert config_hash(on) != config_hash(default)
    assert load_config(on.to_dict()) == on
    assert dataclasses.replace(on.decoders["em"], zero_own_flip=False) == default.decoders["em"]


def test_config_rejects_a_non_bool() -> None:
    with pytest.raises(ConfigError) as info:
        load_config(raw(zero_own_flip=1))
    assert info.value.key == "decoders.em.zero_own_flip"
    assert "expected a bool" in info.value.reason
