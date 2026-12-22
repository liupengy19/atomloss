"""Envelope-BP on the two-patch TRANSVERSAL_CNOT circuit (the physics of
``configs/examples/transversal_cnot.toml``) at d = 5: preparation (the Naive Matching fallback
for killed shots lives on the matching detectors, whose DEM stim decomposes, unlike the DEM of
all detectors), decoding with BP on all detectors and on the Z detectors of both patches, hard
timeouts, pickling, and the check that a named observable is among the matching detectors."""

from __future__ import annotations

import copy
import dataclasses
import pickle
import tomllib
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from atomloss.circuits import CircuitBundle, build_circuit
from atomloss.config import Config, ConfigError, EnvelopeBPConfig, load_config
from atomloss.decoders.base import Status
from atomloss.decoders.envelope_bp import PreparedEnvelopeBP, prepare
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch

EXAMPLE = Path(__file__).resolve().parents[2] / "configs" / "examples" / "transversal_cnot.toml"
D = 5
PATTERNS = 150  # x 2 shots per pattern
SEED = 5

EBP = {"type": "envelope_bp", "observable": "Z_1", "matching_detectors": ["Z_1"]}
DECODERS: dict[str, dict[str, Any]] = {
    "ebp": EBP,  # BP on all detectors
    "ebp_z": EBP | {"detectors": ["Z_0", "Z_1"]},  # BP on the Z detectors of both patches
    "naive": {"type": "naive_matching", "detectors": ["Z_1"], "observable": "Z_1"},
}


def raw_config(decoders: dict[str, dict[str, Any]], d: int = D) -> dict[str, Any]:
    """The example's code and noise at its lowest p and one distance, with ``decoders``."""
    with EXAMPLE.open("rb") as fh:
        raw = tomllib.load(fh)
    raw["sweep"] = {"distances": [d], "p": raw["sweep"]["p"][:1]}
    raw["decoders"] = copy.deepcopy(decoders)
    return raw


@cache
def config() -> Config:
    return load_config(raw_config(DECODERS))


@cache
def bundle() -> CircuitBundle:
    cfg = config()
    (point,) = cfg.points()
    return build_circuit(cfg.circuit_spec(), point.d, point.noise)


@cache
def shots() -> ShotBatch:
    (point,) = config().points()
    return LossSampler(bundle().circuit, point.noise.herald_flip).sample(PATTERNS, 2, SEED)


@cache
def problem(label: str) -> LossProblem:
    dc = config().decoders[label]
    return LossProblem.build(bundle(), dc.detectors, dc.observable)


@cache
def predictions(label: str) -> np.ndarray:
    prep = prepare_decoder(problem(label), config().decoders[label])
    return prep.open().decode(shots()).pred


def truth() -> np.ndarray:
    return shots().obs_bool()[:, problem("naive").obs_index]


def test_example_physics() -> None:
    cfg = config()
    assert cfg.code.experiment.value == "TRANSVERSAL_CNOT" and cfg.code.num_patches == 2
    assert problem("naive").obs_index == 1  # Z_1
    # what used to break: stim cannot decompose the DEM of all detectors (nor of Z_0 + Z_1) at
    # d = 5, so the fallback must come from the matching detectors
    for label in ("ebp", "ebp_z"):
        with pytest.raises(ValueError, match="decompose"):
            problem(label).matching_dem()


@pytest.mark.parametrize("label", ["ebp", "ebp_z"])
def test_decodes_transversal_cnot(label: str) -> None:
    dc = config().decoders[label]
    assert isinstance(dc, EnvelopeBPConfig) and dc.matching_detectors == ("Z_1",)
    prep = prepare_decoder(problem(label), dc)
    assert isinstance(prep, PreparedEnvelopeBP)
    assert prep.fallback.obs_index == 1
    batch = shots()
    session = prep.open()
    res = session.decode(batch)
    assert res.pred.shape == res.status.shape == (batch.num_shots,)
    assert set(res.status.tolist()) <= {Status.OK, Status.UNMATCHED}
    errors = int(np.count_nonzero(res.pred != truth()))
    naive = int(np.count_nonzero(predictions("naive") != truth()))
    assert 0 < errors <= 0.5 * naive, (errors, naive)  # 14 and 15 vs 47 of 300
    # killed shots (positions in the selection) get the Naive Matching prediction on the Z_1
    # detectors; the others are decoded as before
    sel = np.array([7, 250, 3, 18, 41, 0, 299, 120], dtype=np.int64)
    killed = [1, 2, 5, 6]
    hard = session.decode(batch, sel, hard_timeout=killed)
    assert (hard.status[killed] == Status.HARD_TIMEOUT).all()
    np.testing.assert_array_equal(hard.pred[killed], predictions("naive")[sel[killed]])
    rest = np.setdiff1d(np.arange(len(sel)), killed)
    np.testing.assert_array_equal(hard.pred[rest], res.pred[sel[rest]])
    np.testing.assert_array_equal(hard.status[rest], res.status[sel[rest]])
    clone = pickle.loads(pickle.dumps(prep))  # what a worker gets
    again = clone.open().decode(batch, sel, hard_timeout=killed)
    np.testing.assert_array_equal(again.pred, hard.pred)
    np.testing.assert_array_equal(again.status, hard.status)
    session.close()


@pytest.mark.parametrize(
    "decoder",
    [
        {"type": "envelope_bp", "observable": "Z_1"},  # default matching_detectors ['Z_0']
        {"type": "envelope_bp", "observable": "Z_1", "matching_detectors": ["Z_0"]},
        {"type": "envelope_bp", "observable": "Z_0", "matching_detectors": ["Z_1"]},
        {
            "type": "envelope_bp",
            "observable": "Z_1",
            "detectors": ["Z_0", "Z_1"],
            "matching_detectors": ["Z_0"],
        },
    ],
)
def test_observable_outside_the_matching_detectors_is_refused(decoder: dict[str, Any]) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(raw_config({"bp": decoder}, d=3))
    err = info.value
    assert err.key == "decoders.bp.matching_detectors"
    observable = decoder["observable"]
    assert f"matching_detectors = [{observable!r}]" in err.reason
    assert repr(observable) in err.reason


def test_observable_among_the_matching_detectors_loads() -> None:
    for decoder in (
        {"type": "envelope_bp", "observable": "Z_0"},  # the default ['Z_0']
        {"type": "envelope_bp", "observable": "Z_1", "matching_detectors": ["Z_1"]},
        {"type": "envelope_bp", "observable": "Z_1", "matching_detectors": ["Z_0", "Z_1"]},
    ):
        load_config(raw_config({"bp": decoder}, d=3))


def test_the_check_applies_to_configs_built_in_python() -> None:
    cfg = load_config(raw_config({"bp": EBP}, d=3))
    bad = EnvelopeBPConfig(observable="Z_1")  # the decoder alone cannot know the circuit
    assert bad.matching_detectors == ("Z_0",)
    with pytest.raises(ConfigError, match="does not select its detectors"):
        dataclasses.replace(cfg, decoders={"bp": bad})
    (point,) = cfg.points()
    b = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    with pytest.raises(ValueError, match="matching_detectors"):
        prepare(LossProblem.build(b, (), "Z_1"), bad)
