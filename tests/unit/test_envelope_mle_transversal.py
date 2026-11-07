"""Envelope-MLE / Average-MLE on the two-patch TRANSVERSAL_CNOT circuit (observable Z_1, MILP on
all detectors) and the naive-matching fallback of the MILP decoders
(``naive_matching.observable_fallback``): for a named observable it is naive matching on the
observable's detectors, because stim cannot decompose the DEM of all detectors at d >= 5; for the
memory observable it is the problem's own ``NaiveFallback``, as before.

Physics: the MIDSWAP transversal CNOT of ``configs/examples/transversal_cnot.toml`` (half Pauli /
half loss) and a pure-loss composition, and MIDSWAP memory at pure loss. Decoding needs Gurobi
(marker ``gurobi``)."""

from __future__ import annotations

import copy
import pickle
from functools import cache
from typing import Any

import numpy as np
import pytest

from atomloss.circuits import CircuitBundle, build_circuit
from atomloss.config import Config, load_config
from atomloss.decoders.base import Status, shot_inputs
from atomloss.decoders.envelope_bp.build import matching_columns, matching_problem
from atomloss.decoders.naive_matching import ColumnFallback, NaiveFallback
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch

pytestmark = pytest.mark.gurobi

pytest.importorskip("gurobipy")

from atomloss.decoders.average_mle import PreparedAverageMLE  # noqa: E402
from atomloss.decoders.envelope_mle import PreparedEnvelopeMLE  # noqa: E402


@pytest.fixture(autouse=True)
def _license(gurobi_env) -> None:
    """Skip without a Gurobi license (conftest's ``gurobi_env``)."""
    del gurobi_env


SEED = 21
PATTERNS = {3: 30, 5: 8}  # x 2 shots per pattern

CODE: dict[str, Any] = {
    "variant": "MIDSWAP",
    "experiment": "TRANSVERSAL_CNOT",
    "bases": ["Z", "Z"],
    "rounds_per_distance": 3,
    "x_order": ["N0", "N3"],
    "z_order": ["Z0", "Z3"],
    "cnot_pairs": [[0, 1]],
    "refill": "UPON_MEASUREMENT",
}
PAULI = ("reset", "gate1", "gate2", "measure", "idle_pauli")
LOSS = ("loss", "idle_loss", "herald_flip")
NOISE: dict[str, dict[str, float]] = {
    "p0.5_l0.5": {**dict.fromkeys(PAULI, 0.5), **dict.fromkeys(LOSS, 0.25)},
    "p0.0_l1.0": {**dict.fromkeys(PAULI, 1e-8), **dict.fromkeys(LOSS, 0.5)},
}
P = {"p0.5_l0.5": 0.005, "p0.0_l1.0": 0.012}

MLE: dict[str, Any] = {
    "type": "envelope_mle",
    "detectors": [],
    "observable": "Z_1",
    "envelope": "pauli",
    "time_limit": 60.0,
    "mip_gap": 0.01,
}
DECODERS: dict[str, dict[str, Any]] = {
    "mle": MLE,
    # forced fallbacks: in-process deadline (HARD_TIMEOUT), no time to find an incumbent
    # (TIMEOUT_NO_INCUMBENT), a deterministic budget too small for an incumbent (WORK_LIMIT)
    "mle_hard": MLE | {"hard_timeout": 1e-6},
    "mle_tl": MLE | {"time_limit": 1e-9},
    "mle_wl": MLE | {"work_limit": 1e-9},
    "amle": {"type": "average_mle", "detectors": [], "observable": "Z_1", "mip_gap": 0.01},
    "naive": {"type": "naive_matching", "detectors": ["Z_1"], "observable": "Z_1"},
}
FALLBACK_STATUS = (Status.TIMEOUT_NO_INCUMBENT, Status.HARD_TIMEOUT)


def _raw(code: dict[str, Any], comp: str, p: float, d: int, decoders: dict[str, Any]) -> Any:
    return {
        "schema": "atomloss/1",
        "code": copy.deepcopy(code),
        "noise": dict(NOISE[comp]),
        "sweep": {"distances": [d], "p": [p]},
        "sampling": {"seed": SEED, "shots_per_pattern": 2},
        "decoders": copy.deepcopy(decoders),
    }


@cache
def config(comp: str, d: int) -> Config:
    return load_config(_raw(CODE, comp, P[comp], d, DECODERS))


@cache
def bundle(comp: str, d: int) -> CircuitBundle:
    cfg = config(comp, d)
    (point,) = cfg.points()
    return build_circuit(cfg.circuit_spec(), point.d, point.noise)


@cache
def shots(comp: str, d: int) -> ShotBatch:
    (point,) = config(comp, d).points()
    return LossSampler(bundle(comp, d).circuit, point.noise.herald_flip).sample(
        PATTERNS[d], 2, SEED
    )


@cache
def problem(comp: str, d: int, detectors: tuple[str, ...], observable: str) -> LossProblem:
    return LossProblem.build(bundle(comp, d), detectors, observable)


@cache
def prepared(comp: str, d: int, label: str) -> Any:
    dc = config(comp, d).decoders[label]
    return prepare_decoder(problem(comp, d, dc.detectors, dc.observable), dc)


@cache
def decoded(comp: str, d: int, label: str) -> Any:
    return prepared(comp, d, label).open().decode(shots(comp, d))


def truth(comp: str, d: int) -> np.ndarray:
    return shots(comp, d).obs_bool()[:, problem(comp, d, ("Z_1",), "Z_1").obs_index]


CASES = [("p0.5_l0.5", 3), ("p0.5_l0.5", 5), ("p0.0_l1.0", 5)]


@pytest.mark.parametrize(("comp", "d"), CASES)
def test_fallback_is_naive_matching_on_z1(comp: str, d: int) -> None:
    full = problem(comp, d, (), "Z_1")
    zprob = matching_problem(full, ("Z_1",))
    for label in ("mle", "amle"):
        prep = prepared(comp, d, label)
        assert isinstance(prep, PreparedEnvelopeMLE | PreparedAverageMLE)
        fb = prep.fallback
        assert isinstance(fb, ColumnFallback)
        assert fb.fallback.dem_text == NaiveFallback.from_problem(zprob).dem_text
        assert fb.fallback.obs_index == full.obs_index == 1
        np.testing.assert_array_equal(fb.columns, matching_columns(full, zprob))
        assert len(fb.columns) == zprob.num_detectors < full.num_detectors
    if d == 5:  # the DEM of all detectors does not decompose at d = 5
        with pytest.raises(ValueError, match="decompose"):
            full.matching_dem()


@pytest.mark.parametrize(("comp", "d"), CASES)
def test_decodes_transversal_cnot(comp: str, d: int) -> None:
    batch = shots(comp, d)
    res = decoded(comp, d, "mle")
    assert res.pred.shape == res.status.shape == (batch.num_shots,)
    assert set(res.status.tolist()) <= {Status.OK, Status.FLAG_NO_CANDIDATE}
    errors = int(np.count_nonzero(res.pred != truth(comp, d)))
    naive = int(np.count_nonzero(decoded(comp, d, "naive").pred != truth(comp, d)))
    assert errors <= naive, (errors, naive)
    # the pickled prepared decoder (what a spawned worker would get) decodes identically
    clone = pickle.loads(pickle.dumps(prepared(comp, d, "mle")))
    sel = np.arange(min(10, batch.num_shots))
    again = clone.open().decode(batch, sel)
    np.testing.assert_array_equal(again.pred, res.pred[sel])
    np.testing.assert_array_equal(again.status, res.status[sel])


@pytest.mark.parametrize(("comp", "d"), CASES)
@pytest.mark.parametrize("label", ["mle", "amle"])
def test_engine_hard_timeouts_predict_naive_z1(comp: str, d: int, label: str) -> None:
    """Shots the engine marks as hard timeouts get the Z_1 naive prediction without a solve; the
    other shots are decoded as before."""
    batch = shots(comp, d)
    n = batch.num_shots
    sel = np.array([3, n - 1, 0, 7, n // 2, 1, 5, 2], dtype=np.int64)
    killed = [0, 2, 3, 6]
    res = prepared(comp, d, label).open().decode(batch, sel, hard_timeout=killed)
    naive = decoded(comp, d, "naive").pred
    assert (res.status[killed] == Status.HARD_TIMEOUT).all()
    np.testing.assert_array_equal(res.pred[killed], naive[sel[killed]])
    if label == "mle":
        rest = np.setdiff1d(np.arange(len(sel)), killed)
        full = decoded(comp, d, "mle")
        np.testing.assert_array_equal(res.pred[rest], full.pred[sel[rest]])
        np.testing.assert_array_equal(res.status[rest], full.status[sel[rest]])


@pytest.mark.parametrize(("comp", "d"), CASES)
@pytest.mark.parametrize("label", ["mle_hard", "mle_tl", "mle_wl"])
def test_solver_fallbacks_predict_naive_z1(comp: str, d: int, label: str) -> None:
    """In-process deadline, time limit and work limit without an incumbent: the MILP session's
    fallback (MilpSession passes all detectors) equals naive matching on Z_1."""
    res = decoded(comp, d, label)
    naive = decoded(comp, d, "naive").pred
    trivial = shot_inputs(problem(comp, d, (), "Z_1").view, shots(comp, d), None).trivial
    use = np.isin(res.status, FALLBACK_STATUS) | (
        (res.status == Status.WORK_LIMIT) & np.isnan(res.objective)
    )
    expected = {"mle_hard": Status.HARD_TIMEOUT, "mle_tl": Status.TIMEOUT_NO_INCUMBENT}
    if label in expected:  # every non-trivial shot falls back
        assert (res.status[~trivial] == expected[label]).all()
        assert use[~trivial].all() and use.any()
    # (a work limit of 1e-9 still finds an incumbent on small d = 3 models: no fallback needed)
    np.testing.assert_array_equal(res.pred[use], naive[use])


@pytest.mark.parametrize("label", ["mle", "amle"])
def test_memory_fallback_unchanged(label: str) -> None:
    """observable = "": the old code path, NaiveFallback.from_problem(problem) itself."""
    code = CODE | {"experiment": "MEMORY", "bases": ["Z"]}
    del code["cnot_pairs"]
    decoders = {
        "mle": {"type": "envelope_mle", "envelope": "pauli", "time_limit": 60.0, "mip_gap": 0.01},
        "amle": {"type": "average_mle", "mip_gap": 0.01},
    }
    cfg = load_config(_raw(code, "p0.0_l1.0", 0.02, 5, decoders))
    (point,) = cfg.points()
    b = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    dc = cfg.decoders[label]
    prob = LossProblem.build(b, dc.detectors, dc.observable)
    prep = prepare_decoder(prob, dc)
    assert isinstance(prep, PreparedEnvelopeMLE | PreparedAverageMLE)
    assert type(prep.fallback) is NaiveFallback
    old = NaiveFallback.from_problem(prob)
    assert prep.fallback.dem_text == old.dem_text
    assert prep.fallback.obs_index == old.obs_index == prob.obs_index
