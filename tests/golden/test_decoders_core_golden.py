"""Decoder core layer and Naive Matching against ``decoders/`` (regression fixtures).

Problems are rebuilt from the circuit index (spec + full-precision noise), so every comparison is
exact: the problem circuits and loss-free DEMs by sha256, the Pauli DEM (order, probabilities,
weights), the matching base graph, the envelope rows of every loss event (remove-gates: the
recommended ``test_subset`` by default, every event in the slow test), the decoder inputs of the
stored shots and the Naive Matching predictions.
"""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import numpy as np
import pytest
from golden_data import (
    CASES,
    PROBLEMS,
    Key,
    bundle,
    case_batch,
    decoder_config,
    decoder_shots,
    meta,
    outputs,
    problem,
    sha256_text,
    table,
    table_subset,
)

from atomloss.config.enums import Envelope
from atomloss.decoders.base import shot_inputs
from atomloss.decoders.dem import SparseDEM
from atomloss.decoders.marginal_matching import BaseGraph
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss import gauge_tolerant_dem

pytestmark = pytest.mark.golden


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


def items(dem: SparseDEM, *columns: np.ndarray) -> list[tuple[Key, tuple[float, ...]]]:
    """``dem`` as stored table items: ((detectors, observable), (column values...))."""
    values = [c.tolist() for c in columns]
    return [(key, tuple(v[j] for v in values)) for j, key in enumerate(dem.column_keys())]


@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("case", CASES)
def test_problem(case: str, name: str) -> None:
    info = meta(case)["problems"][name]
    p = problem(case, name)
    assert p.det_columns.tolist() == info["det_columns"]
    assert p.obs_index == info["obs_index"]
    assert p.num_detectors == info["num_detectors"]
    assert p.bundle.num_detectors == info["num_unfiltered_detectors"]
    assert p.num_loss == info["num_loss"] and p.num_measurements == info["num_measurements"]
    assert sha256_text(p.circuit) == info["circuit_sha256"]
    assert sha256_text(p.circuit_without_loss) == info["circuit_without_loss_sha256"]
    assert sha256_text(gauge_tolerant_dem(p.circuit_without_loss)) == info["dem_sha256"]


@pytest.mark.parametrize("case", CASES)
def test_loss_free_dem(case: str) -> None:
    """MILP Pauli DEM: mechanisms in DEM order, probabilities and weights bit-equal."""
    pauli = problem(case, "mle").loss_free_dem()
    want = table(case, "mle", "pauli_dem").by_group("p", "weight")[0]
    assert items(pauli, pauli.p, pauli.weights()) == want


@pytest.mark.parametrize("case", CASES)
def test_matching_base_graph(case: str) -> None:
    """The decomposed loss-free DEM, merged and sorted, and the base graph's average weight."""
    p = problem(case, "matching")
    edges = SparseDEM.from_stim(
        p.matching_dem(), p.obs_index, decompose=True, num_detectors=p.num_detectors
    )
    edges = edges.merged().sorted()
    base = table(case, "matching", "base")
    assert items(edges, edges.weights(), edges.p) == base.by_group("weight", "p")[0]
    assert BaseGraph.from_problem(p).avg_weight == float(base["avg_weight"])


def _check_rows(case: str, name: str, rows: EventRows, events: list[int]) -> None:
    want = table(case, name, f"rows_{rows.envelope.value}").by_group("p")
    for e in events:  # same rows, same DEM order, same probabilities
        dem = rows.event_dem(e)
        assert items(dem, dem.p) == want[e], e


@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("case", CASES)
def test_pauli_rows(case: str, name: str) -> None:
    rows = EventRows.build(problem(case, name), Envelope.PAULI)
    stored = [g for g, _ in table(case, name, "rows_pauli").groups()]
    assert np.flatnonzero(rows.reachable).tolist() == stored
    _check_rows(case, name, rows, stored)


@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("case", CASES)
def test_remove_gates_rows(case: str, name: str) -> None:
    subset = table_subset(case, f"{name}/rows_remove_gates.npz")
    if subset is None:
        subset = [g for g, _ in table(case, name, "rows_remove_gates").groups()]
    rows = EventRows.build(problem(case, name), Envelope.REMOVE_GATES, events=subset)
    assert np.flatnonzero(rows.reachable).tolist() == subset
    _check_rows(case, name, rows, subset)


@pytest.mark.slow
@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("case", CASES)
def test_remove_gates_rows_all_events(case: str, name: str) -> None:
    info = meta(case)["problems"][name]
    fresh = LossProblem.build(bundle(meta(case)["circuit"]), info["detectors"], info["observable"])
    with multiprocessing.get_context("fork").Pool(8) as pool:
        rows = EventRows.build(fresh, Envelope.REMOVE_GATES, map_fn=pool.imap)
    stored = [g for g, _ in table(case, name, "rows_remove_gates").groups()]
    assert np.flatnonzero(rows.reachable).tolist() == stored
    _check_rows(case, name, rows, stored)


@pytest.mark.parametrize("name", PROBLEMS)
@pytest.mark.parametrize("case", CASES)
def test_shot_inputs(case: str, name: str) -> None:
    out = outputs(case)
    p = problem(case, name)
    inputs = shot_inputs(p.view, case_batch(case), decoder_shots(case))
    np.testing.assert_array_equal(inputs.herald_ptr, out["herald_indptr"])
    np.testing.assert_array_equal(inputs.herald_ids, out["herald_indices"])
    np.testing.assert_array_equal(inputs.no_candidate, out["no_candidate"].astype(bool))
    np.testing.assert_array_equal(inputs.obs, out["obs"][:, p.obs_index].astype(bool))
    for label, info in meta(case)["decoders"].items():  # trivial shots: every decoder said 0
        if info["problem"] == name:
            assert not out[f"pred__{label}"][inputs.trivial].any(), label


@pytest.mark.parametrize("case", CASES)
def test_naive_matching_predictions(case: str) -> None:
    p = problem(case, "matching")
    session = prepare_decoder(p, decoder_config(case, "naive_matching")).open()
    result = session.decode(case_batch(case), decoder_shots(case))
    out = outputs(case)
    np.testing.assert_array_equal(result.pred, out["pred__naive_matching"].astype(bool))
    errors = int(np.sum(result.pred != out["obs"][:, p.obs_index]))
    assert errors == meta(case)["stats"]["outputs"]["decoders"]["naive_matching"]["errors"]
