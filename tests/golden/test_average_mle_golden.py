"""Average-MLE against ``decoders/`` (regression fixtures).

- Averaged measurement DEMs (``mle/average_mle_dem.npz``): same mechanisms in the same order with
  bit-equal probabilities. Default run: the table's ``test_subset``; slow run: every measurement
  of every case, plus the GF(2) rank check below.
- Per-event DEMs: an event whose measurement enters a detector or the observable always has a
  non-empty DEM (a lost readout is randomised in both bases).
- Decoding the stored shots (Gurobi, MIPGap 0, as stored): every stored solve is OPTIMAL,
  predictions equal ``pred__average_mle`` except at recorded ties (``obj_flip - obj <=
  TIE_TOLERANCE``) and objectives equal ``obj__average_mle`` within ``OBJ_RTOL`` relative to
  ``max(1, |obj|)`` (within ``TIE_TOLERANCE`` at a tie). As for Envelope-MLE
  (``test_envelope_mle_golden``), the objective is the exact ``c.x`` of the rounded incumbent and
  the solver is deterministic, so the tolerance only absorbs last-bit changes of the weights.
"""

from __future__ import annotations

import multiprocessing
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from golden_data import (
    CASES,
    GRB_OPTIMAL,
    TIE_TOLERANCE,
    case_batch,
    decoder_config,
    decoder_shots,
    meta,
    outputs,
    problem,
    table,
    table_subset,
)

from atomloss.config.enums import Envelope
from atomloss.decoders.base import Status, shot_inputs
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss.batch import ShotBatch
from atomloss.loss.model import flat_instructions

pytest.importorskip("gurobipy")
from atomloss.decoders.average_mle import AveragedDems, PreparedAverageMLE

pytestmark = pytest.mark.golden

OBJ_RTOL = 1e-9
WORKERS = 16


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


def measurements_in_detectors(case: str) -> set[int]:
    """Measurements referenced by a DETECTOR or the observable of the case's ``mle`` problem."""
    p = problem(case, "mle")
    out: set[int] = set()
    num = 0
    for op in flat_instructions(p.circuit):
        if op.name == "DETECTOR" or (
            op.name == "OBSERVABLE_INCLUDE" and int(op.gate_args_copy()[0]) == p.obs_index
        ):
            out.update(num + t.value for t in op.targets_copy())
        num += op.num_measurements
    return out


def check_measurement_dems(case: str, dems: AveragedDems, measurements: list[int]) -> None:
    want = table(case, "mle", "average_mle_dem").by_group("p")
    for m in measurements:
        got = dems.measurement_dem(m)
        items = [(key, (p,)) for key, p in zip(got.column_keys(), got.p.tolist(), strict=True)]
        assert items == want[m], m


def check_event_dems(case: str, rows: EventRows, events: np.ndarray) -> None:
    p = problem(case, "mle")
    visible = measurements_in_detectors(case)
    l2m = p.model.loss_to_measurement
    counts = rows.counts()
    empty = [e for e in events.tolist() if int(l2m.row(e)[0]) in visible and not counts[e]]
    assert not empty


@pytest.mark.parametrize("case", CASES)
def test_measurement_dems(case: str) -> None:
    p = problem(case, "mle")
    subset = table_subset(case, "mle/average_mle_dem.npz")
    measurements = list(range(p.num_measurements)) if subset is None else subset
    events = p.model.measurement_to_loss.take(np.asarray(measurements, dtype=np.int64))
    rows = EventRows.build(p, Envelope.REMOVE_GATES, events=events)
    model = p.model
    dems = AveragedDems.build(p.loss_free_dem(), rows, model.measurement_to_loss, model.loss_prob)
    assert dems.num_pauli == table(case, "mle", "pauli_dem").num_items
    check_measurement_dems(case, dems, measurements)
    check_event_dems(case, rows, np.unique(events))


@cache
def prepared(case: str) -> PreparedAverageMLE:
    """The case's stored Average-MLE config (MIPGap 0, TimeLimit 600 s, Threads 1), full rows."""
    # forkserver: never fork this process, which may already hold a Gurobi Env
    with multiprocessing.get_context("forkserver").Pool(WORKERS) as pool:
        prep = prepare_decoder(
            problem(case, "mle"), decoder_config(case, "average_mle"), map_fn=pool.imap
        )
    assert isinstance(prep, PreparedAverageMLE)
    return prep


def gf2_rank(columns: list[list[int]]) -> int:
    basis: dict[int, int] = {}
    for col in columns:
        v = sum(1 << d for d in col)
        while v:
            top = v.bit_length() - 1
            if top not in basis:
                basis[top] = v
                break
            v ^= basis[top]
    return len(basis)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_measurement_dems_all(case: str) -> None:
    p = problem(case, "mle")
    prep = prepared(case)
    check_measurement_dems(case, prep.dems, list(range(p.num_measurements)))
    rows = EventRows.build(p, Envelope.REMOVE_GATES)  # memoised by prepare
    assert rows.reachable.sum() == len(np.unique(p.model.measurement_to_loss.indices))
    check_event_dems(case, rows, np.flatnonzero(rows.reachable))
    # every event row lies in the span of the Pauli DEM, so Pauli errors explain any syndrome the
    # circuit can produce (heralded or not) and no MILP is infeasible: full rank, except the toric
    # code's global parity (rank D - 1), which loss preserves
    pauli = p.loss_free_dem().column_lists()
    rank = gf2_rank(pauli)
    assert rank == p.num_detectors - case.startswith("toric")
    assert gf2_rank(pauli + rows.dem.column_lists()) == rank


_WORKER: dict[str, Any] = {}


def _init_worker(prep: PreparedAverageMLE, batch: ShotBatch) -> None:
    _WORKER.update(session=prep.open(), batch=batch)


def _decode(shots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    result = _WORKER["session"].decode(_WORKER["batch"], shots)
    assert result.objective is not None
    return result.pred, result.status, result.objective


@pytest.mark.gurobi
@pytest.mark.parametrize("case", CASES)
def test_predictions(gurobi_env: Any, case: str) -> None:
    del gurobi_env  # license check only; workers create their own Env
    prep = prepared(case)
    batch, shots = case_batch(case), decoder_shots(case)
    chunks = np.array_split(shots, 4 * WORKERS)
    ctx = multiprocessing.get_context("forkserver")
    with ctx.Pool(WORKERS, initializer=_init_worker, initargs=(prep, batch)) as pool:
        parts = pool.map(_decode, chunks)
    pred = np.concatenate([x[0] for x in parts])
    status = np.concatenate([x[1] for x in parts])
    obj = np.concatenate([x[2] for x in parts])
    out = outputs(case)
    want, want_obj = out["pred__average_mle"].astype(bool), out["obj__average_mle"]
    assert np.all(out["grb_status__average_mle"] == GRB_OPTIMAL)
    tie = out["obj_flip__average_mle"] - want_obj <= TIE_TOLERANCE
    differ = pred != want
    assert not np.any(differ & ~tie), np.flatnonzero(differ & ~tie)
    inputs = shot_inputs(prep.view, batch, shots)
    expected = np.where(inputs.no_candidate, Status.FLAG_NO_CANDIDATE, Status.OK)
    np.testing.assert_array_equal(status, expected)
    tolerance = np.where(tie, TIE_TOLERANCE, OBJ_RTOL * np.maximum(1.0, np.abs(want_obj)))
    assert np.all(np.abs(obj - want_obj) <= tolerance)
    errors = int(np.sum(pred != inputs.obs))
    stored = meta(case)["stats"]["outputs"]["decoders"]["average_mle"]["errors"]
    assert abs(errors - stored) <= int(differ.sum())
