"""Envelope-MLE against ``decoders/`` (regression fixtures).

- Patterns (no solver): ``MeasurementPatterns`` of every measurement for the Pauli envelope, and
  of the recommended ``test_subset`` for the remove-gates envelope (every measurement in the slow
  test): same patterns in the same order with bit-equal probabilities and weights.
- Decoding (marker ``gurobi``; MIPGap 0 and Threads 1 as stored): the stored shots of every case,
  both envelopes. Gurobi status OPTIMAL for every shot, the stored prediction except at recorded
  ties (``obj_flip - obj <= TIE_TOLERANCE``: both predictions are optimal) and the stored
  objective. Objectives are the exact ``c.x + w.y`` of the rounded incumbent from the same
  weights, and Gurobi with the same version, model and Threads 1 is deterministic, so they agree
  bit for bit; ``OBJ_RTOL`` (relative to ``max(1, |obj|)``) only absorbs last-bit changes of the
  weights (about 1e-16 relative each, summed over the few hundred mechanisms of an explanation)
  and is far below the smallest weight difference that changes an optimum. At a tie the other
  optimum is accepted, within ``TIE_TOLERANCE``. Shots are decoded in a spawn pool (no forked
  Gurobi state).
"""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Iterator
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
from atomloss.decoders.patterns import MeasurementPatterns
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows
from atomloss.loss.batch import ShotBatch
from atomloss.loss.model import Csr

pytestmark = pytest.mark.golden

ENVELOPES = (Envelope.PAULI, Envelope.REMOVE_GATES)
OBJ_RTOL = 1e-9
HEAVY = {"toric_midswap_mem_alt_d4_prod", "midswap_cnot_alt_d3_prod", "midswap_mem_alt_d5_prod"}
WORKERS = min(24, os.cpu_count() or 1)


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


def check_patterns(
    case: str, envelope: Envelope, pats: MeasurementPatterns, meas: list[int]
) -> None:
    want = table(case, "mle", f"patterns_{envelope.value}").by_group("prob", "weight")
    for m in meas:
        sl = pats.patterns(m)
        got = list(
            zip(
                pats.keys(m),
                zip(pats.prob[sl].tolist(), pats.weight[sl].tolist(), strict=True),
                strict=True,
            )
        )
        assert got == want[m], m


@pytest.mark.parametrize("case", CASES)
def test_patterns_pauli(case: str) -> None:
    p = problem(case, "mle")
    pats = MeasurementPatterns.build(p, Envelope.PAULI)
    check_patterns(case, Envelope.PAULI, pats, list(range(p.num_measurements)))
    counts = pats.counts()
    sizes, freq = np.unique(counts[counts > 0], return_counts=True)
    histogram = dict(zip(map(str, sizes.tolist()), freq.tolist(), strict=True))
    assert histogram == meta(case)["stats"]["mle"]["patterns_per_measurement"]["pauli"]


@pytest.mark.parametrize("case", CASES)
def test_patterns_remove_gates_subset(case: str) -> None:
    """Remove-gates patterns of the recommended measurements (rows of their events only)."""
    p = problem(case, "mle")
    meas = table_subset(case, "mle/patterns_remove_gates.npz")
    if meas is None:
        meas = list(range(p.num_measurements))
    m2l = p.model.measurement_to_loss
    events = np.concatenate([m2l.row(m) for m in meas]).astype(np.int64)
    rows = EventRows.build(p, Envelope.REMOVE_GATES, events=events)
    chosen = set(meas)
    sub = Csr.from_lists([m2l.row(m).tolist() if m in chosen else [] for m in range(m2l.num_rows)])
    pats = MeasurementPatterns.from_rows(rows, sub, p.model.loss_prob)
    check_patterns(case, Envelope.REMOVE_GATES, pats, meas)


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_patterns_remove_gates_all(case: str, spawn_pool: Any) -> None:
    p = problem(case, "mle")
    pats = MeasurementPatterns.build(p, Envelope.REMOVE_GATES, map_fn=spawn_pool.imap)
    check_patterns(case, Envelope.REMOVE_GATES, pats, list(range(p.num_measurements)))


# --- decoding ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def spawn_pool() -> Iterator[Any]:
    """Worker processes started fresh (no state forked from a process holding a Gurobi Env)."""
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        yield pool


def _decode_chunk(task: tuple[Any, ShotBatch, np.ndarray]) -> tuple[np.ndarray, ...]:
    prepared, batch, shots = task
    result = prepared.open().decode(batch, shots)
    return result.pred, result.status, result.objective


def decode_all(pool: Any, prepared: Any, batch: ShotBatch, shots: np.ndarray) -> list[np.ndarray]:
    chunks = np.array_split(shots, 4 * WORKERS)
    parts = pool.map(_decode_chunk, [(prepared, batch, c) for c in chunks if len(c)], chunksize=1)
    return [np.concatenate(arrays) for arrays in zip(*parts, strict=True)]


@pytest.mark.gurobi
@pytest.mark.parametrize("envelope", ENVELOPES)
@pytest.mark.parametrize(
    "case", [pytest.param(c, marks=pytest.mark.slow) if c in HEAVY else c for c in CASES]
)
def test_decode(case: str, envelope: Envelope, gurobi_env: Any, spawn_pool: Any) -> None:
    del gurobi_env  # skip without a license; the workers create their own Envs
    label = f"envelope_mle_{envelope.value}"
    cfg = decoder_config(case, label)
    assert getattr(cfg, "mip_gap", None) == 0.0
    out = outputs(case)
    obj, flip = out[f"obj__{label}"], out[f"obj_flip__{label}"]
    want = out[f"pred__{label}"].astype(np.bool_)
    tie = flip - obj <= TIE_TOLERANCE
    assert np.all(out[f"grb_status__{label}"] == GRB_OPTIMAL)

    p = problem(case, "mle")
    prepared = prepare_decoder(p, cfg)
    batch, shots = case_batch(case), decoder_shots(case)
    pred, status, objective = decode_all(spawn_pool, prepared, batch, shots)
    no_candidate = shot_inputs(p.view, batch, shots).no_candidate
    np.testing.assert_array_equal(
        status, np.where(no_candidate, Status.FLAG_NO_CANDIDATE, Status.OK)
    )
    assert np.all((pred == want) | tie), np.flatnonzero((pred != want) & ~tie)
    tolerance = np.where(tie, TIE_TOLERANCE, OBJ_RTOL * np.maximum(1.0, np.abs(obj)))
    off = np.abs(objective - obj) > tolerance
    assert not off.any(), np.flatnonzero(off)
    errors = int(np.sum(pred != out["obs"][:, p.obs_index].astype(np.bool_)))
    stored_errors = meta(case)["stats"]["outputs"]["decoders"][label]["errors"]
    assert abs(errors - stored_errors) <= int(np.sum(pred != want))
