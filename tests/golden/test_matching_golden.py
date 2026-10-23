"""Marginal- and Envelope-Matching against ``decoders/`` (regression fixtures).

Checked exactly on every case: the marginal edges of every measurement (``matching/marginal.npz``:
order, probabilities and weights), the Envelope-Matching edges (``envelope_pauli.npz``: order,
multiplicities, time-like classes), and the predictions on the stored shots of
``marginal_matching`` and of both Envelope-Matching weight settings.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from golden_data import (
    CASES,
    case_batch,
    decoder_config,
    decoder_shots,
    meta,
    outputs,
    problem,
    table,
)

from atomloss.config.enums import Envelope
from atomloss.decoders.dem import logit_weights
from atomloss.decoders.envelope_matching import envelope_edges
from atomloss.decoders.marginal_matching import marginal_edges
from atomloss.decoders.registry import prepare_decoder
from atomloss.decoders.rows import EventRows

pytestmark = pytest.mark.golden


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


def check_predictions(case: str, label: str) -> None:
    p = problem(case, "matching")
    session = prepare_decoder(p, decoder_config(case, label)).open()
    result = session.decode(case_batch(case), decoder_shots(case))
    out = outputs(case)
    np.testing.assert_array_equal(result.pred, out[f"pred__{label}"].astype(bool), err_msg=label)
    errors = int(np.sum(result.pred != out["obs"][:, p.obs_index]))
    assert errors == meta(case)["stats"]["outputs"]["decoders"][label]["errors"]


@pytest.mark.parametrize("case", CASES)
def test_marginal_edges(case: str) -> None:
    p = problem(case, "matching")
    edges = marginal_edges(p)
    want = table(case, "matching", "marginal").by_group("q", "weight")
    assert sorted(want) == list(range(p.num_measurements))
    for m, items in want.items():
        q = np.asarray([q for _, _, q in edges[m]], dtype=np.float64)
        got = [
            ((d, o), (qi, w))
            for (d, o, qi), w in zip(edges[m], logit_weights(q).tolist(), strict=True)
        ]
        assert got == items, m


@pytest.mark.parametrize("case", CASES)
def test_marginal_predictions(case: str) -> None:
    check_predictions(case, "marginal_matching")


@pytest.mark.parametrize("case", CASES)
def test_envelope_edges(case: str) -> None:
    """Pauli-envelope edges, multiplicities and classes per measurement."""
    p = problem(case, "matching")
    edges = envelope_edges(p, EventRows.build(p, Envelope.PAULI))
    table_ = edges.table
    want = table(case, "matching", "envelope_pauli").by_group("mult", "time_like")
    assert sorted(want) == list(range(p.num_measurements))
    for m, items in want.items():
        lo = int(table_.meas_ptr[m])
        got = [
            (key, (int(edges.mult[lo + i]), int(edges.time_like[lo + i])))
            for i, key in enumerate(table_.measurement_edges(m))
        ]
        assert got == items, m


@pytest.mark.parametrize("weights", ["default", "alt"])
@pytest.mark.parametrize("case", CASES)
def test_envelope_predictions(case: str, weights: str) -> None:
    check_predictions(case, f"envelope_matching_{weights}")
