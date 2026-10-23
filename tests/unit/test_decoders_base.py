"""atomloss.decoders.base: status codes, shot selections and the shared shot-input helper."""

from __future__ import annotations

import numpy as np
import pytest

from atomloss.decoders.base import (
    DecodeResult,
    ProblemView,
    Status,
    selection_indices,
    shot_inputs,
    take_shot_bits,
)
from atomloss.loss.batch import ShotBatch
from atomloss.results import schema


def pack(bits: np.ndarray) -> np.ndarray:
    """bool [S, rows] -> shot-packed uint8 [rows, ceil(S/8)]."""
    return np.packbits(np.asarray(bits, dtype=np.uint8).T, axis=1, bitorder="little")


def make_batch(rng: np.random.Generator, shots: int, dets: int, meas: int, obs: int = 2):
    det = rng.random((shots, dets)) < 0.2
    ob = rng.random((shots, obs)) < 0.5
    her = rng.random((shots, meas)) < 0.15
    batch = ShotBatch(det=pack(det), obs=pack(ob), herald=pack(her), n_patterns=shots, m=1)
    return batch, det, ob, her


def test_status_codes_mirror_results_schema() -> None:
    assert [int(s) for s in Status] == list(range(schema._NUM_STATUS_CODES))
    assert set(schema._SOLVER_TIMEOUT_CODES) == {
        Status.TIMEOUT_INCUMBENT,
        Status.TIMEOUT_NO_INCUMBENT,
        Status.WORK_LIMIT,
    }
    assert schema._FLAG_NO_CANDIDATE == Status.FLAG_NO_CANDIDATE
    assert schema._HARD_TIMEOUT == Status.HARD_TIMEOUT


def test_decode_result_defaults() -> None:
    r = DecodeResult(np.zeros(2, bool), np.zeros(2, np.uint8), 0.5)
    assert r.objective is None


@pytest.mark.parametrize(
    ("sel", "expected"),
    [
        (None, list(range(10))),
        (slice(2, 7), [2, 3, 4, 5, 6]),
        (slice(None, None, 3), [0, 3, 6, 9]),
        (slice(8, 20), [8, 9]),
        (np.array([4, 1, 1, 9]), [4, 1, 1, 9]),
        ([0, 5], [0, 5]),
        (np.zeros(0, dtype=np.int64), []),
        ([], []),
    ],
)
def test_selection_indices(sel: object, expected: list[int]) -> None:
    idx = selection_indices(sel, 10)  # type: ignore[arg-type]
    assert idx.dtype == np.int64
    assert idx.tolist() == expected


def test_selection_indices_rejects_bad_input() -> None:
    with pytest.raises(IndexError):
        selection_indices(np.array([3, 10]), 10)
    with pytest.raises(IndexError):
        selection_indices([-1], 10)
    with pytest.raises(TypeError):
        selection_indices(np.array([True, False]), 2)
    with pytest.raises(TypeError):
        selection_indices(np.zeros((2, 2), dtype=np.int64), 10)


@pytest.mark.parametrize("shots", [1, 7, 8, 9, 64, 131])
def test_take_shot_bits(shots: int) -> None:
    rng = np.random.default_rng(shots)
    bits = rng.random((shots, 5)) < 0.5
    packed = pack(bits)
    selections = [
        np.arange(shots),
        np.arange(shots)[shots // 3 :],
        np.arange(shots)[shots // 4 : max(shots // 4 + 1, shots - 2)],
        rng.permutation(shots),
        np.sort(rng.choice(shots, size=max(1, shots // 2), replace=False)),
        np.array([shots - 1, 0, shots - 1]),
        np.zeros(0, dtype=np.int64),
    ]
    for sel in selections:
        got = take_shot_bits(packed, sel)
        assert got.dtype == np.bool_ and got.flags.c_contiguous
        np.testing.assert_array_equal(got, bits[sel])


def test_shot_inputs() -> None:
    rng = np.random.default_rng(1)
    batch, det, ob, her = make_batch(rng, shots=37, dets=12, meas=9)
    her[3] = False  # a shot without heralds ...
    det[3] = False  # ... and without detection events is trivial
    her[4] = False  # heralds only: not trivial
    det[4] = False
    her[4, 2] = True
    batch = ShotBatch(det=pack(det), obs=pack(ob), herald=pack(her), n_patterns=37, m=1)
    columns = np.array([0, 3, 4, 7, 11], dtype=np.int64)
    has_candidate = np.ones(9, dtype=np.bool_)
    has_candidate[[2, 5]] = False
    view = ProblemView(columns, 1, 12, 9, has_candidate)
    assert view.num_detectors == 5
    for sel in (None, slice(1, 30, 2), np.array([4, 3, 36, 0, 3])):
        idx = selection_indices(sel, 37)
        inputs = shot_inputs(view, batch, sel, hard_timeout=[0] if len(idx) else ())
        assert len(inputs) == len(idx)
        np.testing.assert_array_equal(inputs.shots, idx)
        np.testing.assert_array_equal(inputs.det, det[idx][:, columns])
        np.testing.assert_array_equal(inputs.obs, ob[idx, 1])
        for k, s in enumerate(idx):
            expected = np.flatnonzero(her[s])
            np.testing.assert_array_equal(inputs.heralds(k), expected)
            np.testing.assert_array_equal(
                inputs.heralds(k, candidates_only=True), expected[has_candidate[expected]]
            )
            assert inputs.no_candidate[k] == bool((~has_candidate[expected]).any())
            assert inputs.trivial[k] == (not her[s].any() and not det[s][columns].any())
        assert inputs.herald_ids.dtype == np.int32
        np.testing.assert_array_equal(inputs.hard_timeout, np.arange(len(idx)) == 0)
    full = shot_inputs(view, batch)
    assert full.trivial[3] and not full.trivial[4] and full.no_candidate[4]


def test_shot_inputs_validates_shapes() -> None:
    rng = np.random.default_rng(2)
    batch, *_ = make_batch(rng, shots=10, dets=6, meas=4)
    ok = ProblemView(np.arange(6), 0, 6, 4, np.ones(4, bool))
    with pytest.raises(ValueError, match="detectors"):
        shot_inputs(ProblemView(np.arange(6), 0, 7, 4, np.ones(4, bool)), batch)
    with pytest.raises(ValueError, match="measurements"):
        shot_inputs(ProblemView(np.arange(6), 0, 6, 5, np.ones(5, bool)), batch)
    with pytest.raises(ValueError, match="observable"):
        shot_inputs(ProblemView(np.arange(6), 2, 6, 4, np.ones(4, bool)), batch)
    with pytest.raises(IndexError):
        shot_inputs(ok, batch, slice(0, 3), hard_timeout=[3])
    assert len(shot_inputs(ok, batch, [])) == 0
