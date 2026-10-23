"""atomloss.sim.shots / tasks: block assembly independent of task splits, ledger records, npz."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from atomloss.results import DecoderStats, PairStats, pair_key
from atomloss.sim.shots import (
    BlockAssembly,
    LabelData,
    TaskData,
    pack_bits,
    shots_file,
    task_data_from_record,
    task_data_from_result,
    task_record,
    unpack_bits,
    write_block_shots,
)
from atomloss.sim.tasks import LabelResult, TaskResult, selection

LABELS = ("a", "b", "c")


def test_pack_roundtrip() -> None:
    rng = np.random.default_rng(0)
    for n in (1, 7, 8, 9, 100):
        bits = rng.random(n) < 0.3
        np.testing.assert_array_equal(unpack_bits(pack_bits(bits), n), bits)
        rows = rng.random((3, n)) < 0.5
        np.testing.assert_array_equal(unpack_bits(pack_bits(rows), n, 3), rows)
    with pytest.raises(ValueError):
        unpack_bits(b"\x00\x00", 7)


def test_selection_order() -> None:
    assert selection(10, 3, 0, 10) is None
    assert selection(10, 1, 2, 5) == slice(2, 5)
    np.testing.assert_array_equal(selection(10, 3, 2, 4), [2, 3, 12, 13, 22, 23])
    with pytest.raises(ValueError):
        selection(10, 1, 5, 5)
    with pytest.raises(ValueError):
        selection(10, 1, 0, 11)


def block_truth(n: int, m: int, seed: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    fail = {lab: rng.random((m, n)) < 0.2 for lab in LABELS}
    status = {
        lab: (rng.random((m, n)) < 0.1).astype(np.uint8) * rng.integers(1, 6) for lab in LABELS
    }
    return fail, status


def task(fail, status, lo: int, hi: int, labels, m: int, block: int = 0) -> TaskData:
    dec = {
        lab: LabelData(fail[lab][:, lo:hi].reshape(-1), status[lab][:, lo:hi].reshape(-1), 0.5)
        for lab in labels
    }
    return TaskData(loop=0, block=block, lo=lo, hi=hi, decoders=dec, sample_seconds=0.1)


def whole_block_stats(fail, status, m: int):
    stats = {lab: DecoderStats(m=m) for lab in LABELS}
    pairs = {pair_key(x, y): PairStats() for i, x in enumerate(LABELS) for y in LABELS[i + 1 :]}
    for lab in LABELS:
        stats[lab].add_chunk(fail[lab].sum(axis=0), status[lab].reshape(-1), 0.0)
    for i, x in enumerate(LABELS):
        for y in LABELS[i + 1 :]:
            pairs[pair_key(x, y)].add_chunk(fail[x].reshape(-1), fail[y].reshape(-1), m)
    return stats, pairs


@pytest.mark.parametrize("m", [1, 3])
def test_any_split_gives_the_whole_block_statistics(m: int) -> None:
    n = 37
    fail, status = block_truth(n, m, seed=m)
    want_stats, want_pairs = whole_block_stats(fail, status, m)
    rng = np.random.default_rng(5)
    for _ in range(5):
        tasks = []
        for lab in LABELS:  # each decoder split independently
            cuts = sorted(set(rng.integers(1, n, size=rng.integers(0, 6)).tolist()))
            edges = [0, *cuts, n]
            tasks += [task(fail, status, a, b, [lab], m) for a, b in itertools.pairwise(edges)]
        rng.shuffle(tasks)  # type: ignore[arg-type]
        block = BlockAssembly(0, 0, 0, n, m, LABELS)
        for t in tasks:
            assert not block.complete
            assert block.add(t)
            assert block.add(t) == []  # an exact duplicate is ignored
        assert block.complete
        stats = {lab: DecoderStats(m=m) for lab in LABELS}
        pairs = {key: PairStats() for key in want_pairs}
        block.accumulate(stats, pairs)
        for lab in LABELS:
            got, want = stats[lab], want_stats[lab]
            assert (got.patterns, got.errors, got.sum_sq, got.solver_timeouts) == (
                want.patterns,
                want.errors,
                want.sum_sq,
                want.solver_timeouts,
            )
            assert (got.hard_timeouts, got.flag_no_candidate) == (
                want.hard_timeouts,
                want.flag_no_candidate,
            )
        assert pairs == want_pairs


def test_assembly_rejects_bad_data() -> None:
    fail, status = block_truth(10, 1, 0)
    block = BlockAssembly(0, 0, 0, 10, 1, ("a", "b"))
    with pytest.raises(ValueError, match="not active"):
        block.add(task(fail, status, 0, 5, ["c"], 1))
    block.add(task(fail, status, 0, 5, ["a"], 1))
    with pytest.raises(ValueError, match="overlaps"):
        block.add(task(fail, status, 3, 8, ["a"], 1))
    with pytest.raises(ValueError, match="outside"):
        block.add(TaskData(loop=0, block=0, lo=8, hi=12, decoders={}))
    with pytest.raises(ValueError, match="incomplete"):
        block.accumulate({}, {})


def test_record_roundtrip() -> None:
    m, lo, hi = 2, 3, 9
    fail, status = block_truth(12, m, 1)
    data = task(fail, status, lo, hi, ["a", "b"], m, block=4)
    data.obs = np.random.default_rng(2).random((2, (hi - lo) * m)) < 0.5
    rec = task_record((5, 1), 0.01, data, worker=3)
    rec = json.loads(json.dumps(rec))  # what the ledger stores
    assert rec["t"] == "task" and rec["pt"] == [5, 1] and rec["worker"] == 3
    back = task_data_from_record(rec, m)
    assert (back.loop, back.block, back.lo, back.hi) == (0, 4, lo, hi)
    for lab in ("a", "b"):
        np.testing.assert_array_equal(back.decoders[lab].fail, data.decoders[lab].fail)
        np.testing.assert_array_equal(back.decoders[lab].status, data.decoders[lab].status)
        assert back.decoders[lab].seconds == 0.5
    assert back.obs is not None
    np.testing.assert_array_equal(back.obs, data.obs)
    assert back.sample_seconds == 0.1
    assert "obs" not in task_record((5, 1), 0.01, task(fail, status, lo, hi, ["a"], m))


def test_records_compress_failures_and_replay_old_records() -> None:
    import base64
    import zlib

    rng = np.random.default_rng(5)
    shots = 4096
    fail = rng.random(shots) < 0.01  # rare failures: zlib wins
    status = np.zeros(shots, dtype=np.uint8)
    status[[3, 70]] = (4, 5)
    data = TaskData(0, 0, 0, shots, {"a": LabelData(fail, status, 1.0)})
    rec = json.loads(json.dumps(task_record((3, 0), 0.01, data)))
    dec = rec["dec"]["a"]
    assert "fz" in dec and "fail" not in dec and dec["st"] == [[3, 4], [70, 5]]
    raw = base64.b64encode(pack_bits(fail)).decode()
    assert 3 * len(dec["fz"]) < len(raw)
    back = task_data_from_record(rec, 1).decoders["a"]
    np.testing.assert_array_equal(back.fail, fail)
    np.testing.assert_array_equal(back.status, status)
    # A record with raw (uncompressed) failure bits.
    raw_rec = {**rec, "dec": {"a": {"fail": raw, "st": [[3, 4], [70, 5]], "s": 1.0}}}
    np.testing.assert_array_equal(task_data_from_record(raw_rec, 1).decoders["a"].fail, fail)
    # Dense statuses (e.g. a pure-loss point: most shots UNMATCHED) are stored compressed too.
    dense = np.where(rng.random(shots) < 0.9, 6, 0).astype(np.uint8)
    rec = task_record((3, 0), 0.01, TaskData(0, 0, 0, shots, {"a": LabelData(fail, dense, 1.0)}))
    assert "sz" in rec["dec"]["a"] and "st" not in rec["dec"]["a"]
    np.testing.assert_array_equal(task_data_from_record(rec, 1).decoders["a"].status, dense)
    # Two random bits: the raw form is shorter and is kept.
    tiny = TaskData(0, 0, 0, 2, {"a": LabelData(np.array([1, 0], bool), np.zeros(2, np.uint8), 0)})
    assert "fail" in task_record((3, 0), 0.01, tiny)["dec"]["a"]
    bad = {**rec, "dec": {"a": {"fz": base64.b64encode(b"junk").decode(), "st": [], "s": 0.0}}}
    with pytest.raises(ValueError, match="corrupt"):
        task_data_from_record(bad, 1)
    short = zlib.compress(np.zeros(10, np.uint8).tobytes())
    bad = {**rec, "dec": {"a": {"fail": raw, "sz": base64.b64encode(short).decode(), "s": 0.0}}}
    with pytest.raises(ValueError, match="statuses"):
        task_data_from_record(bad, 1)


def test_task_data_from_result() -> None:
    fail = np.array([1, 0, 1, 1, 0, 0], dtype=np.bool_)
    status = np.array([0, 5, 0, 0, 1, 0], dtype=np.uint8)
    obs = np.array([[1, 1, 0, 0, 1, 0]], dtype=np.bool_)
    result = TaskResult(
        seq=1,
        sample_seconds=0.2,
        busy_seconds=1.0,
        decoders={"a": LabelResult(pack_bits(fail), status, 0.7)},
        obs=pack_bits(obs),
    )
    data = task_data_from_result(result, 2, 1, 4, 7, 2, 1)
    np.testing.assert_array_equal(data.decoders["a"].fail, fail)
    np.testing.assert_array_equal(data.decoders["a"].status, status)
    assert data.obs is not None
    np.testing.assert_array_equal(data.obs, obs)
    assert (data.loop, data.block, data.lo, data.hi, data.sample_seconds) == (2, 1, 4, 7, 0.2)


def test_write_block_shots(tmp_path: Path) -> None:
    m, n = 2, 5
    fail, status = block_truth(n, m, 3)
    obs = np.random.default_rng(4).random((1, m * n)) < 0.5
    block = BlockAssembly(1, 2, 10, n, m, ("a",), keep_obs=True)
    data = task(fail, status, 0, n, ["a"], m)
    data.obs = obs
    block.add(data)
    path = shots_file(tmp_path, 5, 1, 1, 2)
    assert path.name == "d5_p1_l1_b2.npz"
    write_block_shots(path, block, {"a": 0})
    z = np.load(path)
    s = m * n
    np.testing.assert_array_equal(
        np.unpackbits(z["obs"], axis=1, count=s, bitorder="little").astype(bool), obs
    )
    pred = np.unpackbits(z["pred_a"], count=s, bitorder="little").astype(bool)
    np.testing.assert_array_equal(pred ^ obs[0], fail["a"].reshape(-1))
    np.testing.assert_array_equal(z["status_a"], status["a"].reshape(-1))
    np.testing.assert_array_equal(z["pattern"], np.tile(np.arange(10, 15), m))
    assert int(z["m"]) == m and int(z["n_patterns"]) == n and int(z["obs_index_a"]) == 0
    no_obs = BlockAssembly(0, 0, 0, n, m, ("a",))
    no_obs.add(task(fail, status, 0, n, ["a"], m))
    with pytest.raises(ValueError):
        write_block_shots(tmp_path / "x.npz", no_obs, {"a": 0})
