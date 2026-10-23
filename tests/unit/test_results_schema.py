"""atomloss.results.schema: accumulation, merging, validation and dict round trips."""

from __future__ import annotations

import copy
import functools
import json
import math
from typing import Any

import numpy as np
import pytest

from atomloss.loss.batch import ShotBatch
from atomloss.results import (
    RESULT_FORMAT,
    STATUSES,
    DecoderStats,
    PairStats,
    PointResult,
    ResultFile,
    ResultFormatError,
    pair_key,
)


def random_chunk(rng: np.random.Generator, n: int, m: int) -> tuple[np.ndarray, np.ndarray, float]:
    k = rng.binomial(m, rng.choice([0.05, 0.5], size=n))
    status = rng.choice(6, size=n * m, p=[0.8, 0.05, 0.05, 0.03, 0.04, 0.03]).astype(np.uint8)
    return k, status, float(rng.integers(0, 64)) / 8  # exactly representable seconds


def test_add_chunk_counts() -> None:
    s = DecoderStats(m=2)
    k = np.array([0, 2, 1], dtype=np.int64)
    status = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
    s.add_chunk(k, status, 1.25)
    assert (s.patterns, s.shots, s.errors, s.sum_sq) == (3, 6, 3, 5)
    assert (s.solver_timeouts, s.flag_no_candidate, s.hard_timeouts) == (3, 1, 1)
    assert s.timeouts == 4
    assert s.decode_seconds == 1.25
    s.add_chunk(np.array([1], dtype=np.int64), np.array([5, 5], dtype=np.uint8), 0.5)
    assert (s.patterns, s.shots, s.errors, s.sum_sq, s.hard_timeouts) == (4, 8, 4, 6, 3)
    assert s.decode_seconds == 1.75
    s.validate()
    assert all(
        type(getattr(s, f)) is int for f in ("patterns", "errors", "sum_sq", "hard_timeouts")
    )


def test_unmatched_counter_and_files_without_it() -> None:
    s = DecoderStats(m=1)
    s.add_chunk(np.array([0, 0, 1, 0]), np.array([6, 6, 0, 4], np.uint8), 0.0)
    assert (s.unmatched, s.flag_no_candidate, s.timeouts) == (2, 1, 0)
    assert s.merge(s).unmatched == 4
    data = s.to_dict()
    assert data["unmatched"] == 2
    assert DecoderStats.from_dict(data) == s
    del data["unmatched"]  # a file without the counter
    assert DecoderStats.from_dict(data).unmatched == 0
    with pytest.raises(ResultFormatError, match="status counters"):
        DecoderStats.from_dict({**s.to_dict(), "unmatched": 4})


def test_point_validation_is_fast_and_still_strict() -> None:
    import time

    n = 200_000
    pt = PointResult(d=3, p=0.01, p_index=0, rounds=9, loops=n, loop_shots=[7] * n)
    t0 = time.perf_counter()
    pt.validate()
    PointResult.from_dict(pt.to_dict())
    assert time.perf_counter() - t0 < 0.5  # ~10 ms (no per-entry ABC isinstance checks)
    shots: list[Any] = pt.loop_shots
    shots[5] = np.int64(3)  # numpy integers are accepted
    pt.validate()
    for bad in (True, -1, 2.0):
        shots[n - 1] = bad
        with pytest.raises(ValueError, match=rf"loop_shots\[{n - 1}\]"):
            pt.validate()


def test_add_chunk_from_shot_batch_layout() -> None:
    rng = np.random.default_rng(0)
    n, m = 13, 3
    failed = rng.random(n * m) < 0.4  # replica-major: s = j * n + i
    batch = ShotBatch(
        det=np.zeros((0, (n * m + 7) // 8), np.uint8),
        obs=np.zeros((1, (n * m + 7) // 8), np.uint8),
        herald=np.zeros((0, (n * m + 7) // 8), np.uint8),
        n_patterns=n,
        m=m,
    )
    k = batch.errors_per_pattern(failed)
    s = DecoderStats(m=m)
    s.add_chunk(k, np.zeros(n * m, np.uint8), 0.0)
    per_pattern = failed.reshape(m, n).sum(axis=0)
    assert s.errors == int(failed.sum())
    assert s.sum_sq == int((per_pattern**2).sum())


def test_add_chunk_rejects_bad_input() -> None:
    s = DecoderStats(m=2)
    ok = np.zeros(4, np.uint8)
    with pytest.raises(ValueError, match="status"):
        s.add_chunk(np.array([0, 1]), np.zeros(3, np.uint8), 0.0)
    with pytest.raises(ValueError, match=r"\[0, m=2\]"):
        s.add_chunk(np.array([0, 3]), ok, 0.0)
    with pytest.raises(ValueError, match="unknown decoder status"):
        s.add_chunk(np.array([0, 1]), np.array([0, 0, 7, 0], np.uint8), 0.0)
    with pytest.raises(ValueError, match="1-D int"):
        s.add_chunk(np.array([0.0, 1.0]), ok, 0.0)
    assert s == DecoderStats(m=2)  # nothing was accumulated
    s.add_chunk(np.zeros(0, np.int64), np.zeros(0, np.uint8), 0.5)
    assert s.patterns == 0 and s.decode_seconds == 0.5
    with pytest.raises(ValueError, match="positive int"):
        DecoderStats(m=0)


def test_merge_is_exact_and_associative() -> None:
    rng = np.random.default_rng(42)
    m = 3
    chunks = [random_chunk(rng, int(rng.integers(1, 50)), m) for _ in range(9)]
    one_shot = DecoderStats(m=m)
    one_shot.add_chunk(
        np.concatenate([c[0] for c in chunks]),
        np.concatenate([c[1] for c in chunks]),
        sum(c[2] for c in chunks),
    )
    parts = []
    for k, status, sec in chunks:
        s = DecoderStats(m=m)
        s.add_chunk(k, status, sec)
        parts.append(s)
    left = functools.reduce(DecoderStats.merge, parts)
    right = functools.reduce(lambda acc, s: s.merge(acc), reversed(parts))
    grouped = parts[0].merge(parts[1]).merge(parts[2].merge(parts[3].merge(parts[4])))
    grouped = grouped.merge(functools.reduce(DecoderStats.merge, parts[5:]))
    assert left == right == grouped == one_shot
    assert DecoderStats(m=m).merge(one_shot) == one_shot
    assert left.ler_var == one_shot.ler_var and left.ci95 == one_shot.ci95


def test_merge_requires_equal_m() -> None:
    with pytest.raises(ValueError, match="m=1 and m=3"):
        DecoderStats(m=1).merge(DecoderStats(m=3))


def test_pair_stats_accumulation() -> None:
    rng = np.random.default_rng(5)
    n, m = 40, 3
    fa = rng.random((m, n)) < 0.3
    fb = fa ^ (rng.random((m, n)) < 0.1)
    whole = PairStats()
    whole.add_chunk(fa.ravel(), fb.ravel(), m)
    ka, kb = fa.sum(axis=0), fb.sum(axis=0)
    assert whole.shots == n * m
    assert whole.a_only == int((fa & ~fb).sum()) and whole.b_only == int((fb & ~fa).sum())
    assert whole.sum_ka_kb == int((ka * kb).sum())
    first, second = PairStats(), PairStats()
    first.add_chunk(fa[:, :15].ravel(), fb[:, :15].ravel(), m)
    second.add_chunk(fa[:, 15:].ravel(), fb[:, 15:].ravel(), m)
    assert first.merge(second) == whole
    with pytest.raises(ValueError, match="multiple of m"):
        PairStats().add_chunk(np.zeros(4, bool), np.zeros(4, bool), 3)


def make_result() -> ResultFile:
    rng = np.random.default_rng(9)
    points = []
    for i, (d, p) in enumerate([(3, 0.01), (5, 0.0103111)]):
        decoders = {}
        for label in ("mle", "naive"):
            s = DecoderStats(m=2)
            k, status, sec = random_chunk(rng, 30, 2)
            s.add_chunk(k, status, sec)
            decoders[label] = s
        points.append(
            PointResult(
                d=d,
                p=p,
                p_index=i,
                rounds=3 * d,
                status="done" if i == 0 else "running",
                circuit={"sha256": "ab" * 32, "num_detectors": 24 * d},
                loops=2,
                loop_shots=[20000, 30000],
                seconds={"wall": 12.5, "sample": 1.0},
                decoders=decoders,
                paired={pair_key("mle", "naive"): PairStats(60, 3, 9, 20)},
                extra={"note": "test"},
            )
        )
    points.append(PointResult(d=7, p=0.02, p_index=0, rounds=21))  # fresh point, defaults
    return ResultFile(
        config={"schema": "atomloss/1", "sweep": {"distances": [3, 5, 7]}},
        config_hash="sha256:" + "1" * 64,
        physics_hash="sha256:" + "2" * 64,
        rng_layout=1,
        provenance={"atomloss": "0.1.0"},
        status="running",
        points=points,
    )


def test_result_round_trip_through_json() -> None:
    rf = make_result()
    data = rf.to_dict()
    assert data["format"] == RESULT_FORMAT == ResultFile.format
    text = json.dumps(data, allow_nan=False)
    back = ResultFile.from_dict(json.loads(text))
    assert back == rf
    assert back.to_dict() == data
    assert back.point(5, 1) == rf.points[1] and back.point(5, 0) is None


def test_derived_fields_are_written_and_ignored_on_load() -> None:
    rf = make_result()
    data = rf.to_dict()
    dec = data["points"][0]["decoders"]["mle"]
    s = rf.points[0].decoders["mle"]
    assert dec["ler"] == s.ler and dec["ler_se"] == s.ler_se and dec["ci95"] == list(s.ci95)
    dec.update(ler=0.123, ler_se=-1.0, ci95=[9, 9])
    assert ResultFile.from_dict(data) == rf
    empty = DecoderStats(m=4).to_dict()
    assert empty["ler"] is None and empty["ler_se"] is None and empty["ci95"] == [0.0, 1.0]
    assert DecoderStats.from_dict(empty) == DecoderStats(m=4)


def test_optional_fields_default_on_load() -> None:
    minimal: dict[str, Any] = {"d": 3, "p": 1, "p_index": 0, "rounds": 9, "status": "failed"}
    pt = PointResult.from_dict(minimal)
    assert pt == PointResult(d=3, p=1.0, p_index=0, rounds=9, status="failed")
    assert isinstance(pt.p, float)
    stats = DecoderStats.from_dict({"patterns": 2, "m": 1, "shots": 2, "errors": 1, "sum_sq": 1})
    assert stats.solver_timeouts == 0 and stats.decode_seconds == 0.0


def mutate(data: dict[str, Any], path: tuple[Any, ...], value: Any) -> dict[str, Any]:
    data = copy.deepcopy(data)
    node = data
    for key in path[:-1]:
        node = node[key]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return data


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("format",), "atomloss.result/2", r"result\.format: unsupported"),
        (("status",), "finished", r"result\.status: invalid status"),
        (("bogus",), 1, r"result: unknown keys \['bogus'\]"),
        (("config_hash",), KeyError, r"result\.config_hash: missing"),
        (("rng_layout",), True, r"result\.rng_layout: expected an integer"),
        (("points", 1, "status"), "ok", r"points\[1\]\.status: invalid"),
        (("points", 0, "loop_shots", 1), 2.5, r"points\[0\]\.loop_shots\[1\]"),
        (("points", 0, "seconds", "wall"), "1s", r"points\[0\]\.seconds\.wall"),
        (("points", 0, "decoders", "mle", "sum_sq"), 10**9, r"decoders\.mle: sum_sq="),
        (("points", 0, "decoders", "mle", "shots"), 1, r"decoders\.mle: shots=1 != patterns"),
        (("points", 0, "decoders", "mle", "m"), 0, r"decoders\.mle\.m: must be >= 1"),
        (("points", 0, "decoders", "mle", "errors"), -1, r"decoders\.mle: errors must be"),
        (("points", 0, "decoders", "mle", "typo"), 0, r"decoders\.mle: unknown keys"),
        (("points", 0, "paired", "mle|naive", "a_only"), 100, r"paired\.mle\|naive: a_only"),
        (("points", 0, "decoders", "naive"), [], r"decoders\.naive: expected an object"),
    ],
)
def test_from_dict_rejects_invalid(path: tuple[Any, ...], value: Any, match: str) -> None:
    data = mutate(make_result().to_dict(), path, value)
    with pytest.raises(ResultFormatError, match=match):
        ResultFile.from_dict(data)


def test_to_dict_rejects_invalid_status() -> None:
    rf = make_result()
    rf.points[0].status = "finished"
    with pytest.raises(ResultFormatError, match="invalid status"):
        rf.to_dict()
    assert STATUSES == ("running", "done", "max_shots", "max_time", "failed")


def test_status_codes_mirror_decoders() -> None:
    base = pytest.importorskip("atomloss.decoders.base")
    from atomloss.results import schema

    status = base.Status
    assert tuple(int(c) for c in schema._SOLVER_TIMEOUT_CODES) == (
        status.TIMEOUT_INCUMBENT,
        status.TIMEOUT_NO_INCUMBENT,
        status.WORK_LIMIT,
    )
    assert schema._FLAG_NO_CANDIDATE == status.FLAG_NO_CANDIDATE
    assert schema._HARD_TIMEOUT == status.HARD_TIMEOUT
    assert schema._UNMATCHED == status.UNMATCHED
    assert len(status) == schema._NUM_STATUS_CODES


# ---------------------------------------------------------------------------------------------
# Cross-checks between decoders, pairs and points (on load and before save)


def consistent_point(m: int = 1) -> PointResult:
    a = DecoderStats(patterns=100, m=m, shots=100 * m, errors=10, sum_sq=10 if m == 1 else 12)
    b = DecoderStats(patterns=50, m=m, shots=50 * m, errors=6, sum_sq=6 if m == 1 else 8)
    pair = PairStats(shots=50 * m, a_only=2, b_only=3, sum_ka_kb=3)
    return PointResult(
        d=3, p=0.01, p_index=0, rounds=9, decoders={"a": a, "b": b}, paired={"a|b": pair}
    )


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda pt: pt.paired.update({"a|zz": PairStats()}), r"paired\.a\|zz: key must be"),
        (lambda pt: pt.paired.update({"a|a": PairStats()}), r"paired\.a\|a: key must be"),
        (lambda pt: pt.paired.update({"ab": PairStats()}), r"paired\.ab: key must be"),
        (lambda pt: setattr(pt.paired["a|b"], "shots", 60), r"shots=60 must be .* <= the shots"),
        (lambda pt: setattr(pt.paired["a|b"], "a_only", 11), "a_only/b_only exceed"),
        (lambda pt: setattr(pt.paired["a|b"], "b_only", 7), "a_only/b_only exceed"),
        (lambda pt: setattr(pt.paired["a|b"], "sum_ka_kb", 7), "sum_ka_kb=7 is inconsistent"),
        (
            lambda pt: setattr(pt.paired["a|b"], "sum_ka_kb", 5),
            "sum_ka_kb=5",
        ),  # b_only + both > E_B
        (lambda pt: setattr(pt.decoders["b"], "errors", 7), r"decoders\.b: sum_sq="),
        (lambda pt: setattr(pt, "d", 0), "d must be an int >= 1"),
        (lambda pt: setattr(pt, "rounds", 0), "rounds must be"),
        (lambda pt: setattr(pt, "loops", -1), "loops must be"),
        (lambda pt: setattr(pt, "p", 0.0), r"p must be a number in \(0, 1\]"),
        (lambda pt: setattr(pt, "loop_shots", [100, -1]), r"loop_shots\[1\]"),
    ],
)
def test_point_validation(mutation: Any, match: str) -> None:
    pt = consistent_point()
    pt.validate()
    mutation(pt)
    with pytest.raises(ValueError, match=match):
        pt.validate()
    with pytest.raises(ResultFormatError, match=match):
        PointResult.from_dict(pt.to_dict())


def test_pair_validation_with_m() -> None:
    pt = consistent_point(m=2)
    pt.validate()
    pt.paired["a|b"].shots = 99  # not a whole number of patterns
    with pytest.raises(ValueError, match="multiple of m=2"):
        pt.validate()
    pt = consistent_point(m=2)
    pt.decoders["b"] = DecoderStats(patterns=50, m=1, shots=50, errors=6, sum_sq=6)
    with pytest.raises(ValueError, match=r"disagree on m .*\[1, 2\]"):
        pt.validate()


def test_duplicate_points_rejected(tmp_path: Any) -> None:
    rf = make_result()
    rf.points.append(copy.deepcopy(rf.points[0]))
    with pytest.raises(ResultFormatError, match=r"points\[3\]: duplicate point d=3, p_index=0"):
        ResultFile.from_dict(rf.to_dict())
    path = tmp_path / "r.json"
    with pytest.raises(ValueError, match="duplicate point"):
        rf.save(path)  # validated before anything is written
    assert not path.exists()


def test_add_chunk_rejects_bad_seconds_and_m() -> None:
    s = DecoderStats(m=1)
    for seconds in (math.nan, -1.0, math.inf):
        with pytest.raises(ValueError, match="seconds"):
            s.add_chunk(np.array([0, 1]), np.zeros(2, np.uint8), seconds)
    assert s == DecoderStats(m=1)
    with pytest.raises(ValueError, match="positive int"):
        PairStats().add_chunk(np.zeros(4, bool), np.zeros(4, bool), 0)
