"""Integrity of ``decoders/`` in the regression fixtures (written by ``tools/make_fixtures.py``).

These tests check the files themselves (layouts, value ranges and their consistency with each other
and with ``circuits/``, ``loss/`` and ``shots/``), not atomloss behaviour; the manifest and file
hashes are checked by ``test_fixture_integrity``. Several checks recompute a table from another
with plain formulas (MLE patterns from the envelope rows, Average-MLE measurement DEMs from the
per-event DEMs), which documents the formats. They skip when the fixtures are absent.
"""

from __future__ import annotations

import gzip
import math
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import stim
from golden_data import (
    CASES,
    DECODERS,
    GOLDEN,
    GRB_OPTIMAL,
    MILP_LABELS,
    PROBLEMS,
    TIE_TOLERANCE,
    Key,
    case_batch,
    decoder_config,
    decoder_shots,
    meta,
    outputs,
    table,
)

from atomloss.config.enums import DecoderType, Envelope

pytestmark = pytest.mark.golden

TABLES = {
    "mle": (
        "pauli_dem",
        "rows_pauli",
        "rows_remove_gates",
        "patterns_pauli",
        "patterns_remove_gates",
        "average_mle_dem",
    ),
    "matching": ("base", "rows_pauli", "rows_remove_gates", "marginal", "envelope_pauli"),
}
EVENT_TABLES = {"rows_pauli", "rows_remove_gates"}
SINGLE_TABLES = {"pauli_dem", "base"}
VALUE_COLUMNS = {
    "pauli_dem": {"p", "weight"},
    "rows_pauli": {"p"},
    "rows_remove_gates": {"p"},
    "patterns_pauli": {"prob", "weight"},
    "patterns_remove_gates": {"prob", "weight"},
    "average_mle_dem": {"p"},
    "base": {"weight", "p"},
    "marginal": {"q", "weight"},
    "envelope_pauli": {"mult", "time_like"},
}
LAYOUT = {"group", "group_ptr", "item_ptr", "dets", "obs"}
LABELS = {
    "naive_matching",
    "marginal_matching",
    "envelope_matching_default",
    "envelope_matching_alt",
    *MILP_LABELS,
}


@pytest.fixture(autouse=True)
def _need_fixtures(golden_dir: Path) -> None:
    del golden_dir


@cache
def load_circuit(name: str) -> stim.Circuit:
    return stim.Circuit(
        gzip.decompress((GOLDEN / "circuits" / f"{name}.stim.gz").read_bytes()).decode()
    )


@cache
def load_loss(name: str) -> dict[str, np.ndarray]:
    with np.load(GOLDEN / "loss" / f"{name}.npz") as data:
        return {k: data[k] for k in data.files}


def csr_rows(ptr: np.ndarray, idx: np.ndarray) -> list[list[int]]:
    return [idx[ptr[i] : ptr[i + 1]].tolist() for i in range(len(ptr) - 1)]


def measurement_to_loss(name: str) -> list[list[int]]:
    loss = load_loss(name)
    return csr_rows(loss["measurement_to_loss_indptr"], loss["measurement_to_loss_indices"])


def enumerate_patterns(rows: list[list[Key]], probs: list[float]) -> dict[Key, float]:
    """Every XOR combination of each event's rows, with probability ``p_e * 0.5**rows``, added
    up per (detectors, observable) in first-appearance order."""
    patterns: dict[Key, float] = {}
    for event_rows, p in zip(rows, probs, strict=True):
        n = len(event_rows)
        combo_prob = p * (0.5**n)
        for combo in range(1 << n):
            dets: set[int] = set()
            obs = False
            for r in range(n):
                if combo & (1 << r):
                    dets ^= set(event_rows[r][0])
                    obs ^= event_rows[r][1]
            key = (tuple(sorted(dets)), obs)
            patterns[key] = patterns.get(key, 0.0) + combo_prob
    return patterns


def average_dem(rows: list[list[tuple[Key, float]]], probs: list[float]) -> dict[Key, float]:
    """Rows scaled by ``p_e / sum p``, equal mechanisms combined in event order with
    ``p1 + p2 - 2 p1 p2``, first-appearance order."""
    total = sum(probs)
    acc: dict[Key, float] = {}
    for event_rows, p in zip(rows, probs, strict=True):
        for key, q in event_rows:
            scaled = q * (p / total)
            prev = acc.get(key)
            acc[key] = scaled if prev is None else prev + scaled - 2 * prev * scaled
    return acc


# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("case", CASES)
def test_case_files(case: str) -> None:
    expected = {"meta.json", "outputs.npz"} | {
        f"{problem}/{name}.npz" for problem, names in TABLES.items() for name in names
    }
    case_dir = DECODERS / case
    on_disk = {p.relative_to(case_dir).as_posix() for p in case_dir.rglob("*") if p.is_file()}
    assert on_disk == expected
    assert set(meta(case)["tables"]) == expected - {"meta.json", "outputs.npz"}
    assert set(meta(case)) == {"circuit", "d", "shots", "problems", "decoders", "tables", "stats"}


@pytest.mark.parametrize("case", CASES)
def test_problems(case: str) -> None:
    m = meta(case)
    circuit = load_circuit(m["circuit"])
    loss = load_loss(m["circuit"])
    detector_tags = [
        set(inst.tag.split(",")) if inst.tag else set()
        for inst in circuit
        if inst.name == "DETECTOR"
    ]
    observables = [
        (int(inst.gate_args_copy()[0]), inst.tag)
        for inst in circuit
        if isinstance(inst, stim.CircuitInstruction) and inst.name == "OBSERVABLE_INCLUDE"
    ]
    assert set(m["problems"]) == set(PROBLEMS)
    for problem in m["problems"].values():
        wanted = set(problem["detectors"])
        columns = [i for i, tags in enumerate(detector_tags) if not wanted or tags & wanted]
        assert problem["det_columns"] == columns
        assert problem["num_detectors"] == len(columns)
        assert problem["num_unfiltered_detectors"] == circuit.num_detectors
        if problem["observable"]:
            assert problem["obs_index"] == next(
                i for i, tag in observables if tag == problem["observable"]
            )
        else:
            assert len(observables) == 1 and problem["obs_index"] == observables[0][0]
        assert problem["num_loss"] == loss["loss_prob"].size
        assert problem["num_measurements"] == int(loss["num_measurements"])


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(
    ("problem", "name"), [(p, n) for p, names in TABLES.items() for n in names]
)
def test_table_layout(case: str, problem: str, name: str) -> None:
    info = meta(case)["problems"][problem]
    t = table(case, problem, name)
    columns = VALUE_COLUMNS[name]
    scalars = {"avg_weight"} if name == "base" else set()
    assert set(t.arrays) == LAYOUT | columns | scalars
    group, group_ptr, item_ptr = t["group"], t["group_ptr"], t["item_ptr"]
    assert group.dtype == group_ptr.dtype == item_ptr.dtype == np.int64
    assert t["dets"].dtype == np.int32 and t["obs"].dtype == np.uint8
    n_items = t.num_items
    assert group_ptr[0] == 0 and group_ptr[-1] == n_items and np.all(np.diff(group_ptr) >= 0)
    assert item_ptr[0] == 0 and item_ptr[-1] == t["dets"].size
    assert np.all(np.diff(item_ptr) >= 0) and len(item_ptr) == n_items + 1
    assert set(np.unique(t["obs"]).tolist()) <= {0, 1}
    for column in columns:
        assert t[column].shape == (n_items,), column
    if t["dets"].size:
        assert t["dets"].min() >= 0 and t["dets"].max() < info["num_detectors"]
    for i in range(n_items):
        dets = t.item_dets(i)
        assert list(dets) == sorted(set(dets))
    if name in SINGLE_TABLES:
        expected = [0]
    elif name in EVENT_TABLES:  # reachable events: those some measurement lists
        expected = sorted(set(load_loss(meta(case)["circuit"])["measurement_to_loss_indices"]))
    else:
        expected = list(range(info["num_measurements"]))
    assert group.tolist() == expected
    for _, items in t.groups():  # keys are unique within a group
        keys = t.keys(items)
        assert len(set(keys)) == len(keys)
    subset = meta(case)["tables"][f"{problem}/{name}.npz"]
    assert subset["groups"] == len(expected) and subset["items"] == n_items
    if subset["test_subset"] is not None:
        assert set(subset["test_subset"]) <= set(expected)
        assert subset["test_subset"] == sorted(subset["test_subset"])


@pytest.mark.parametrize("case", CASES)
def test_rows(case: str) -> None:
    stats = meta(case)["stats"]
    for problem in PROBLEMS:
        for envelope in Envelope:
            t = table(case, problem, f"rows_{envelope.value}")
            np.testing.assert_array_equal(t["p"], 0.5)  # Pauli-free circuits: gauge rows
            sizes = np.diff(t["group_ptr"])
            hist = {
                str(k): int(v) for k, v in zip(*np.unique(sizes, return_counts=True), strict=True)
            }
            assert hist == stats[problem]["rows_per_event"][envelope.value]
            assert stats[problem]["unreachable_events"][envelope.value] == (
                meta(case)["problems"][problem]["num_loss"] - len(sizes)
            )


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("envelope", [e.value for e in Envelope])
def test_patterns_match_rows(case: str, envelope: str) -> None:
    rows = table(case, "mle", f"rows_{envelope}").by_group("p")
    patterns = table(case, "mle", f"patterns_{envelope}").by_group("prob", "weight")
    name = meta(case)["circuit"]
    loss_prob = load_loss(name)["loss_prob"]
    for m, events in enumerate(measurement_to_loss(name)):
        if not events:
            assert not patterns[m]
            continue
        expected = enumerate_patterns(
            [[key for key, _ in rows[e]] for e in events], [float(loss_prob[e]) for e in events]
        )
        got = patterns[m]
        assert [key for key, _ in got] == list(expected), m  # first-appearance order
        probs = [p for _, (p, _) in got]
        np.testing.assert_allclose(probs, list(expected.values()), rtol=1e-15)
        assert ((), False) in expected  # the empty pattern is always present
        total = math.fsum(probs)
        w = np.array([w for _, (_, w) in got])
        np.testing.assert_allclose(w, [-math.log(p / total) for p in probs], atol=1e-12)
        assert math.isclose(float(np.exp(-w).sum()), 1.0, rel_tol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_average_mle_dem_matches_rows(case: str) -> None:
    rows = table(case, "mle", "rows_remove_gates").by_group("p")
    dems = table(case, "mle", "average_mle_dem").by_group("p")
    name = meta(case)["circuit"]
    loss_prob = load_loss(name)["loss_prob"]
    for m, events in enumerate(measurement_to_loss(name)):
        expected = average_dem(
            [[(key, p) for key, (p,) in rows[e]] for e in events],
            [float(loss_prob[e]) for e in events],
        )
        assert [k for k, _ in dems[m]] == list(expected), m
        np.testing.assert_allclose([p for _, (p,) in dems[m]], list(expected.values()), rtol=1e-14)
        assert all(0.0 < p <= 0.5 for _, (p,) in dems[m])


@pytest.mark.parametrize("case", CASES)
def test_pauli_dem(case: str) -> None:
    t = table(case, "mle", "pauli_dem")
    p = t["p"]
    assert np.all((p > 0) & (p < 0.5))
    np.testing.assert_allclose(t["weight"], np.log((1 - p) / p), rtol=1e-12)
    assert meta(case)["stats"]["mle"]["pauli_dem_errors"] == t.num_items


@pytest.mark.parametrize("case", CASES)
def test_base_and_marginal(case: str) -> None:
    stats = meta(case)["stats"]["matching"]
    base = table(case, "matching", "base")
    np.testing.assert_allclose(base["weight"], np.log((1 - base["p"]) / base["p"]), rtol=1e-12)
    avg = math.fsum(base["weight"].tolist()) / base.num_items
    assert float(base["avg_weight"]) == avg == stats["avg_weight"]
    assert all(1 <= len(base.item_dets(i)) <= 2 for i in range(base.num_items))
    assert stats["base_edges"] == base.num_items
    marginal = table(case, "matching", "marginal")
    q = marginal["q"]
    assert np.all((q > 0) & (q <= 0.5))
    # weight = ln((1 - q) / q): zero (stored as -0.0) where the atom is surely lost
    np.testing.assert_allclose(marginal["weight"], -np.log(q / (1 - q)), rtol=1e-12, atol=1e-15)
    assert all(1 <= len(marginal.item_dets(i)) <= 2 for i in range(marginal.num_items))
    assert stats["marginal_edges"] == marginal.num_items


@pytest.mark.parametrize("case", CASES)
def test_envelope_edges(case: str) -> None:
    m = meta(case)
    t = table(case, "matching", "envelope_pauli")
    assert m["stats"]["matching"]["envelope_edges"] == t.num_items
    # time_like from the detector coordinates of the problem's circuit (ids via det_columns).
    columns = m["problems"]["matching"]["det_columns"]
    coords = load_circuit(m["circuit"]).get_detector_coordinates()
    xy = [tuple(int(c) for c in coords[columns[i]][:2]) for i in range(len(columns))]
    for i in range(t.num_items):
        dets = t.item_dets(i)
        assert 1 <= len(dets) <= 2
        assert t["time_like"][i] == (len(dets) == 2 and xy[dets[0]] == xy[dets[1]])
    assert np.all(t["mult"] >= 1)


@pytest.mark.parametrize("case", CASES)
def test_outputs(case: str) -> None:
    m = meta(case)
    out = outputs(case)
    batch, shots = case_batch(case), decoder_shots(case)
    n = len(shots)
    det, obs, herald = batch.det_bool()[:n], batch.obs_bool()[:n], batch.herald_bool()[:n]
    assert set(out) == {"obs", "herald_indptr", "herald_indices", "no_candidate"} | {
        f"pred__{label}" for label in LABELS
    } | {
        f"{key}__{label}"
        for label in MILP_LABELS
        for key in ("obj", "bound", "grb_status", "solcount", "obj_flip", "flip_grb_status")
    }
    np.testing.assert_array_equal(out["obs"], obs.astype(np.uint8))
    heralds = csr_rows(out["herald_indptr"], out["herald_indices"])
    assert heralds == [np.flatnonzero(row).tolist() for row in herald]
    m2l = measurement_to_loss(m["circuit"])
    no_candidate = [any(not m2l[k] for k in h) for h in heralds]
    np.testing.assert_array_equal(out["no_candidate"], np.asarray(no_candidate, dtype=np.uint8))
    stats = m["stats"]["outputs"]
    assert stats["shots"] == n and stats["no_candidate_shots"] == sum(no_candidate)
    assert set(stats["decoders"]) == set(m["decoders"]) == LABELS
    for label, info in m["decoders"].items():
        problem = m["problems"][info["problem"]]
        pred = out[f"pred__{label}"]
        assert pred.dtype == np.uint8 and pred.shape == (n,) and set(np.unique(pred)) <= {0, 1}
        assert stats["decoders"][label]["errors"] == int(
            np.sum(pred != obs[:, problem["obs_index"]])
        )
        trivial = ~det[:, problem["det_columns"]].any(axis=1) & ~herald.any(axis=1)
        assert not pred[trivial].any(), label  # no herald and no syndrome: predict 0
        if label not in MILP_LABELS:
            continue
        obj, bound, flip = out[f"obj__{label}"], out[f"bound__{label}"], out[f"obj_flip__{label}"]
        np.testing.assert_array_equal(out[f"grb_status__{label}"], GRB_OPTIMAL)
        np.testing.assert_array_equal(out[f"flip_grb_status__{label}"], GRB_OPTIMAL)
        assert np.all(out[f"solcount__{label}"] >= 1)
        assert np.all(np.isfinite(obj)) and np.all(obj >= 0) and np.all(obj[trivial] == 0)
        assert np.all(np.abs(bound - obj) <= 1e-6 * (1 + np.abs(obj)))
        assert np.all(np.isfinite(flip)) and np.all(flip >= obj - TIE_TOLERANCE)
        ties = int(np.sum(flip - obj <= TIE_TOLERANCE))
        assert ties == stats["decoders"][label]["ties"]


@pytest.mark.parametrize("case", CASES)
def test_decoder_configs(case: str) -> None:
    m = meta(case)
    assert set(m["decoders"]) == LABELS
    for label, info in m["decoders"].items():
        cfg = decoder_config(case, label)
        assert cfg.to_dict() == info["config"]
        assert label.startswith(cfg.type.value)
        problem = m["problems"][info["problem"]]
        assert list(cfg.detectors) == problem["detectors"]
        assert cfg.observable == problem["observable"]
        milp = cfg.type in (DecoderType.ENVELOPE_MLE, DecoderType.AVERAGE_MLE)
        assert info["problem"] == ("mle" if milp else "matching")
        if cfg.type is DecoderType.ENVELOPE_MATCHING:
            assert list(info["config"]["weights"]) == [f"d{m['d']}"]
