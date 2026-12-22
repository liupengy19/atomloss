"""Compare the optional PyMatching wheel against freshly constructed graphs."""

from itertools import product

import numpy as np
import pymatching as pm
import pytest
import stim

pytestmark = pytest.mark.skipif(
    pm.__version__ != "2.4.0+atomloss.1", reason="requires tools/build_pymatching.py"
)
SHOTS = np.array(list(product((0, 1), repeat=3)), dtype=np.uint8)
EDGES = ((0, 1), (0, None), (2, 1), (2, None), (0, 2), (1, 1))
ONES = np.ones(len(EDGES))
ZERO = np.zeros(len(EDGES), dtype=np.uint64)


def graph(weights: np.ndarray, flips: np.ndarray) -> pm.Matching:
    m = pm.Matching()
    m.ensure_num_fault_ids(1)
    for (u, v), w, flip in zip(EDGES, weights, flips, strict=True):
        ids = {0} if flip else set()
        if v is None:
            m.add_boundary_edge(u, weight=w, fault_ids=ids, error_probability=0.1)
        else:
            m.add_edge(u, v, weight=w, fault_ids=ids, error_probability=0.1)
    return m


def update(m: pm.Matching, weights: np.ndarray, flips: np.ndarray) -> None:
    m.set_edge_weights(weights, flips)  # pyright: ignore[reportAttributeAccessIssue]


def compare(actual: pm.Matching, fresh: pm.Matching) -> None:
    assert actual.edges() == fresh.edges()
    assert actual.get_edge_data(1, 0) == fresh.get_edge_data(1, 0)
    assert actual.get_boundary_edge_data(2) == fresh.get_boundary_edge_data(2)
    pred, weights = actual.decode_batch(SHOTS, return_weights=True)
    expected, expected_weights = fresh.decode_batch(SHOTS, return_weights=True)
    np.testing.assert_array_equal(pred, expected)
    np.testing.assert_array_equal(weights, expected_weights)


def test_signed_weights_rounding_ties_and_self_loops() -> None:
    rng = np.random.default_rng(202612)
    m = graph(ONES, ZERO)
    changes = [
        np.zeros(len(EDGES)),
        ONES,
        np.array([1, -2, -1, 0, 4, -5]),
        np.array([1e-15, -1e-15, 1 / 3, 0.25, 10.61, -1.1]),
        np.array([0.5, -0.5, 1.5, -1.5, 2**24 - 1, 0]),
        *(rng.normal(size=len(EDGES)) for _ in range(128)),
        ONES,
    ]
    for w in changes:
        flips = rng.integers(0, 2, size=2 * len(w), dtype=np.uint64)[::2]
        update(m, w[::-1], flips)
        compare(m, graph(w[::-1], flips))


def test_search_and_topology_changes_do_not_reuse_stale_adjacency() -> None:
    m = graph(ONES, ZERO)
    m.decode(SHOTS[1])
    for i in range(5):
        w = np.roll(np.arange(1, 7), i)
        flips = w % 2
        update(m, w, flips)
        fresh = graph(w, flips)
        compare(m, fresh)
        if i % 2:
            for shot in SHOTS:
                np.testing.assert_array_equal(
                    m.decode_to_edges_array(shot), fresh.decode_to_edges_array(shot)
                )

    # A new boundary edge moves an existing neighbor from slot 0 to slot 1.
    m.add_boundary_edge(1, weight=0.5)
    m.decode(SHOTS[2])
    for extra in [0.25, 2.5]:
        update(m, np.append(ONES, extra), np.append(ZERO, np.uint64(1)))
        fresh = graph(ONES, ZERO)
        fresh.add_boundary_edge(1, weight=extra, fault_ids=0)
        compare(m, fresh)


def test_parallel_edges_to_explicit_boundary() -> None:
    m = graph(ONES, ZERO)
    m.add_edge(0, 3, weight=2.0)
    m.set_boundary_nodes({3})
    m.decode(SHOTS[1])
    for extra in [0.25, 2.5, -1.0]:
        update(m, np.append(ONES, extra), np.append(ZERO, np.uint64(1)))
        fresh = graph(ONES, ZERO)
        fresh.add_edge(0, 3, weight=extra, fault_ids=0)
        fresh.set_boundary_nodes({3})
        compare(m, fresh)


@pytest.mark.parametrize(
    ("weights", "flips"),
    [
        (ONES[:-1], ZERO),
        (ONES, ZERO[:-1]),
        (ONES[:, None], ZERO),
        (ONES, ZERO[:, None]),
        (ONES * 2, ZERO + 2),
        (ONES, -ONES.astype(int)),
        (ONES, ONES / 2),
        (ONES.astype(complex), ZERO),
        (ONES * 2**24, ZERO),
        (ONES * 1e-313, ZERO),
        (np.append(ONES[:-1] * 2, np.nan), ZERO),
        (np.append(ONES[:-1] * 2, np.inf), ZERO),
    ],
)
def test_invalid_update_leaves_graph_unchanged(weights: np.ndarray, flips: np.ndarray) -> None:
    m = graph(ONES, ZERO)
    m.decode(SHOTS[1])
    update(m, -ONES, ZERO + 1)
    with pytest.raises((ValueError, TypeError)):
        update(m, weights, flips)
    compare(m, graph(-ONES, ZERO + 1))


def test_reject_multiple_observables_and_correlated_edges() -> None:
    multiple = graph(ONES, ZERO)
    multiple.ensure_num_fault_ids(2)
    with pytest.raises(ValueError, match="one observable"):
        update(multiple, ONES, ZERO)

    dem = stim.DetectorErrorModel(
        "error(0.1) D0 D1 L0 ^ D2 D3\nerror(0.05) D0 D1 L0\nerror(0.05) D2 D3"
    )
    correlated = pm.Matching.from_detector_error_model(dem, enable_correlations=True)
    original = correlated.edges()
    with pytest.raises(ValueError, match="correlated"):
        update(correlated, ONES[:2], ZERO[:2])
    assert correlated.edges() == original
