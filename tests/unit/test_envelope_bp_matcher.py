"""atomloss.decoders.envelope_bp.matcher: the Numba kernel against the scalar and NumPy
weight rules (both edge rules, from flip probabilities and from posterior LLRs),
the persistent matching graph whose weights are set in place (PyMatching with
``Matching.set_edge_weights``) against a new graph per shot, the fallbacks to a new graph (stock
PyMatching, ``ATOMLOSS_PYMATCHING_IN_PLACE=0``, a pair without contribution, reordered edges),
and Envelope-BP sessions with and without in-place matching."""

from __future__ import annotations

import logging
import math
from functools import cache

import numpy as np
import pymatching
import pytest

from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
from atomloss.config import EnvelopeBPConfig
from atomloss.config.enums import Order, Variant
from atomloss.decoders.envelope_bp import PreparedEnvelopeBP, prepare
from atomloss.decoders.envelope_bp.matcher import (
    IN_PLACE_ENV,
    Q_CLIP,
    PairMatcher,
    ParallelMerge,
    in_place_available,
)
from atomloss.decoders.envelope_bp.xz import posterior
from atomloss.decoders.envelope_bp.zgraph import EdgeWeight, PairTable
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch

HAS_API = callable(getattr(pymatching.Matching, "set_edge_weights", None))
needs_api = pytest.mark.skipif(
    not HAS_API, reason="needs a PyMatching with Matching.set_edge_weights (patched 2.4.0)"
)


def _scalar_log(x: np.ndarray) -> np.ndarray:
    return np.array([math.log(v) for v in x])


def _scalar_exp(x: np.ndarray) -> np.ndarray:
    return np.array([math.exp(v) for v in x])


def _weight_rule(
    pairs: PairTable,
    keys: np.ndarray,
    values: np.ndarray,
    edge_weight: EdgeWeight,
    merge: ParallelMerge,
    from_marg: bool,
    *,
    scalar: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Group contributions with bincount independently of the compiled kernel."""
    log = _scalar_log if scalar else np.log
    exp = _scalar_exp if scalar else np.exp
    q = values
    if from_marg:
        q = 1.0 / (1.0 + exp(np.clip(values, -50.0, 50.0))) if scalar else posterior(values)
    q = np.clip(q, Q_CLIP, 1.0 - Q_CLIP)
    k = pairs.num_keys
    present = np.bincount(keys, minlength=k) > 0
    if merge == "sum":
        total = np.bincount(keys, weights=q, minlength=k)
    else:
        f = 1.0 - 2.0 * q
        log_abs = np.bincount(keys, weights=log(np.abs(f) + 1e-300), minlength=k)
        negative = np.bincount(keys, weights=(f < 0).astype(np.float64), minlength=k)
        prod = exp(log_abs) * np.where(negative % 2 == 1, -1.0, 1.0)
        total = 0.5 * (1.0 - prod)
    qq = np.clip(total, Q_CLIP, 1.0 - Q_CLIP)
    w = -log(qq) if edge_weight == "neg_log" else log((1.0 - qq) / qq)
    w = np.where(present, w, np.inf)
    k0, k1 = pairs.pair_key[:, 0], pairs.pair_key[:, 1]
    w0 = np.where(k0 >= 0, w[k0], np.inf)
    w1 = np.where(k1 >= 0, w[k1], np.inf)
    use1 = w1 < w0
    return np.where(use1, w1, w0), use1


def reference_weights(
    pairs: PairTable,
    keys: np.ndarray,
    values: np.ndarray,
    edge_weight: EdgeWeight,
    merge: ParallelMerge = "xor",
    *,
    from_marg: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return scalar reference weights for exact comparison with Numba.

    Vectorized NumPy log and exp can round differently across CPU targets.
    Subtraction in the XOR rule and the final logarithm can amplify that
    difference for rare events. Check the NumPy rule in probability space,
    keeping observables and missing edges exact for both references.
    """
    args = (pairs, keys, values, edge_weight, merge, from_marg)
    w, obs = _weight_rule(*args, scalar=True)
    vector_w, vector_obs = _weight_rule(*args, scalar=False)
    np.testing.assert_array_equal(obs, vector_obs)
    np.testing.assert_array_equal(np.isposinf(w), np.isposinf(vector_w))

    def probability(weights: np.ndarray) -> np.ndarray:
        if edge_weight == "neg_log":
            return np.exp(-weights)
        return 1.0 / (1.0 + np.exp(weights))

    np.testing.assert_allclose(
        probability(w), probability(vector_w), rtol=0, atol=8 * np.finfo(float).eps, equal_nan=False
    )
    return w, obs


def random_table(
    rng: np.random.Generator, num_detectors: int = 30, num_keys: int = 120
) -> PairTable:
    """Graph-like keys over ``num_detectors`` (boundary pairs, and pairs with both observables);
    every detector has a boundary pair, so every syndrome can be matched."""
    keys: set[tuple[tuple[int, ...], bool]] = {((d,), False) for d in range(num_detectors)}
    while len(keys) < num_keys:
        if rng.random() < 0.15:
            dets: tuple[int, ...] = (int(rng.integers(num_detectors)),)
        else:
            a, b = rng.choice(num_detectors, 2, replace=False)
            dets = (int(min(a, b)), int(max(a, b)))
        keys.add((dets, bool(rng.random() < 0.3)))
    table, _ = PairTable.build(num_detectors, sorted(keys))
    return table


def random_q(rng: np.random.Generator, n: int) -> np.ndarray:
    """Flip probabilities with the edge cases of the clip: 0, 1, 1/2, tiny and above 1/2."""
    q = rng.random(n) ** 3
    special = np.array([0.0, 1.0, 0.5, 1e-20, 1.0 - 1e-16, 0.75, Q_CLIP, 1.0 - Q_CLIP])
    pick = rng.random(n) < 0.2
    q[pick] = rng.choice(special, int(pick.sum()))
    return q


# --------------------------------------------------------------------------------------------
# The weight kernel
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("edge_weight", ["neg_log", "llr"])
@pytest.mark.parametrize("seed", range(8))
def test_kernel_weights_match_scalar_reference_exactly(edge_weight: EdgeWeight, seed: int) -> None:
    rng = np.random.default_rng(seed)
    table = random_table(rng)
    # 3 contributions per key on average; the keys of the first 3 pairs get none (infinite weight)
    absent = np.unique(table.pair_key[:3])
    allowed = np.setdiff1d(np.arange(table.num_keys), absent)
    keys = rng.choice(allowed, 3 * table.num_keys)
    q = random_q(rng, len(keys))
    w_ref, obs_ref = reference_weights(table, keys, q, edge_weight)
    w, obs = table.weights(keys, q, edge_weight)
    assert np.isinf(w).any()
    assert np.array_equal(w, w_ref)
    assert np.array_equal(obs, obs_ref)
    matcher = PairMatcher(table, edge_weight, in_place=False)
    w2, obs2, finite = matcher.weights(q, keys)
    assert not finite
    assert np.array_equal(w2, w_ref)
    assert np.array_equal(obs2.astype(bool), obs_ref)
    assert obs2.dtype == np.uint64


@pytest.mark.parametrize("edge_weight", ["neg_log", "llr"])
def test_kernel_reads_posterior_llrs(edge_weight: EdgeWeight) -> None:
    rng = np.random.default_rng(3)
    table = random_table(rng)
    num_var = 400
    var = rng.integers(0, num_var, 2 * table.num_keys)
    keys = np.concatenate([np.arange(table.num_keys), rng.integers(0, table.num_keys, len(var))])
    var = np.concatenate([rng.integers(0, num_var, table.num_keys), var])
    marg = rng.normal(0.0, 8.0, num_var)
    marg[:6] = [0.0, 60.0, -60.0, 30.0, -30.0, 1e-9]
    w_ref, obs_ref = reference_weights(table, keys, marg[var], edge_weight, from_marg=True)
    w, obs, finite = PairMatcher(table, edge_weight).weights(marg, keys, var)
    assert finite
    assert np.array_equal(w, w_ref)
    assert np.array_equal(obs.astype(bool), obs_ref)


def test_ties_keep_observable_zero() -> None:
    table, ids = PairTable.build(2, [((0, 1), False), ((0, 1), True), ((1,), True)])
    w, obs = table.weights(ids, np.array([0.1, 0.1, 0.2]), "neg_log")
    assert w[0] == pytest.approx(-np.log(0.1)) and not obs[0]
    w, obs = table.weights(ids, np.array([0.1, 0.2, 0.2]), "neg_log")
    assert w[0] == pytest.approx(-np.log(0.2)) and obs[0]
    assert obs[1]


# --------------------------------------------------------------------------------------------
# Matching graphs
# --------------------------------------------------------------------------------------------


def fresh_prediction(table: PairTable, w: np.ndarray, obs: np.ndarray, z: np.ndarray) -> int:
    pred = table.graph(w, obs).decode(z)
    return int(pred[0]) if len(pred) else 0


@needs_api
@pytest.mark.parametrize("edge_weight", ["neg_log", "llr"])
def test_in_place_graph_decodes_like_a_new_graph(edge_weight: EdgeWeight) -> None:
    rng = np.random.default_rng(11)
    table = random_table(rng, 40, 160)
    keys = np.concatenate([np.arange(table.num_keys), rng.integers(0, table.num_keys, 200)])
    matcher = PairMatcher(table, edge_weight, in_place=True)
    assert matcher.in_place
    disagree = 0
    for _ in range(60):
        # q above 1/2 makes negative llr weights; pairs flip their kept observable
        q = rng.random(len(keys)) * (0.9 if edge_weight == "llr" else 0.5)
        z = (rng.random(table.H.shape[0]) < 0.3).astype(np.uint8)
        flip, unmatched = matcher.decode(q, keys, z)
        assert not unmatched
        w, obs, _ = matcher.weights(q, keys)
        disagree += flip != fresh_prediction(table, w, obs, z)
    assert disagree == 0
    assert matcher.graphs_built == 1  # one persistent graph, weights set in place afterwards


def test_stock_path_builds_a_graph_per_shot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(IN_PLACE_ENV, "0")
    assert not in_place_available()
    rng = np.random.default_rng(5)
    table = random_table(rng)
    keys = np.arange(table.num_keys)
    matcher = PairMatcher(table, "neg_log")
    assert not matcher.in_place
    for _ in range(5):
        q = rng.random(len(keys)) * 0.5
        z = (rng.random(table.H.shape[0]) < 0.3).astype(np.uint8)
        w, obs, _ = matcher.weights(q, keys)
        expected = fresh_prediction(table, w.copy(), obs.copy(), z)
        assert matcher.decode(q, keys, z) == (bool(expected), False)
    assert matcher.graphs_built == 5
    monkeypatch.setenv(IN_PLACE_ENV, "1")
    assert in_place_available() == HAS_API


@needs_api
def test_a_pair_without_contribution_gets_a_new_graph() -> None:
    rng = np.random.default_rng(6)
    table = random_table(rng)
    matcher = PairMatcher(table, "neg_log", in_place=True)
    full = np.arange(table.num_keys)
    z = np.zeros(table.H.shape[0], dtype=np.uint8)
    z[:2] = 1
    matcher.decode(np.full(len(full), 0.1), full, z)
    assert matcher.graphs_built == 1
    part = np.setdiff1d(full, table.pair_key[-1])  # the last pair loses its keys
    q = np.full(len(part), 0.1)
    w, obs, finite = matcher.weights(q, part)
    assert not finite
    expected = fresh_prediction(table, w.copy(), obs.copy(), z)
    assert matcher.decode(q, part, z) == (bool(expected), False)
    assert matcher.graphs_built == 2  # the persistent graph is kept for the next shot
    matcher.decode(np.full(len(full), 0.2), full, z)
    assert matcher.graphs_built == 2


@needs_api
def test_reordered_edges_disable_in_place(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    rng = np.random.default_rng(8)
    table = random_table(rng)
    keys = np.arange(table.num_keys)
    real = pymatching.Matching.edges
    monkeypatch.setattr(pymatching.Matching, "edges", lambda self: real(self)[::-1])
    matcher = PairMatcher(table, "neg_log", in_place=True)
    z = (rng.random(table.H.shape[0]) < 0.3).astype(np.uint8)
    q = rng.random(len(keys)) * 0.5
    with caplog.at_level(logging.WARNING):
        flip, _ = matcher.decode(q, keys, z)
    assert "reordered" in caplog.text
    assert not matcher.in_place
    w, obs, _ = matcher.weights(q, keys)
    assert flip == bool(fresh_prediction(table, w, obs, z))


# --------------------------------------------------------------------------------------------
# Sessions
# --------------------------------------------------------------------------------------------

P = 0.0131
NOISE = NoiseRates(
    reset=0.2 * P,
    gate1=0.2 * P,
    gate2=0.2 * P,
    measure=0.2 * P,
    idle_pauli=0.2 * P,
    loss=0.4 * P,
    idle_loss=0.4 * P,
    herald_flip=0.4 * P,
)
SPEC = CircuitSpec(
    variant=Variant.MIDSWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
)


@cache
def prepared(edge_weight: EdgeWeight) -> tuple[PreparedEnvelopeBP, ShotBatch]:
    bundle = build_circuit(SPEC, 3, NOISE)
    cfg = EnvelopeBPConfig(edge_weight=edge_weight)
    prep = prepare(LossProblem.build(bundle, cfg.detectors, ""), cfg)
    batch = LossSampler(bundle.circuit, NOISE.herald_flip).sample(200, 2, 5)
    return prep, batch


@pytest.mark.parametrize("edge_weight", ["neg_log", "llr"])
def test_sessions_agree_with_and_without_in_place(
    edge_weight: EdgeWeight, monkeypatch: pytest.MonkeyPatch
) -> None:
    prep, batch = prepared(edge_weight)
    session = prep.open()
    assert session.matcher is not None
    assert session.matcher.in_place == HAS_API
    fast = session.decode(batch)
    if HAS_API:
        assert session.matcher.graphs_built == 1
    monkeypatch.setenv(IN_PLACE_ENV, "0")
    stock_session = prep.open()
    assert stock_session.matcher is not None and not stock_session.matcher.in_place
    stock = stock_session.decode(batch)
    assert stock_session.matcher.graphs_built > 0
    assert np.array_equal(fast.pred, stock.pred)
    assert np.array_equal(fast.status, stock.status)
