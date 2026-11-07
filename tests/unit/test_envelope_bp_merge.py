"""Envelope-BP option ``parallel_merge`` (how the posteriors of the variables that project onto one
matching edge combine): the numba sum rule against a numpy reference (bit for bit, both edge
rules, from flip probabilities and from posterior LLRs), its relation to the XOR rule, both
kernels' sessions against a per-shot readout of their BP marginals, and the config field (left
out of the normalized table at ``"xor"``, so existing hashes stay)."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest
from test_envelope_bp_matcher import random_q, random_table, reference_weights

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config import ConfigError, EnvelopeBPConfig, config_hash, load_config
from atomloss.config.enums import Order, Variant
from atomloss.decoders.base import shot_inputs
from atomloss.decoders.envelope_bp import PreparedEnvelopeBP, prepare
from atomloss.decoders.envelope_bp.matcher import Q_CLIP, PairMatcher, ParallelMerge, check_merge
from atomloss.decoders.envelope_bp.xz import posterior
from atomloss.decoders.envelope_bp.zgraph import EdgeWeight, PairTable
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch


def reference_sum_weights(
    pairs: PairTable, keys: np.ndarray, q: np.ndarray, edge_weight: EdgeWeight
) -> tuple[np.ndarray, np.ndarray]:
    """The sum rule in numpy: q of a key = the sum of its clipped contributions, clipped."""
    k = pairs.num_keys
    total = np.bincount(keys, weights=np.clip(q, Q_CLIP, 1.0 - Q_CLIP), minlength=k)
    present = np.bincount(keys, minlength=k) > 0
    qq = np.clip(total, Q_CLIP, 1.0 - Q_CLIP)
    w = -np.log(qq) if edge_weight == "neg_log" else np.log((1.0 - qq) / qq)
    w = np.where(present, w, np.inf)
    k0, k1 = pairs.pair_key[:, 0], pairs.pair_key[:, 1]
    w0 = np.where(k0 >= 0, w[k0], np.inf)
    w1 = np.where(k1 >= 0, w[k1], np.inf)
    use1 = w1 < w0
    return np.where(use1, w1, w0), use1


@pytest.mark.parametrize("edge_weight", ["neg_log", "llr"])
@pytest.mark.parametrize("seed", range(6))
def test_sum_kernel_is_bit_identical_to_the_numpy_rule(edge_weight: EdgeWeight, seed: int) -> None:
    rng = np.random.default_rng(seed)
    table = random_table(rng)
    absent = np.unique(table.pair_key[:3])
    allowed = np.setdiff1d(np.arange(table.num_keys), absent)
    keys = rng.choice(allowed, 3 * table.num_keys)
    q = random_q(rng, len(keys))
    w_ref, obs_ref = reference_sum_weights(table, keys, q, edge_weight)
    w, obs = table.weights(keys, q, edge_weight, "sum")
    assert np.isinf(w).any()
    assert np.array_equal(w, w_ref) and np.array_equal(obs, obs_ref)
    matcher = PairMatcher(table, edge_weight, in_place=False, merge="sum")
    w2, obs2, finite = matcher.weights(q, keys)
    assert not finite
    assert np.array_equal(w2, w_ref) and np.array_equal(obs2.astype(bool), obs_ref)
    # the default (and merge = "xor") is the independent rule, unchanged
    w_xor, obs_xor = reference_weights(table, keys, q, edge_weight)
    assert np.array_equal(table.weights(keys, q, edge_weight)[0], w_xor)
    assert np.array_equal(table.weights(keys, q, edge_weight, "xor")[1], obs_xor)
    assert np.array_equal(
        PairMatcher(table, edge_weight, in_place=False).weights(q, keys)[0], w_xor
    )


@pytest.mark.parametrize("edge_weight", ["neg_log", "llr"])
def test_sum_kernel_reads_posterior_llrs(edge_weight: EdgeWeight) -> None:
    rng = np.random.default_rng(3)
    table = random_table(rng)
    num_var = 400
    var = rng.integers(0, num_var, 2 * table.num_keys)
    keys = np.concatenate([np.arange(table.num_keys), rng.integers(0, table.num_keys, len(var))])
    var = np.concatenate([rng.integers(0, num_var, table.num_keys), var])
    marg = rng.normal(0.0, 8.0, num_var)
    marg[:6] = [0.0, 60.0, -60.0, 30.0, -30.0, 1e-9]
    w_ref, obs_ref = reference_sum_weights(table, keys, posterior(marg)[var], edge_weight)
    w, obs, finite = PairMatcher(table, edge_weight, merge="sum").weights(marg, keys, var)
    assert finite
    assert np.array_equal(w, w_ref) and np.array_equal(obs.astype(bool), obs_ref)


def test_sum_and_xor_rules() -> None:
    table, ids = PairTable.build(
        3, [((0, 1), False), ((0, 1), False), ((1, 2), True), ((2,), True)]
    )
    q = np.array([0.1, 0.2, 0.3, 0.6])
    w_sum, _ = table.weights(ids, q, "neg_log", "sum")
    w_xor, _ = table.weights(ids, q, "neg_log", "xor")
    assert w_sum[0] == pytest.approx(-np.log(0.3), rel=1e-12)  # 0.1 + 0.2
    assert w_xor[0] == pytest.approx(-np.log(0.1 + 0.2 - 2 * 0.1 * 0.2), rel=1e-12)
    # a key with one contribution: both rules give its own q
    assert w_sum[1:] == pytest.approx(w_xor[1:], rel=1e-12)
    assert w_sum[1:] == pytest.approx(-np.log(q[2:]), rel=1e-12)
    # a sum above 1 is clipped to 1 - Q_CLIP (weight ~0 for -ln q, very negative for the llr)
    w, _ = table.weights(ids, np.array([0.7, 0.6, 0.3, 0.6]), "neg_log", "sum")
    assert w[0] == -np.log(1.0 - Q_CLIP)
    w, _ = table.weights(ids, np.array([0.7, 0.6, 0.3, 0.6]), "llr", "sum")
    qq = 1.0 - Q_CLIP
    assert w[0] == np.log((1.0 - qq) / qq) < -30
    with pytest.raises(ValueError, match="parallel merge"):
        check_merge("product")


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
VARIANTS: dict[str, dict[str, Any]] = {
    "reference": {"iterations": 10},
    "fast_layered_av1": {
        "kernel": "fast",
        "schedule": "layered",
        "iterations": 5,
        "average_from": 1,
    },
}


@cache
def bundle() -> CircuitBundle:
    return build_circuit(SPEC, 3, NOISE)


@cache
def batch() -> ShotBatch:
    return LossSampler(bundle().circuit, NOISE.herald_flip).sample(200, 2, 5)


@cache
def prepared(variant: str, merge: ParallelMerge) -> PreparedEnvelopeBP:
    cfg = EnvelopeBPConfig(**VARIANTS[variant], parallel_merge=merge)
    return prepare(LossProblem.build(bundle(), cfg.detectors, ""), cfg)


def readout(prep: PreparedEnvelopeBP, merge: ParallelMerge) -> tuple[np.ndarray, int]:
    """Per-shot predictions from each kernel's BP marginals and ``Projection.decode`` with
    ``merge`` (a new matching graph per shot), and the number of shots whose weights differ
    between the two merge rules."""
    cfg, graph, projection = prep.config, prep.graph, prep.projection
    assert graph is not None and projection is not None
    session = prep.open()
    inputs = shot_inputs(prep.view, batch(), None)
    det = inputs.det.view(np.uint8)
    out = np.zeros(len(inputs), dtype=np.bool_)
    differ = 0
    for k in range(len(inputs)):
        det_m = np.ascontiguousarray(det[k, prep.matching_columns])
        if not det_m.any():
            continue  # quiet matching syndrome: predicts 0
        flags = inputs.heralds(k, candidates_only=True)
        if session.fast is not None:
            marg = session.fast.run(flags, det[k]).marg
        else:
            state = graph.new_state(prep.instance, flags, prep.cls_lp, prep.null_lp)
            marg = graph.run(
                state, det[k], iterations=cfg.iterations, average_from=cfg.average_from
            ).marg
        out[k], _ = projection.decode(marg, det_m, cfg.edge_weight, merge)
        q = posterior(marg)[projection.var]
        w_sum, _ = projection.pairs.weights(projection.key, q, cfg.edge_weight, "sum")
        w_xor, _ = projection.pairs.weights(projection.key, q, cfg.edge_weight, "xor")
        differ += not np.array_equal(w_sum, w_xor)
    return out, differ


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_sessions_use_the_merge_rule(variant: str) -> None:
    merges: tuple[ParallelMerge, ...] = ("xor", "sum")
    for merge in merges:
        prep = prepared(variant, merge)
        session = prep.open()
        assert session.matcher is not None and session.matcher.sum_merge == (merge == "sum")
        res = session.decode(batch())
        expected, differ = readout(prep, merge)
        assert np.array_equal(res.pred, expected), (variant, merge)
        assert differ > 0  # parallel posteriors exist on most decoded shots


# --------------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------------


def config_dict(**decoder: Any) -> dict[str, Any]:
    return {
        "schema": "atomloss/1",
        "code": {"variant": "MIDSWAP", "x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]},
        "noise": dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), 0.5)
        | {"loss": 0.25, "idle_loss": 0.25, "herald_flip": 0.25},
        "sweep": {"distances": [3], "p": [0.01]},
        "sampling": {"seed": 1},
        "decoders": {"bp": {"type": "envelope_bp", **decoder}},
    }


def test_config_field_is_left_out_at_its_default() -> None:
    assert "parallel_merge" not in EnvelopeBPConfig().to_dict()
    base = {"kernel": "fast", "schedule": "layered", "iterations": 5, "average_from": 1}
    default = load_config(config_dict(**base))
    explicit = load_config(config_dict(**base, parallel_merge="xor"))
    assert explicit == default and config_hash(explicit) == config_hash(default)
    on = load_config(config_dict(**base, parallel_merge="sum"))
    assert on.decoders["bp"].to_dict()["parallel_merge"] == "sum"
    assert config_hash(on) != config_hash(default)
    assert load_config(on.to_dict()) == on
    zonly = load_config(
        config_dict(mode="z_belief_matching", detectors=["Z_0"], parallel_merge="sum")
    )
    assert zonly.decoders["bp"].to_dict()["parallel_merge"] == "sum"


@pytest.mark.parametrize(
    ("decoder", "reason"),
    [
        ({"parallel_merge": "product"}, "must be one of 'xor', 'sum'"),
        ({"mode": "relay", "parallel_merge": "sum"}, "not used by mode 'relay'"),
        ({"mode": "icm", "detectors": ["Z_0"], "parallel_merge": "sum"}, "not used by mode 'icm'"),
        ({"mode": "oracle", "parallel_merge": "sum"}, "not used by mode 'oracle'"),
        ({"x_rematch": True, "parallel_merge": "sum"}, "XOR merge only"),
        ({"gate_gap": 1.0, "parallel_merge": "sum"}, "XOR merge only"),
    ],
)
def test_config_rejects(decoder: dict[str, Any], reason: str) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(config_dict(**decoder))
    assert info.value.key == "decoders.bp.parallel_merge" and reason in info.value.reason
