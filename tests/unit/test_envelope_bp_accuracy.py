"""Envelope-BP accuracy options: ``average_from`` (BeliefMatching on the posterior LLRs averaged
over the late iterations): the kernel's average equals the mean of the stepped marginals, early
convergence keeps the converged marginals, the option is off by default and left out of the
normalized config there, its validation, and the decoder end to end at d = 3."""

from __future__ import annotations

import dataclasses
import pickle
from functools import cache
from typing import Any

import numpy as np
import pytest

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config import ConfigError, EnvelopeBPConfig, load_config
from atomloss.config.enums import EnvelopeBPMode, Order, Variant
from atomloss.decoders.base import shot_inputs
from atomloss.decoders.envelope_bp import PreparedEnvelopeBP, prepare
from atomloss.decoders.problem import LossProblem
from atomloss.loss import LossSampler
from atomloss.loss.batch import ShotBatch

P = 0.0131
X, Y = 0.2, 0.8  # composition p0.2_l0.8
NOISE = NoiseRates(
    reset=X * P,
    gate1=X * P,
    gate2=X * P,
    measure=X * P,
    idle_pauli=X * P,
    loss=Y / 2 * P,
    idle_loss=Y / 2 * P,
    herald_flip=Y / 2 * P,
)
SPEC = CircuitSpec(
    variant=Variant.MIDSWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
)


@cache
def bundle() -> CircuitBundle:
    return build_circuit(SPEC, 3, NOISE)


@cache
def problem() -> LossProblem:
    return LossProblem.build(bundle(), (), "")


@cache
def shots() -> ShotBatch:
    return LossSampler(bundle().circuit, NOISE.herald_flip).sample(200, 2, 5)


@cache
def prepared(**options: Any) -> PreparedEnvelopeBP:
    return prepare(problem(), EnvelopeBPConfig(**options))


def fresh(prep: PreparedEnvelopeBP, flags: np.ndarray):
    assert prep.graph is not None
    return prep.graph.new_state(prep.instance, flags, prep.cls_lp, prep.null_lp)


def shot_states(n: int = 40):
    """(prepared default decoder, [(syndrome, flags)]) of the first n shots with a syndrome."""
    prep = prepared()
    inputs = shot_inputs(prep.view, shots(), None)
    det = inputs.det.view(np.uint8)
    out = []
    for k in range(len(inputs)):
        if det[k].any():
            out.append((det[k], inputs.heralds(k, candidates_only=True)))
        if len(out) == n:
            break
    return prep, out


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


# --------------------------------------------------------------------------------------------
# average_from
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("average_from", [1, 3, 6])
def test_average_is_the_mean_of_the_stepped_marginals(average_from: int) -> None:
    prep, cases = shot_states()
    graph = prep.graph
    assert graph is not None
    n = 6
    for syndrome, flags in cases:
        res = graph.run(
            fresh(prep, flags),
            syndrome,
            iterations=n,
            average_from=average_from,
            stop_on_converge=False,
        )
        state = fresh(prep, flags)
        margs = [graph.run(state, syndrome, iterations=1).marg for _ in range(n)]
        np.testing.assert_allclose(res.marg, np.mean(margs[average_from - 1 :], axis=0))
        plain = graph.run(fresh(prep, flags), syndrome, iterations=n, stop_on_converge=False)
        np.testing.assert_array_equal(res.hard, plain.hard)  # hard decision: last iteration


def test_early_convergence_keeps_the_converged_marginals() -> None:
    prep, cases = shot_states()
    graph = prep.graph
    assert graph is not None
    converged = 0
    for syndrome, flags in cases:
        plain = graph.run(fresh(prep, flags), syndrome, iterations=12)
        avg = graph.run(fresh(prep, flags), syndrome, iterations=12, average_from=2)
        assert avg.converged == plain.converged
        if plain.converged >= 0:
            converged += 1
            np.testing.assert_array_equal(avg.marg, plain.marg)
        # fewer iterations than average_from: the last marginals
        short = graph.run(fresh(prep, flags), syndrome, iterations=3, average_from=5)
        last = graph.run(fresh(prep, flags), syndrome, iterations=3).marg
        np.testing.assert_array_equal(short.marg, last)
    assert 0 < converged < len(cases)  # both cases occur


def test_average_from_off_is_the_default_decoder() -> None:
    base = prepared().open().decode(shots())
    off = prepared(average_from=0).open().decode(shots())
    np.testing.assert_array_equal(base.pred, off.pred)
    on = prepared(iterations=14, average_from=5).open().decode(shots())
    assert on.pred.shape == base.pred.shape
    assert set(np.unique(on.status).tolist()) <= {0, int(base.status.max())}
    # the option changes some predictions but keeps the decoder sane at d = 3
    truth = shots().obs_bool()[:, 0]
    assert np.mean(on.pred != truth) <= np.mean(base.pred != truth) + 0.02


def test_z_belief_matching_uses_average_from() -> None:
    cfg = EnvelopeBPConfig(
        mode=EnvelopeBPMode.Z_BELIEF_MATCHING, detectors=("Z_0",), iterations=8, average_from=3
    )
    prep = prepare(LossProblem.build(bundle(), ("Z_0",), ""), cfg)
    res = prep.open().decode(shots())
    assert len(res.pred) == shots().num_shots


def test_average_from_config() -> None:
    assert "average_from" not in EnvelopeBPConfig().to_dict()  # existing configs unchanged
    cfg = load_config(config_dict(iterations=14, average_from=5))
    table = cfg.decoders["bp"].to_dict()
    assert table["average_from"] == 5 and table["iterations"] == 14
    assert load_config(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    ("decoder", "reason"),
    [
        ({"average_from": 11}, "in [0, 10]"),
        ({"average_from": -1}, "in [0, 10]"),
        ({"average_from": 2.0}, "expected an integer"),
        ({"mode": "relay", "average_from": 2}, "not used by mode 'relay'"),
        ({"mode": "icm", "average_from": 2}, "not used by mode 'icm'"),
    ],
)
def test_average_from_rejects(decoder: dict[str, Any], reason: str) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(config_dict(**decoder))
    assert info.value.key == "decoders.bp.average_from" and reason in info.value.reason


# --------------------------------------------------------------------------------------------
# Complementary gap and the gated Envelope-MLE
# --------------------------------------------------------------------------------------------


def test_gap_matcher_agrees_with_belief_matching() -> None:
    from atomloss.decoders.envelope_bp.gate import GapMatcher

    prep, cases = shot_states(80)
    graph, projection = prep.graph, prep.projection
    assert graph is not None and projection is not None
    gm = GapMatcher.build(projection)
    cols = prep.matching_columns
    gaps = []
    for syndrome, flags in cases:
        state = graph.new_state(prep.instance, flags, prep.cls_lp, prep.null_lp)
        res = graph.run(state, syndrome, iterations=10)
        dm = np.ascontiguousarray(syndrome[cols])
        flip, gap, unmatched = gm.decode(res.marg, dm)
        ref_flip, ref_unmatched = projection.decode(res.marg, dm, "neg_log")
        assert unmatched == ref_unmatched
        if dm.any():
            assert flip == ref_flip and gap >= 0
            gaps.append(gap)
    assert len(gaps) > 20 and min(gaps) < np.median(gaps)


def test_gate_milp_pruning_keeps_the_optimum() -> None:
    prep = prepared(gate_gap=1e9)
    assert prep.gate is not None and prep.gap is not None
    full = dataclasses.replace(prep.gate, prune=0.0)
    _, cases = shot_states(25)
    graph = prep.graph
    assert graph is not None
    agree = 0
    for syndrome, flags in cases:
        state = graph.new_state(prep.instance, flags, prep.cls_lp, prep.null_lp)
        marg = graph.run(state, syndrome, iterations=10).marg
        p_pruned, obj_pruned = prep.gate.solve(syndrome, flags, marg)
        p_full, obj_full = full.solve(syndrome, flags, marg)
        assert p_pruned is not None and p_full is not None
        assert obj_pruned >= obj_full - 1e-6  # a restriction of the same MILP
        agree += abs(obj_pruned - obj_full) < 1e-6
    assert agree >= len(cases) - 2  # the pruning almost never loses the optimum


def test_gated_decoder_end_to_end() -> None:
    truth = shots().obs_bool()[:, 0]
    base = prepared().open().decode(shots())
    never = prepared(gate_gap=1e-12).open().decode(shots())  # gap > 0 on (almost) every shot
    np.testing.assert_array_equal(base.pred, never.pred)
    always = prepared(gate_gap=1e9).open().decode(shots(), np.arange(60))
    assert always.pred.shape == (60,)
    # the MILP is the better decoder on average; at d = 3 it should not be clearly worse
    assert np.sum(always.pred != truth[:60]) <= np.sum(base.pred[:60] != truth[:60]) + 2
    clone = pickle.loads(pickle.dumps(prepared(gate_gap=2.0)))
    np.testing.assert_array_equal(
        clone.open().decode(shots(), np.arange(40)).pred,
        prepared(gate_gap=2.0).open().decode(shots(), np.arange(40)).pred,
    )


def test_gate_config() -> None:
    assert not {"gate_gap", "gate_prune", "gate_time_limit"} & set(EnvelopeBPConfig().to_dict())
    cfg = load_config(config_dict(gate_gap=3.0, gate_prune=1e-3))
    table = cfg.decoders["bp"].to_dict()
    assert table["gate_gap"] == 3.0 and table["gate_prune"] == 1e-3
    assert "gate_time_limit" not in table
    assert load_config(cfg.to_dict()) == cfg


@pytest.mark.parametrize(
    ("decoder", "key", "reason"),
    [
        ({"gate_gap": -1.0}, "gate_gap", "gate_gap >= 0"),
        ({"gate_prune": 1e-3}, "gate_prune", "only used with gate_gap > 0"),
        ({"gate_time_limit": 5.0}, "gate_time_limit", "only used with gate_gap > 0"),
        ({"gate_gap": 1.0, "gate_prune": 0.5}, "gate_prune", "0 <= gate_prune < 0.5"),
        ({"gate_gap": 1.0, "edge_weight": "llr"}, "gate_gap", "neg_log"),
        ({"mode": "z_belief_matching", "gate_gap": 1.0}, "gate_gap", "not used by mode"),
        ({"mode": "relay", "gate_gap": 1.0}, "gate_gap", "not used by mode"),
    ],
)
def test_gate_rejects(decoder: dict[str, Any], key: str, reason: str) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(config_dict(**decoder))
    assert info.value.key == f"decoders.bp.{key}" and reason in info.value.reason


def test_gate_on_the_transversal_cnot() -> None:
    """The observable edges of the Z_1 graph of two patches are boundary edges too, so the gap
    matcher applies; the gated MILP runs over all detectors with observable Z_1."""
    from atomloss.config.enums import Basis, Experiment
    from atomloss.decoders.envelope_bp.gate import GapMatcher

    spec = CircuitSpec(
        variant=Variant.MIDSWAP,
        experiment=Experiment.TRANSVERSAL_CNOT,
        bases=(Basis.Z, Basis.Z),
        cnot_pairs=((0, 1),),
        x_order=(Order.N0, Order.N3),
        z_order=(Order.Z0, Order.Z3),
    )
    b = build_circuit(spec, 3, NOISE)
    prob = LossProblem.build(b, (), "Z_1")
    batch = LossSampler(b.circuit, NOISE.herald_flip).sample(30, 2, 7)
    truth = batch.obs_bool()[:, b.observable_index("Z_1")]
    opts = {"observable": "Z_1", "matching_detectors": ("Z_1",)}
    base = prepare(prob, EnvelopeBPConfig(**opts))
    assert base.projection is not None
    GapMatcher.build(base.projection)  # no observable edge inside the graph
    plain = base.open().decode(batch)
    never = prepare(prob, EnvelopeBPConfig(**opts, gate_gap=1e-12)).open().decode(batch)
    np.testing.assert_array_equal(plain.pred, never.pred)
    sel = np.arange(6)
    gated = prepare(prob, EnvelopeBPConfig(**opts, gate_gap=1e9)).open().decode(batch, sel)
    assert np.sum(gated.pred != truth[sel]) <= np.sum(plain.pred[sel] != truth[sel]) + 1


# --------------------------------------------------------------------------------------------
# x_rematch: X matching first, then the Z matching with the matched X parts reweighted
# --------------------------------------------------------------------------------------------


def test_rematch_only_lowers_weights_and_keeps_belief_matching_without_x_syndrome() -> None:
    from atomloss.decoders.envelope_bp.rematch import decode_keys, key_weights
    from atomloss.decoders.envelope_bp.xz import posterior

    prep = prepared(x_rematch=True)
    rem, projection, graph = prep.rematch, prep.projection, prep.graph
    assert rem is not None and projection is not None and graph is not None
    _, cases = shot_states(60)
    cols = prep.matching_columns
    changed = 0
    for syndrome, flags in cases:
        res = graph.run(fresh(prep, flags), syndrome, iterations=10)
        plain, _ = key_weights(projection, posterior(res.marg)[projection.var])
        w = rem.z_weights(res.marg, syndrome)
        assert np.all(w <= plain + 1e-12)
        changed += int(np.any(w < plain - 1e-9))
        dm = np.ascontiguousarray(syndrome[cols])
        if dm.any():  # key-weight decoding reproduces BeliefMatching
            assert decode_keys(projection.pairs, plain, dm) == projection.decode(
                res.marg, dm, "neg_log"
            )
        quiet = syndrome.copy()
        quiet[rem.x_columns] = 0
        np.testing.assert_array_equal(rem.z_weights(res.marg, quiet), plain)
    assert changed > 0


def test_rematch_decoder_end_to_end() -> None:
    truth = shots().obs_bool()[:, 0]
    base = prepared().open().decode(shots())
    rem = prepared(x_rematch=True).open().decode(shots())
    assert np.sum(rem.pred != truth) <= np.sum(base.pred != truth) + 3
    both = prepared(x_rematch=True, gate_gap=1e-12).open().decode(shots())
    np.testing.assert_array_equal(both.pred, rem.pred)  # the gap matcher agrees with it
    with pytest.raises(ValueError, match="not all among the decoder's detectors"):
        prepare(
            LossProblem.build(bundle(), ("Z_0",), ""),
            EnvelopeBPConfig(detectors=("Z_0",), x_rematch=True),
        )


def test_rematch_config() -> None:
    assert "x_rematch" not in EnvelopeBPConfig().to_dict()
    cfg = load_config(config_dict(x_rematch=True))
    assert cfg.decoders["bp"].to_dict()["x_rematch"] is True
    for decoder, reason in (
        ({"x_rematch": True, "edge_weight": "llr"}, "neg_log"),
        ({"mode": "z_belief_matching", "x_rematch": True}, "not used by mode"),
        ({"x_rematch": 1}, "expected a bool"),
    ):
        with pytest.raises(ConfigError) as info:
            load_config(config_dict(**decoder))
        assert info.value.key == "decoders.bp.x_rematch" and reason in info.value.reason


# --------------------------------------------------------------------------------------------
# The fast kernel (kernel = "fast") through the same readout
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"average_from": 3},
        {"iterations": 14, "average_from": 5, "damping": 0.3},
        {"x_rematch": True},
    ],
    ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()),
)
def test_fast_kernel_runs_the_accuracy_options(options: dict[str, Any]) -> None:
    """``average_from`` and ``x_rematch`` work with ``kernel = "fast"``: with sum-product
    flooding BP the two kernels give the same predictions (their posteriors agree to rounding),
    and the option changes the fast kernel's prediction of at least one shot."""
    ref = prepared(**options).open().decode(shots())
    fast = prepared(kernel="fast", **options).open().decode(shots())
    np.testing.assert_array_equal(fast.pred, ref.pred)
    np.testing.assert_array_equal(fast.status, ref.status)
    plain = prepared(kernel="fast").open().decode(shots())
    assert (fast.pred != plain.pred).any()


def test_fast_kernel_runs_the_gate() -> None:
    """The gate re-decodes the fast kernel's small-gap shots as it does the reference's."""
    sel = np.arange(70, 110)  # shots on which the MILP changes the prediction at this point
    plain = prepared(kernel="fast").open().decode(shots(), sel)
    gated = prepared(kernel="fast", gate_gap=1e9).open().decode(shots(), sel)
    ref = prepared(gate_gap=1e9).open().decode(shots(), sel)
    np.testing.assert_array_equal(gated.pred, ref.pred)
    assert (gated.pred != plain.pred).any()
