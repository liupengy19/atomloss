"""Envelope-BP accuracy option ``average_from`` (BeliefMatching on the posterior LLRs averaged
over the late iterations): the kernel's average equals the mean of the stepped marginals, early
convergence keeps the converged marginals, the option is off by default and left out of the
normalized config there, its validation, the decoder end to end at d = 3, and the fast kernel's
averaging against the reference kernel's (same predictions)."""

from __future__ import annotations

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
# The fast kernel (kernel = "fast") through the same readout
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"average_from": 3},
        {"iterations": 14, "average_from": 5, "damping": 0.3},
    ],
    ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()),
)
def test_fast_kernel_runs_the_accuracy_options(options: dict[str, Any]) -> None:
    """``average_from`` works with ``kernel = "fast"``: with sum-product flooding BP the two
    kernels give the same predictions (their posteriors agree to rounding), and the option
    changes the fast kernel's prediction of at least one shot."""
    ref = prepared(**options).open().decode(shots())
    fast = prepared(kernel="fast", **options).open().decode(shots())
    np.testing.assert_array_equal(fast.pred, ref.pred)
    np.testing.assert_array_equal(fast.status, ref.status)
    plain = prepared(kernel="fast").open().decode(shots())
    assert (fast.pred != plain.pred).any()
