"""atomloss.decoders.envelope_bp: the exactly-one mixture messages (brute force), the box-plus,
merged BP on trees and forests (exact after diameter iterations), the class model, the config
and its pattern-limit warning, the session (selection, hard timeouts, heartbeats, quiet
syndromes, relay seeding), every mode end to end at d = 3 (also without Pauli noise), the
ablation options, and the engine's sampling of the true loss patterns for the oracle mode."""

from __future__ import annotations

import dataclasses
import itertools
import math
import pickle
import warnings
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path

from atomloss.circuits import CircuitBundle, CircuitSpec, NoiseRates, build_circuit
from atomloss.config import (
    ConfigError,
    ConfigWarning,
    EnvelopeBPConfig,
    NaiveMatchingConfig,
    load_config,
)
from atomloss.config.enums import DecoderType, Envelope, EnvelopeBPMode, Order, Variant
from atomloss.decoders.base import Status
from atomloss.decoders.envelope_bp import EnvelopeBPSession, PreparedEnvelopeBP, prepare
from atomloss.decoders.envelope_bp.bp import (
    boxplus,
    build_attachments,
    mixture_update,
    mixture_update_rows,
    run_bp_merged,
)
from atomloss.decoders.envelope_bp.build import bp_instance, graphlike_instance, matching_problem
from atomloss.decoders.envelope_bp.instance import group_classes
from atomloss.decoders.envelope_bp.merged import MergedGraph
from atomloss.decoders.envelope_bp.xz import relay_rng
from atomloss.decoders.naive_matching import NaiveFallback
from atomloss.decoders.patterns import PatternLimitError
from atomloss.decoders.problem import LossProblem
from atomloss.decoders.registry import prepare_decoder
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
def bundle(d: int = 3) -> CircuitBundle:
    return build_circuit(SPEC, d, NOISE)


@cache
def problem(d: int = 3, detectors: tuple[str, ...] = ()) -> LossProblem:
    return LossProblem.build(bundle(d), detectors, "")


@cache
def shots(d: int = 3, n: int = 300, m: int = 2, seed: int = 5) -> ShotBatch:
    return LossSampler(bundle(d).circuit, NOISE.herald_flip).sample(
        n, m, seed, return_patterns=True
    )


@cache
def pure_loss() -> tuple[LossProblem, ShotBatch]:
    """d = 3 Mid-SWAP without Pauli noise: (problem over all detectors, 300 patterns x 2)."""
    noise = NoiseRates(
        reset=0.0,
        gate1=0.0,
        gate2=0.0,
        measure=0.0,
        idle_pauli=0.0,
        loss=0.01,
        idle_loss=0.01,
        herald_flip=0.01,
    )
    b = build_circuit(SPEC, 3, noise)
    batch = LossSampler(b.circuit, noise.herald_flip).sample(300, 2, 5, return_patterns=True)
    return LossProblem.build(b, (), ""), batch


@cache
def prepared(**options: Any) -> PreparedEnvelopeBP:
    cfg = EnvelopeBPConfig(**options)
    return prepare(problem(3, cfg.detectors), cfg)


def truth(batch: ShotBatch) -> np.ndarray:
    return batch.obs_bool()[:, 0]


# --------------------------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------------------------


def brute_force_mixture(
    priors: np.ndarray, member: np.ndarray, row_llr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact factor-to-row LLRs and class posteriors of one mixture factor by enumeration
    (``member``: [classes, rows] 0/1, slot 0 the null class; ``row_llr``: incoming LLRs)."""
    ncls, nrow = member.shape
    p0 = 1.0 / (1.0 + np.exp(-row_llr))  # incoming P(f = 0)
    mass = np.zeros((nrow, 2))
    post = np.zeros(ncls)
    for c in range(ncls):
        for f in itertools.product([0, 1], repeat=nrow):
            psi = priors[c] * math.prod(
                0.5 if member[c, h] else float(f[h] == 0) for h in range(nrow)
            )
            incoming = [p0[h] if f[h] == 0 else 1 - p0[h] for h in range(nrow)]
            post[c] += psi * math.prod(incoming)
            for g in range(nrow):
                mass[g, f[g]] += psi * math.prod(incoming[h] for h in range(nrow) if h != g)
    return np.log(mass[:, 0] / mass[:, 1]), post / post.sum()


def random_factor(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    nrow = int(rng.integers(1, 5))
    ncls = int(rng.integers(2, 6))
    member = (rng.random((ncls, nrow)) < 0.5).astype(np.uint8)
    member[0] = 0  # null class
    for c in range(1, ncls):
        if not member[c].any():
            member[c, rng.integers(nrow)] = 1
    for g in range(nrow):  # every row belongs to some class
        if not member[:, g].any():
            member[1, g] = 1
    priors = rng.random(ncls) + 0.05
    return member, priors / priors.sum(), rng.normal(0.0, 3.0, nrow)


@pytest.mark.parametrize("seed", range(20))
def test_mixture_messages_match_brute_force(seed: int) -> None:
    member, priors, row_llr = random_factor(seed)
    ncls, nrow = member.shape
    exact_msg, exact_post = brute_force_mixture(priors, member, row_llr)
    out, post = np.zeros(nrow), np.zeros(ncls)
    args = (
        np.array([0, nrow], np.int32),
        np.array([0, ncls], np.int32),
        member.reshape(-1).copy(),
        (np.arange(ncls + 1) * nrow).astype(np.int32),
        np.log(priors),
    )
    mixture_update_rows(*args, row_llr.copy(), out, post)
    np.testing.assert_allclose(out, exact_msg, rtol=1e-9, atol=1e-9)
    post = np.exp(post - post.max())
    np.testing.assert_allclose(post / post.sum(), exact_post, rtol=1e-9, atol=1e-12)
    assert (out >= -1e-12).all()
    # the separate layout (rows after 2 mechanism variables) sends the same messages
    msg_sum = np.concatenate([[0.3, -0.7], row_llr])
    mix, post2 = np.zeros(nrow + 2), np.zeros(ncls)
    mixture_update(2, *args, msg_sum, mix, post2, False)
    np.testing.assert_allclose(mix[2:], exact_msg, rtol=1e-9, atol=1e-9)


def test_boxplus_is_llr_of_xor() -> None:
    rng = np.random.default_rng(0)
    for a, b in rng.normal(0.0, 4.0, (200, 2)):
        expect = 2 * np.arctanh(np.tanh(a / 2) * np.tanh(b / 2))
        assert boxplus(a, b) == pytest.approx(expect, rel=1e-9, abs=1e-9)
    assert boxplus(40.0, 40.0) == pytest.approx(40.0 - math.log(2.0), abs=1e-9)  # stable
    assert boxplus(-40.0, 40.0) == pytest.approx(-40.0 + math.log(2.0), abs=1e-9)


@dataclasses.dataclass(frozen=True)
class Toy:
    """A merged-layout instance: mechanisms (detector lists) and mixture factors (rows on
    mechanisms, class memberships with slot 0 the null class)."""

    var_dets: list[list[int]]
    num_detectors: int
    factors: list[tuple[list[int], list[tuple[int, ...]]]]

    def arrays(self, cls_pri: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
        var_ptr = np.concatenate([[0], np.cumsum([len(x) for x in self.var_dets])]).astype(np.int32)
        var_det = np.array([d for x in self.var_dets for d in x], np.int32)
        fac_row_ptr, row_var, fac_cls_ptr, member, mem_ptr, slot_lp = [0], [], [0], [], [0], []
        for (rows, classes), pri in zip(self.factors, cls_pri, strict=True):
            row_var += rows
            fac_row_ptr.append(len(row_var))
            for c, q in zip(classes, pri, strict=True):
                member += list(c)
                mem_ptr.append(len(member))
                slot_lp.append(math.log(q))
            fac_cls_ptr.append(len(slot_lp))
        nv = len(self.var_dets)
        attached = [[i for i, v in enumerate(row_var) if v == j] for j in range(nv)]
        return {
            "var_ptr": var_ptr,
            "var_det": var_det,
            "chk_ptr": np.concatenate(
                [[0], np.cumsum(np.bincount(var_det, minlength=self.num_detectors))]
            ).astype(np.int32),
            "chk_edge": np.argsort(var_det, kind="stable").astype(np.int32),
            "edge_var": np.repeat(np.arange(nv, dtype=np.int32), np.diff(var_ptr)),
            "fac_row_ptr": np.array(fac_row_ptr, np.int32),
            "row_var": np.array(row_var, np.int32),
            "fac_cls_ptr": np.array(fac_cls_ptr, np.int32),
            "member": np.array(member, np.uint8),
            "mem_ptr": np.array(mem_ptr, np.int32),
            "slot_lp": np.array(slot_lp),
            "att_ptr": np.concatenate([[0], np.cumsum([len(a) for a in attached])]).astype(
                np.int32
            ),
            "att_row": np.array([i for a in attached for i in a], np.int32),
        }

    def bp(
        self, p: np.ndarray, cls_pri: Sequence[np.ndarray], syndrome: np.ndarray, iters: int
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """(posterior flip probabilities of the variables, class posteriors per factor)."""
        a = self.arrays(cls_pri)
        nv = len(self.var_dets)
        prior = np.log((1 - p) / p)
        marg = np.zeros(nv)
        cls = np.zeros(len(a["slot_lp"]))
        run_bp_merged(
            a["var_ptr"],
            prior,
            syndrome,
            a["chk_ptr"],
            a["chk_edge"],
            a["edge_var"],
            a["fac_row_ptr"],
            a["row_var"],
            a["fac_cls_ptr"],
            a["member"],
            a["mem_ptr"],
            a["slot_lp"],
            a["att_ptr"],
            a["att_row"],
            np.zeros(len(a["var_det"])),
            marg,
            np.zeros(len(a["row_var"])),
            cls,
            np.zeros(nv, np.uint8),
            np.zeros(nv),
            prior.copy(),
            iters,
            False,
            1.0,
            0.0,
            False,
        )
        fcp = a["fac_cls_ptr"]
        posts = []
        for f in range(len(self.factors)):
            x = cls[fcp[f] : fcp[f + 1]]
            x = np.exp(x - x.max())
            posts.append(x / x.sum())
        return 1 / (1 + np.exp(marg)), posts

    def exact(
        self, p: np.ndarray, cls_pri: Sequence[np.ndarray], syndrome: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """The same by enumeration of the mechanisms (vectorised over all 2^V of them), the
        classes and the row coins."""
        nv = len(self.var_dets)
        e = (np.arange(1 << nv)[:, None] >> np.arange(nv)) & 1  # every mechanism pattern
        h = np.zeros((nv, self.num_detectors), dtype=np.int64)
        for j, ds in enumerate(self.var_dets):
            h[j, ds] = 1
        py = np.zeros(nv)
        pc = [np.zeros(len(classes)) for _, classes in self.factors]
        norm = 0.0
        for choice in itertools.product(*[range(len(cl)) for _, cl in self.factors]):
            w0 = math.prod(cls_pri[f][c] for f, c in enumerate(choice))
            on = [
                self.factors[f][0][i]
                for f, c in enumerate(choice)
                for i, b in enumerate(self.factors[f][1][c])
                if b
            ]
            for coins in itertools.product([0, 1], repeat=len(on)):
                r = np.zeros(nv, dtype=np.int64)
                for v, b in zip(on, coins, strict=True):
                    r[v] ^= b
                y = e ^ r
                ok = np.all((y @ h) % 2 == syndrome, axis=1)
                w = w0 * 0.5 ** len(on) * np.prod(np.where(e[ok] == 1, p, 1 - p), axis=1)
                norm += w.sum()
                py += w @ y[ok]
                for f, c in enumerate(choice):
                    pc[f][c] += w.sum()
        return py / norm, [x / norm for x in pc]

    def diameter(self) -> int:
        """Largest diameter of the components of the factor graph (variables, checks, factors),
        which must be a forest."""
        nv, nd = len(self.var_dets), self.num_detectors
        edges = [(j, nv + d) for j, ds in enumerate(self.var_dets) for d in ds]
        edges += [(j, nv + nd + f) for f, (rows, _) in enumerate(self.factors) for j in rows]
        n = nv + nd + len(self.factors)
        ij = np.asarray(edges, dtype=np.int64)
        adj = sp.csr_matrix((np.ones(len(edges)), (ij[:, 0], ij[:, 1])), shape=(n, n))
        components, _ = connected_components(adj, directed=False)
        assert len(edges) == n - components, "the factor graph has a cycle"
        dist = shortest_path(adj, directed=False, unweighted=True)
        return int(dist[np.isfinite(dist)].max())


CHAIN = Toy([[0], [0, 1], [1, 2], [2]], 3, [([1], [(0,), (1,)])])
# three disconnected chains; a two-row factor across chains A and B, one across A and C, and a
# second heralded measurement sharing mechanism 8 with the first factor of chain C
FOREST = Toy(
    [[0], [0, 1], [1, 2], [2], [3], [3, 4], [4], [5], [5, 6], [6]],
    7,
    [
        ([1, 5], [(0, 0), (1, 0), (0, 1), (1, 1)]),
        ([2, 8], [(0, 0), (1, 0), (0, 1)]),
        ([8], [(0,), (1,)]),
    ],
)


def test_merged_bp_exact_on_a_tree() -> None:
    p = np.array([0.05, 0.1, 0.08, 0.03])
    pri = [np.array([0.3, 0.7])]
    syndrome = np.array([1, 0, 1], np.uint8)
    by, bc = CHAIN.bp(p, pri, syndrome, 50)
    ey, ec = CHAIN.exact(p, pri, syndrome)
    np.testing.assert_allclose(by, ey, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(bc[0], ec[0], rtol=1e-6, atol=1e-9)


def test_merged_bp_exact_on_a_forest_with_multi_row_factors() -> None:
    """Exactly ``diameter`` iterations (no early stop) of merged BP equal enumeration."""
    diameter = FOREST.diameter()
    rng = np.random.default_rng(7)
    for _ in range(20):
        p = rng.uniform(0.01, 0.45, len(FOREST.var_dets))
        pri = [rng.dirichlet(np.ones(len(cl))) for _, cl in FOREST.factors]
        syndrome = rng.integers(0, 2, FOREST.num_detectors).astype(np.uint8)
        by, bc = FOREST.bp(p, pri, syndrome, diameter)
        ey, ec = FOREST.exact(p, pri, syndrome)
        np.testing.assert_allclose(by, ey, atol=1e-12)
        for a, b in zip(bc, ec, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-12)


def test_attachments_layout() -> None:
    """Two heralded measurements sharing a row variable: slot priors, memberships and the CSR of
    the rows attached to every variable."""
    i32 = np.int32
    meas_row_ptr, meas_rows = np.array([0, 2, 3], i32), np.array([0, 1, 1], i32)
    meas_class_ptr = np.array([0, 2, 3], i32)
    class_row_ptr, class_rows = np.array([0, 1, 2, 3], i32), np.array([0, 1, 1], i32)
    cls_lp, null_lp = np.log([0.6, 0.3, 0.8]), np.log([0.1, 0.2])
    att = build_attachments(
        np.array([1, 0], i32),
        2,
        4,
        np.array([3, 2], i32),
        meas_row_ptr,
        meas_rows,
        meas_class_ptr,
        class_row_ptr,
        class_rows,
        cls_lp,
        null_lp,
        cls_lp,
        null_lp,
    )
    fac_row_ptr, row_var, fac_cls_ptr, cls_global, member, mem_ptr, slot_lp, att_ptr, att_row = att
    assert fac_row_ptr.tolist() == [0, 1, 3] and row_var.tolist() == [2, 3, 2]
    assert fac_cls_ptr.tolist() == [0, 2, 5] and cls_global.tolist() == [-1, 2, -1, 0, 1]
    np.testing.assert_allclose(slot_lp, np.log([0.2, 0.8, 0.1, 0.6, 0.3]))
    assert member.tolist() == [0, 1, 0, 0, 1, 0, 0, 1] and mem_ptr.tolist() == [0, 1, 2, 4, 6, 8]
    assert att_ptr.tolist() == [0, 0, 0, 2, 3] and att_row.tolist() == [0, 2, 1]


# --------------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------------


def test_classes_are_first_losses_along_the_path() -> None:
    """Candidate events in ascending id are in path order (a later loss drops a subset of the
    gates an earlier one drops); class probabilities: P(first loss in the class); events with
    the same rows share a class; priors given a herald normalize with the null class."""
    full = problem()
    inst = bp_instance(full, Envelope.PAULI)
    model = full.model
    m2l, l2g = model.measurement_to_loss, model.loss_to_gate
    for mm in range(m2l.num_rows):
        for a, b in itertools.pairwise(m2l.row(mm).tolist()):
            assert set(l2g.row(b).tolist()) <= set(l2g.row(a).tolist()), (mm, a, b)
    m = int(np.argmax(m2l.lengths()))
    events = m2l.row(m).tolist()
    assert len(events) > 3
    c0, c1 = int(inst.meas_class_ptr[m]), int(inst.meas_class_ptr[m + 1])
    want = np.zeros(c1 - c0)
    survive = 1.0
    for e in events:
        assert inst.event_meas[e] == m
        want[inst.event_class[e] - c0] += model.loss_prob[e] * survive
        survive *= 1 - model.loss_prob[e]
    np.testing.assert_allclose(inst.class_prob[c0:c1], want, rtol=1e-12)
    assert inst.meas_noloss[m] == pytest.approx(survive, rel=1e-12)
    np.testing.assert_allclose(inst.class_prob[c0:c1].sum() + survive, 1.0, rtol=1e-12)
    for null_class in (True, False):
        lp, ln = inst.class_log_priors(null_class=null_class)
        total = np.bincount(inst.class_measurement(), np.exp(lp), inst.num_measurements)
        has = np.diff(inst.meas_class_ptr) > 0
        np.testing.assert_allclose((total + np.exp(ln))[has], 1.0, rtol=1e-12)
        assert (ln[has] == -np.inf).all() != null_class
    r = NOISE.herald_flip
    lp, ln = inst.class_log_priors(null_class=True)
    assert math.exp(ln[m]) == pytest.approx(survive * r / (survive * r + (1 - survive) * (1 - r)))
    _, lnu = inst.class_log_priors_unflagged()
    assert math.exp(lnu[m]) == pytest.approx(
        survive * (1 - r) / (survive * (1 - r) + (1 - survive) * r)
    )


def test_group_classes_merges_equal_rows() -> None:
    model = problem().model
    m2l = model.measurement_to_loss
    m = int(np.argmax(m2l.lengths()))
    events = m2l.row(m).tolist()
    rows: list[tuple[int, ...]] = [()] * model.num_loss
    for i, e in enumerate(events):
        rows[e] = (i % 2,)  # two classes
    g = group_classes(model, rows)
    c0, c1 = g["meas_class_ptr"][m], g["meas_class_ptr"][m + 1]
    assert c1 - c0 == 2 and g["class_rows"][
        g["class_row_ptr"][c0] : g["class_row_ptr"][c0 + 1]
    ].tolist() == [0]
    assert {int(g["event_class"][e]) for e in events} == {int(c0), int(c0) + 1}
    assert g["meas_rows"][g["meas_row_ptr"][m] : g["meas_row_ptr"][m + 1]].tolist() == [0, 1]


def test_instances_and_merged_graph() -> None:
    """Every row of the graph-like instance is an edge; envelope rows map to variables with the
    same detectors; the merged graph's Tanner arrays are consistent."""
    full = problem()
    mproblem = matching_problem(full, ("Z_0",))
    assert mproblem is matching_problem(full, ("Z_0",))  # memoised
    assert matching_problem(problem(3, ("Z_0",)), ("Z_0",)) is problem(3, ("Z_0",))
    zinst = graphlike_instance(mproblem, Envelope.PAULI)
    assert set(np.diff(zinst.env_ptr).tolist()) <= {1, 2}
    assert set(np.diff(zinst.pauli_ptr).tolist()) <= {1, 2}
    inst = bp_instance(full, Envelope.PAULI)
    graph = MergedGraph.build(inst)
    keys = inst.env_keys()
    for g in range(0, inst.num_env, 7):
        v = int(graph.env_var[g])
        dets = tuple(graph.var_det[graph.var_ptr[v] : graph.var_ptr[v + 1]].tolist())
        assert (dets, bool(graph.obs[v])) == keys[g]
    assert graph.num_var == inst.num_pauli + graph.num_added
    assert np.array_equal(graph.var_det[graph.chk_edge], np.sort(graph.var_det))
    assert (graph.prior_llr > 0).all()
    unflagged = MergedGraph.build(inst, unflagged_prior=True)
    assert (unflagged.p >= graph.p - 1e-15).all() and (unflagged.p > graph.p).any()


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


def test_config_defaults_and_round_trip() -> None:
    cfg = EnvelopeBPConfig()
    assert cfg.type is DecoderType.ENVELOPE_BP and cfg.detectors == ()
    assert cfg.matching_detectors == ("Z_0",) and cfg.mode is EnvelopeBPMode.BELIEF_MATCHING
    table = cfg.to_dict()
    assert table["mode"] == "belief_matching" and table["envelope"] == "pauli"
    assert "relay_legs" not in table and "icm_objective" not in table  # unused by the mode
    relay = EnvelopeBPConfig(mode=EnvelopeBPMode.RELAY, relay_legs=4)
    assert relay.to_dict()["relay_legs"] == 4 and "exactly_one" not in relay.to_dict()
    for decoder in (
        {},
        {"mode": "relay", "relay_seed": 3, "gamma_min": -0.2},
        {"mode": "icm", "icm_objective": "class", "icm_sweeps": 2, "min_sum": True},
        {"mode": "oracle", "envelope": "remove_gates"},
    ):
        loaded = load_config(config_dict(**decoder))
        assert load_config(loaded.to_dict()) == loaded
    assert pickle.loads(pickle.dumps(relay)) == relay


@pytest.mark.parametrize(
    ("decoder", "key", "reason"),
    [
        ({"mode": "oracle", "iterations": 10}, "iterations", "not used by mode 'oracle'"),
        ({"mode": "icm", "relay_legs": 3}, "relay_legs", "not used by mode 'icm'"),
        ({"relay_seed": 1}, "relay_seed", "not used by mode 'belief_matching'"),
        ({"mode": "relay", "exactly_one": False}, "exactly_one", "not used by mode 'relay'"),
        ({"exactly_one": False, "unflagged_factors": True}, "unflagged_factors", "exactly_one"),
        ({"min_sum_alpha": 0.5}, "min_sum_alpha", "min_sum = true"),
        ({"iterations": 0}, "iterations", ">= 1"),
        ({"damping": 1.0}, "damping", "0 <= damping < 1"),
        ({"min_sum": True, "min_sum_alpha": 0.0}, "min_sum_alpha", "0 < min_sum_alpha"),
        ({"mode": "relay", "gamma_min": 0.6}, "gamma_min", "gamma_max"),
        ({"edge_weight": "log"}, "edge_weight", "must be one of"),
        ({"mode": "relai"}, "mode", "did you mean 'relay'"),
        ({"matching_detectors": []}, "matching_detectors", "single basis"),
        ({"matching_detectors": ["Z_0", "X_0"]}, "matching_detectors", "single basis"),
        ({"matching_detectors": ["X_0"]}, "matching_detectors", "selects no Z detectors"),
        ({"matching_detectors": ["Z_1"]}, "matching_detectors[0]", "no patch 1"),
        ({"detectors": ["X_0"]}, "matching_detectors", "not among the decoder's detectors"),
    ],
)
def test_config_rejects(decoder: dict[str, Any], key: str, reason: str) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(config_dict(**decoder))
    assert info.value.key == f"decoders.bp.{key}" and reason in info.value.reason


def test_config_matching_detectors_within_the_filter() -> None:
    cfg = load_config(config_dict(detectors=["Z_0"], matching_detectors=["Z_0"]))
    assert cfg.decoders["bp"].detectors == ("Z_0",)


def test_enumerating_modes_warn_on_long_loss_schedules() -> None:
    raw = config_dict(mode="relay")
    raw["code"] = {"variant": "MIDSWAP"}  # fixed CNOT orders
    with pytest.warns(ConfigWarning, match="enumerates the row patterns"):
        load_config(raw)
    raw["decoders"]["bp"] = {"type": "envelope_bp"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_config(raw)


@pytest.mark.parametrize(
    "decoder",
    [{"mode": "relay"}, {"mode": "relay", "detectors": ["Z_0"]}, {"mode": "icm"}],
    ids=["relay", "relay-Z_0", "icm"],
)
@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize(
    "orders",
    [{}, {"x_order": ["N0", "N3"], "z_order": ["Z0", "Z3"]}],
    ids=["fixed", "alternating"],
)
def test_pattern_limit_warning_agrees_with_prepare(
    orders: dict[str, Any], d: int, decoder: dict[str, Any]
) -> None:
    """The loader warns exactly when preparing the decoder fails with PatternLimitError."""
    raw = config_dict(**decoder)
    raw["code"] = {"variant": "MIDSWAP", **orders}
    raw["sweep"]["distances"] = [d]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = load_config(raw)
    warned = any("Envelope-BP mode" in str(w.message) for w in caught)
    (point,) = cfg.points()
    bp_cfg = cfg.decoders["bp"]
    assert isinstance(bp_cfg, EnvelopeBPConfig)
    b = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    try:
        prepare(LossProblem.build(b, bp_cfg.detectors, ""), bp_cfg)
        refused = False
    except PatternLimitError:
        refused = True
    assert warned == refused


# --------------------------------------------------------------------------------------------
# Prepared decoder and session
# --------------------------------------------------------------------------------------------


def test_registry_and_pickling() -> None:
    cfg = EnvelopeBPConfig()
    prep = prepare_decoder(problem(), cfg)
    assert isinstance(prep, PreparedEnvelopeBP) and prep.kind == "matching"
    assert not prep.needs_loss_patterns
    assert prepared(mode=EnvelopeBPMode.ORACLE).needs_loss_patterns
    clone = pickle.loads(pickle.dumps(prep))
    assert isinstance(clone, PreparedEnvelopeBP) and clone.config == cfg
    batch = shots()
    np.testing.assert_array_equal(clone.open().decode(batch).pred, prep.open().decode(batch).pred)
    with pytest.raises(ValueError, match="differ from the problem"):
        prepare_decoder(problem(3, ("Z_0",)), cfg)
    with pytest.raises(ValueError, match="not all among the decoder's detectors"):
        prepare(problem(3, ("X_0",)), EnvelopeBPConfig(detectors=("X_0",)))


def test_selection_and_hard_timeouts() -> None:
    batch = shots()
    session = prepared().open()
    full = session.decode(batch)
    sel = np.array([5, 3, 400, 17, 3], dtype=np.int64)
    part = session.decode(batch, sel)
    np.testing.assert_array_equal(part.pred, full.pred[sel])
    np.testing.assert_array_equal(part.status, full.status[sel])
    np.testing.assert_array_equal(session.decode(batch, slice(10, 20)).pred, full.pred[10:20])
    killed = session.decode(batch, sel, hard_timeout=[1, 2])
    assert killed.status.tolist()[1:3] == [Status.HARD_TIMEOUT] * 2
    naive = NaiveFallback.from_problem(problem()).predict(batch.det_bool()[sel[1:3]])
    np.testing.assert_array_equal(killed.pred[1:3], naive)
    np.testing.assert_array_equal(killed.pred[[0, 3, 4]], full.pred[sel[[0, 3, 4]]])
    assert len(session.decode(batch, np.zeros(0, dtype=np.int64)).pred) == 0
    # a heartbeat before every decoded shot (selection positions): not for a killed one or one
    # whose matching syndrome is quiet
    seen: list[int] = []
    session.decode(batch, slice(0, 40), hard_timeout=[0], on_shot=seen.append)
    prep = session.prepared
    det_m = batch.det_bool()[:40][:, prep.view.det_columns][:, prep.matching_columns]
    assert seen == [k for k in range(1, 40) if det_m[k].any()] and len(seen) > 10
    session.close()


ALL_MODES: list[dict[str, Any]] = [
    {},
    {"exactly_one": False},
    {"edge_weight": "llr"},
    {"unflagged_prior": True},
    {"unflagged_factors": True},
    {"damping": 0.3},
    {"min_sum": True, "min_sum_alpha": 0.8},
    {"envelope": Envelope.REMOVE_GATES},
    {"detectors": ("Z_0",)},
    {"mode": EnvelopeBPMode.Z_BELIEF_MATCHING},
    {"mode": EnvelopeBPMode.RELAY, "relay_legs": 3, "relay_iterations": 10},
    {"mode": EnvelopeBPMode.ICM},
    {"mode": EnvelopeBPMode.ICM, "icm_objective": "class", "icm_sweeps": 2},
    {"mode": EnvelopeBPMode.PRIOR_ICM},
    {"mode": EnvelopeBPMode.PRIOR_MARGINAL},
    {"mode": EnvelopeBPMode.PRIOR_MARGINAL, "edge_weight": "llr"},
    {"mode": EnvelopeBPMode.ORACLE},
]


@pytest.mark.parametrize(
    "options", ALL_MODES, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default"
)
def test_every_mode_runs(options: dict[str, Any]) -> None:
    """Every mode decodes d = 3 Mid-SWAP shots far better than Naive Matching on the same shots
    (a decoder that ignores the heralds is about as bad), and the shots the session skips
    predict 0 also when decoded: an all-zero syndrome with the shot's heralds, and a quiet
    matching syndrome where that skip applies."""
    batch = shots()
    prep = prepared(**options)
    session = prep.open()
    res = session.decode(batch)
    assert res.pred.shape == res.status.shape == (batch.num_shots,)
    assert set(res.status.tolist()) <= {Status.OK, Status.UNMATCHED}
    errors = int(np.count_nonzero(res.pred != truth(batch)))
    assert errors <= 0.7 * naive_errors(), (errors, naive_errors())
    inputs_det = batch.det_bool()[:, prep.view.det_columns].view(np.uint8)
    det_m = np.ascontiguousarray(inputs_det[:, prep.matching_columns])
    hp, hi = batch.herald_csr()

    def decoded(k: int, det: np.ndarray, det_m: np.ndarray) -> bool:
        flags = hi[hp[k] : hp[k + 1]]
        flags = flags[prep.view.has_candidate[flags]]
        lost = np.flatnonzero(_pattern_bits(batch, k))
        flip, _ = session._decode_shot(  # pyright: ignore[reportPrivateUsage]
            np.ascontiguousarray(det), det_m, flags, lost
        )
        return flip

    assert session.quiet_full
    heralded = [k for k in range(batch.num_shots) if hp[k + 1] > hp[k]][:20]
    zero, zero_m = np.zeros_like(inputs_det[0]), np.zeros_like(det_m[0])
    for k in heralded:
        assert not decoded(k, zero, zero_m)
    if session.quiet_matching:
        quiet = np.flatnonzero(~det_m.any(axis=1) & inputs_det.any(axis=1))[:10]
        for k in quiet.tolist():
            assert not decoded(k, inputs_det[k], det_m[k])
    session.close()


@cache
def naive_errors() -> int:
    """Errors of Naive Matching on the ``shots()`` batch."""
    naive = prepare_decoder(problem(3, ("Z_0",)), NaiveMatchingConfig(detectors=("Z_0",)))
    batch = shots()
    return int(np.count_nonzero(naive.open().decode(batch).pred != truth(batch)))


def _pattern_bits(batch: ShotBatch, shot: int) -> np.ndarray:
    assert batch.loss_patterns is not None
    i = shot % batch.n_patterns
    return (batch.loss_patterns[:, i >> 3] >> (i & 7)) & 1


def test_ablation_options_reach_bp(monkeypatch: pytest.MonkeyPatch) -> None:
    """``unflagged_prior``, ``unflagged_factors`` and ``damping`` change no prediction on the
    ``shots()`` batch, so check that the session passes each to BP and that BP's marginals of a
    heralded shot change."""
    static, plain = prepared(unflagged_prior=True).graph, prepared().graph
    assert static is not None and plain is not None and not np.array_equal(static.p, plain.p)
    prep = prepared(unflagged_factors=True)
    graph = prep.graph
    assert graph is not None and prep.meas_with_rows is not None
    batch = shots()
    det = batch.det_bool()[:, prep.view.det_columns].view(np.uint8)
    hp, hi = batch.herald_csr()
    k = next(k for k in range(batch.num_shots) if hp[k + 1] > hp[k] and det[k].any())
    flags = hi[hp[k] : hp[k + 1]]
    flags = flags[prep.view.has_candidate[flags]]

    def marg(damping: float = 0.0, unflagged: np.ndarray | None = None) -> np.ndarray:
        state = graph.new_state(
            prep.instance,
            flags,
            prep.cls_lp,
            prep.null_lp,
            unflagged=unflagged,
            cls_lp_u=prep.cls_lp_u,
            null_lp_u=prep.null_lp_u,
        )
        return graph.run(state, np.ascontiguousarray(det[k]), iterations=10, damping=damping).marg

    base = marg()
    assert np.abs(marg(damping=0.3) - base).max() > 1e-3
    unflagged = np.setdiff1d(prep.meas_with_rows, flags)
    assert np.abs(marg(unflagged=unflagged) - base).max() > 1e-3

    dampings: set[float] = set()
    unflagged_sizes: list[int] = []
    run, new_state = MergedGraph.run, MergedGraph.new_state

    def spy_run(self: MergedGraph, *args: Any, **kwargs: Any) -> Any:
        dampings.add(kwargs.get("damping", 0.0))
        return run(self, *args, **kwargs)

    def spy_new_state(self: MergedGraph, *args: Any, **kwargs: Any) -> Any:
        rows = kwargs.get("unflagged")
        unflagged_sizes.append(0 if rows is None else len(rows))
        return new_state(self, *args, **kwargs)

    monkeypatch.setattr(MergedGraph, "run", spy_run)
    monkeypatch.setattr(MergedGraph, "new_state", spy_new_state)
    prepared(damping=0.3).open().decode(batch, slice(0, 50))
    assert dampings == {0.3}
    prepared(unflagged_factors=True).open().decode(batch, slice(0, 50))
    assert max(unflagged_sizes) > 0


def test_relay_with_negative_gamma0_decodes_quiet_shots(monkeypatch: pytest.MonkeyPatch) -> None:
    """With ``gamma0 < 0`` leg 0 need not converge to the all-zero decision, so relay decodes
    the shots with an all-zero syndrome instead of predicting 0."""
    batch = shots()
    quiet = np.flatnonzero(~batch.det_bool().any(axis=1))
    assert len(quiet)
    calls: list[int] = []
    decode_shot = EnvelopeBPSession._decode_shot  # pyright: ignore[reportPrivateUsage]

    def spy(self: EnvelopeBPSession, *args: Any) -> tuple[bool, bool]:
        calls.append(1)
        return decode_shot(self, *args)

    monkeypatch.setattr(EnvelopeBPSession, "_decode_shot", spy)
    for gamma0, decoded in ((0.0, 0), (-1.0, len(quiet))):
        calls.clear()
        options = {"relay_legs": 2, "relay_iterations": 10, "gamma0": gamma0}
        session = prepared(mode=EnvelopeBPMode.RELAY, **options).open()
        assert session.quiet_full == (gamma0 >= 0)
        session.decode(batch, quiet)
        assert len(calls) == decoded


def test_pure_loss_paths() -> None:
    """Without Pauli noise no envelope row coincides with a mechanism: merged BP adds a
    ``P_ABSENT`` variable per row, the class searches pay the used rows as patterns only (no
    mechanism to pay them as), and the prior-marginal matching meets syndromes without a perfect
    matching (``UNMATCHED``, prediction 0)."""
    full, batch = pure_loss()
    obs = truth(batch)
    default = prepare(full, EnvelopeBPConfig())
    assert default.graph is not None and default.graph.num_added > 0
    icm = prepare(full, EnvelopeBPConfig(mode=EnvelopeBPMode.ICM))
    assert icm.zgraph is not None and (icm.zgraph.env_pauli < 0).any()
    naive = prepare_decoder(
        LossProblem.build(full.bundle, ("Z_0",), ""), NaiveMatchingConfig(detectors=("Z_0",))
    )
    bound = 0.5 * np.count_nonzero(naive.open().decode(batch).pred != obs)
    for prep in (default, icm, prepare(full, EnvelopeBPConfig(mode=EnvelopeBPMode.PRIOR_ICM))):
        res = prep.open().decode(batch)
        assert np.count_nonzero(res.pred != obs) < bound
    res = prepare(full, EnvelopeBPConfig(mode=EnvelopeBPMode.PRIOR_MARGINAL)).open().decode(batch)
    unmatched = res.status == Status.UNMATCHED
    assert unmatched.any() and not res.pred[unmatched].any()


def test_oracle_needs_the_loss_patterns() -> None:
    batch = shots()
    plain = dataclasses.replace(batch, loss_patterns=None)
    session = prepared(mode=EnvelopeBPMode.ORACLE).open()
    with pytest.raises(ValueError, match="return_patterns=True"):
        session.decode(plain)


def test_relay_seeding_depends_on_the_shot_only() -> None:
    batch = shots()
    syndrome = batch.det_bool()[0].view(np.uint8)
    flags = np.array([3, 9], np.int32)
    a = relay_rng(4, syndrome, flags).uniform(size=5)
    np.testing.assert_array_equal(a, relay_rng(4, syndrome.copy(), flags.copy()).uniform(size=5))
    assert not np.array_equal(a, relay_rng(5, syndrome, flags).uniform(size=5))
    assert not np.array_equal(a, relay_rng(4, syndrome, flags[:1]).uniform(size=5))
    session = prepared(mode=EnvelopeBPMode.RELAY, relay_legs=3, relay_iterations=10).open()
    full = session.decode(batch).pred
    for chunk in (np.arange(7, 40), np.arange(500, 520), np.array([11, 3, 250])):
        np.testing.assert_array_equal(session.decode(batch, chunk).pred, full[chunk])


def test_envelope_bp_beats_naive_matching_at_d3() -> None:
    """Paired on the same shots: Envelope-BP (default) has a low error rate and fewer errors
    than Naive Matching."""
    batch = shots(3, 1000, 2, seed=21)
    obs = truth(batch)
    ebp = prepared().open().decode(batch).pred != obs
    naive = prepare_decoder(problem(3, ("Z_0",)), NaiveMatchingConfig(detectors=("Z_0",)))
    nm = naive.open().decode(batch).pred != obs
    assert ebp.mean() < 0.1
    assert ebp.sum() < nm.sum() and (nm & ~ebp).sum() > 2 * (ebp & ~nm).sum()


@pytest.mark.slow
def test_envelope_bp_beats_envelope_matching_at_d5() -> None:
    """d = 5, 80 % loss: Envelope-BP and its X+Z information beat Envelope-Matching with default
    weights, and the oracle (true classes on the Z graph) beats Envelope-Matching too."""
    from atomloss.config import EnvelopeMatchingConfig

    batch = shots(5, 3000, 2, seed=9)
    obs = truth(batch)
    em = prepare_decoder(problem(5, ("Z_0",)), EnvelopeMatchingConfig(detectors=("Z_0",)))
    em_err = em.open().decode(batch).pred != obs
    for mode in (EnvelopeBPMode.BELIEF_MATCHING, EnvelopeBPMode.ORACLE):
        err = prepare(problem(5), EnvelopeBPConfig(mode=mode)).open().decode(batch).pred != obs
        assert err.sum() < 0.9 * em_err.sum(), (mode, err.sum(), em_err.sum())


# --------------------------------------------------------------------------------------------
# Engine: the oracle mode makes the workers sample the true loss patterns
# --------------------------------------------------------------------------------------------


def test_return_patterns_keeps_the_sampled_bits() -> None:
    sampler = LossSampler(bundle().circuit, NOISE.herald_flip)
    a = sampler.sample(200, 2, 77, return_patterns=True)
    b = sampler.sample(200, 2, 77)
    assert a.loss_patterns is not None and b.loss_patterns is None
    for name in ("det", "obs", "herald"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


@dataclasses.dataclass
class Result:
    pred: np.ndarray
    status: np.ndarray
    seconds: float


def test_worker_samples_patterns_when_a_decoder_needs_them() -> None:
    from atomloss.sim.tasks import PointContext, Task
    from atomloss.sim.worker import WorkerOptions, WorkerState

    seen: list[bool] = []

    class Session:
        def decode(self, batch: ShotBatch, shots: Any = None, **_: Any) -> Result:
            seen.append(batch.loss_patterns is not None)
            idx = np.arange(batch.num_shots) if shots is None else np.arange(batch.num_shots)[shots]
            return Result(batch.det_bool()[idx, 0], np.zeros(len(idx), np.uint8), 0.0)

        def close(self) -> None:
            pass

    class Prepared:
        kind = "matching"

        def open(self) -> Session:
            return Session()

    results = []
    for flag in (False, True):
        ctx = PointContext(
            pid=0,
            d=3,
            p=P,
            p_index=0,
            bundle=bundle(),
            seed=3,
            m=2,
            patterns=load_config(config_dict()).sampling.patterns,
            herald_flip=NOISE.herald_flip,
            pauli_free=False,
            decoders={"a": Prepared()},  # type: ignore[dict-item]
            obs_index={"a": 0},
            kinds={"a": "matching"},
            loss_patterns=flag,
        )
        worker = WorkerState(0, {0: ctx}, None, WorkerOptions())
        results.append(
            worker.run(Task(seq=1, pid=0, loop=0, block=0, n_block=64, lo=0, hi=64, labels=("a",)))
        )
    assert seen == [False, True]
    assert results[0].decoders["a"].fail == results[1].decoders["a"].fail


def test_engine_runs_the_oracle_mode(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A run with the oracle mode completes (its session raises without the patterns), its
    statistics pair with Naive Matching's, and the oracle is the better decoder."""
    from atomloss.sim.engine import EngineOptions, run_config

    monkeypatch.setenv("ATOMLOSS_CACHE_DIR", str(tmp_path / "cache"))
    raw = config_dict(mode="oracle")
    raw["decoders"]["naive"] = {"type": "naive_matching", "detectors": ["Z_0"]}
    raw["sampling"] = {"seed": 4, "shots_per_pattern": 2, "block_patterns": 128}
    raw["stopping"] = {"min_errors": 0, "first_loop_shots": 2000, "max_shots": 2000}
    cfg = load_config(raw)
    options = EngineOptions(progress_seconds=3600.0, poll_seconds=0.05)
    result = run_config(cfg, config_path=None, out=tmp_path / "o.json", workers=2, options=options)
    assert result.status == "done"
    pt = result.points[0]
    bp, naive = pt.decoders["bp"], pt.decoders["naive"]
    assert bp.shots == naive.shots == 2000
    assert bp.errors < naive.errors
    (pair,) = pt.paired.values()
    assert pair.shots == 2000


def test_numba_loads_only_with_envelope_bp() -> None:
    """The registry and the other decoders never load numba; the Envelope-BP package does."""
    import subprocess
    import sys

    def loaded(modules: str) -> str:
        code = f"import sys, {modules}; print('numba' in sys.modules)"
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    light = "atomloss.decoders, atomloss.decoders.registry, atomloss.decoders.envelope_matching"
    assert loaded(light) == "False"
    assert loaded("atomloss.decoders.envelope_bp") == "True"
