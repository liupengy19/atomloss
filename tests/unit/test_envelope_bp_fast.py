"""atomloss.decoders.envelope_bp.fastbp: the fast merged kernel (``kernel = "fast"``).

Its factors equal ``build_attachments``; its mixture messages equal brute force (sum-product
marginals and, for ``factor_rule = "max_product"``, max-marginals), also through the log-domain
fallback; it is exact on trees and forests in both schedules; on real d = 3 instances its
sum-product and min-sum runs equal the reference kernel (also with the ablation options); the
averaged and damped outputs follow their definitions; the config fields are validated and left
out of the normalized table at their defaults; and every variant decodes end to end."""

from __future__ import annotations

import itertools
import math
import pickle
from typing import Any

import numpy as np
import pytest
from test_envelope_bp import (
    CHAIN,
    FOREST,
    Toy,
    brute_force_mixture,
    config_dict,
    problem,
    random_factor,
    shots,
    truth,
)

from atomloss.config import ConfigError, EnvelopeBPConfig, load_config
from atomloss.config.enums import EnvelopeBPMode
from atomloss.decoders.base import shot_inputs
from atomloss.decoders.envelope_bp import prepare
from atomloss.decoders.envelope_bp.bp import LLR_CLIP, build_attachments
from atomloss.decoders.envelope_bp.fastbp import (
    FastBP,
    FastOptions,
    factor_messages,
    factor_messages_log,
)
from atomloss.decoders.envelope_bp.merged import MergedGraph, or_relaxed_prior

# --------------------------------------------------------------------------------------------
# Mixture factors
# --------------------------------------------------------------------------------------------


def brute_force_max_marginals(
    priors: np.ndarray, member: np.ndarray, row_llr: np.ndarray
) -> np.ndarray:
    """Max-product factor-to-row LLRs of ``max_c pi_c prod_h phi_ch(f_h)`` by enumeration of the
    class and every row pattern."""
    ncls, nrow = member.shape
    p0 = 1.0 / (1.0 + np.exp(-row_llr))
    best = np.zeros((nrow, 2))
    for c in range(ncls):
        for f in itertools.product([0, 1], repeat=nrow):
            psi = priors[c] * math.prod(
                0.5 if member[c, h] else float(f[h] == 0) for h in range(nrow)
            )
            incoming = [p0[h] if f[h] == 0 else 1 - p0[h] for h in range(nrow)]
            for g in range(nrow):
                val = psi * math.prod(incoming[h] for h in range(nrow) if h != g)
                best[g, f[g]] = max(best[g, f[g]], val)
    with np.errstate(divide="ignore"):
        return np.minimum(np.log(best[:, 0] / best[:, 1]), LLR_CLIP)


@pytest.mark.parametrize("seed", range(20))
def test_factor_messages_match_brute_force(seed: int) -> None:
    member, priors, row_llr = random_factor(seed)
    exact, _ = brute_force_mixture(priors, member, row_llr)
    for fn in (factor_messages, factor_messages_log):
        np.testing.assert_allclose(fn(priors, member, row_llr), exact, rtol=1e-10, atol=1e-10)
        mp = fn(priors, member, row_llr, max_product=True)
        np.testing.assert_allclose(
            mp, brute_force_max_marginals(priors, member, row_llr), rtol=1e-10, atol=1e-10
        )
        assert (mp >= 0).all()


def test_factor_messages_at_the_clip() -> None:
    """Saturated inputs and impossible classes: the linear path, the log path and brute force
    agree, and a row no possible class contains gets the clip."""
    rng = np.random.default_rng(3)
    for _ in range(30):
        member, priors, _ = random_factor(int(rng.integers(1000)))
        row_llr = rng.choice([-LLR_CLIP, -12.0, 0.0, 9.0, LLR_CLIP], member.shape[1])
        exact, _ = brute_force_mixture(priors, member, row_llr)
        exact = np.minimum(exact, LLR_CLIP)
        np.testing.assert_allclose(factor_messages(priors, member, row_llr), exact, atol=1e-9)
        np.testing.assert_allclose(factor_messages_log(priors, member, row_llr), exact, atol=1e-9)
        for mp in (False, True):
            np.testing.assert_allclose(
                factor_messages(priors, member, row_llr, max_product=mp),
                factor_messages_log(priors, member, row_llr, max_product=mp),
                atol=1e-9,
            )
    member = np.array([[0, 0], [1, 0]], np.uint8)  # row 1 belongs to no class
    out = factor_messages(np.array([0.5, 0.5]), member, np.zeros(2))
    assert out[1] == pytest.approx(LLR_CLIP)


# --------------------------------------------------------------------------------------------
# Toy graphs: exactness
# --------------------------------------------------------------------------------------------


class _Tables:
    """Class tables of a Toy: factor f is measurement f, its rows are fresh row ids."""

    def __init__(self, toy: Toy) -> None:
        i32 = np.int32
        meas_row_ptr, meas_rows, meas_class_ptr, class_row_ptr, class_rows = [0], [], [0], [0], []
        env_var: list[int] = []
        for rows, classes in toy.factors:
            ids = list(range(len(env_var), len(env_var) + len(rows)))
            env_var += rows
            meas_rows += ids
            meas_row_ptr.append(len(meas_rows))
            for c in classes[1:]:  # slot 0 is the null class
                class_rows += [ids[i] for i, b in enumerate(c) if b]
                class_row_ptr.append(len(class_rows))
            meas_class_ptr.append(len(class_row_ptr) - 1)
        self.meas_row_ptr = np.array(meas_row_ptr, i32)
        self.meas_rows = np.array(meas_rows, i32)
        self.meas_class_ptr = np.array(meas_class_ptr, i32)
        self.class_row_ptr = np.array(class_row_ptr, i32)
        self.class_rows = np.array(class_rows, i32)
        self.env_var = np.array(env_var, i32)


def toy_fast(
    toy: Toy, p: np.ndarray, cls_pri: list[np.ndarray], options: FastOptions
) -> tuple[FastBP, np.ndarray]:
    """(FastBP on the toy, int32 heralded measurements = every factor)."""
    a = toy.arrays(cls_pri)
    tables = _Tables(toy)
    graph = MergedGraph(
        num_detectors=toy.num_detectors,
        var_ptr=a["var_ptr"],
        var_det=a["var_det"],
        obs=np.zeros(len(p), np.uint8),
        p=p,
        prior_llr=np.log((1 - p) / p),
        env_var=tables.env_var,
        num_added=0,
        chk_ptr=a["chk_ptr"],
        chk_edge=a["chk_edge"],
        edge_var=a["edge_var"],
    )
    cls_lp = np.log(np.concatenate([x[1:] for x in cls_pri]))
    null_lp = np.log(np.array([x[0] for x in cls_pri]))
    fast = FastBP(graph, tables, options, cls_lp, null_lp)
    return fast, np.arange(len(toy.factors), dtype=np.int32)


@pytest.mark.parametrize("layered", [False, True])
def test_fast_bp_exact_on_a_tree_and_a_forest(layered: bool) -> None:
    """Sum-product checks and factors: ``diameter`` iterations equal enumeration, in both
    schedules (the min-sum checks are exact on a chain: every check has degree <= 2)."""
    rng = np.random.default_rng(11)
    for toy, n in ((CHAIN, 5), (FOREST, 20)):
        diameter = toy.diameter()
        for _ in range(n):
            p = rng.uniform(0.01, 0.45, len(toy.var_dets))
            pri = [rng.dirichlet(np.ones(len(cl))) for _, cl in toy.factors]
            syndrome = rng.integers(0, 2, toy.num_detectors).astype(np.uint8)
            ey, _ = toy.exact(p, pri, syndrome)
            for min_sum in (False, True) if toy is CHAIN else (False,):
                opt = FastOptions(
                    iterations=diameter, layered=layered, min_sum=min_sum, stop_on_converge=False
                )
                fast, flags = toy_fast(toy, p, pri, opt)
                res = fast.run(flags, syndrome)
                np.testing.assert_allclose(1 / (1 + np.exp(res.marg)), ey, atol=1e-12)
                assert res.iterations == diameter


def test_attach_matches_build_attachments() -> None:
    """The workspace factors of random heralds (and unheralded measurements) are those of
    ``bp.build_attachments`` on a d = 3 instance, slot priors exponentiated."""
    prep = prepare(problem(3), EnvelopeBPConfig(unflagged_factors=True))
    graph, inst = prep.graph, prep.instance
    assert graph is not None and prep.cls_lp_u is not None and prep.null_lp_u is not None
    fast = FastBP(
        graph,
        inst,
        FastOptions(),
        prep.cls_lp,
        prep.null_lp,
        cls_lp_u=prep.cls_lp_u,
        null_lp_u=prep.null_lp_u,
    )
    rng = np.random.default_rng(0)
    with_rows = np.flatnonzero(np.diff(inst.meas_row_ptr) > 0).astype(np.int32)
    for _ in range(20):
        perm = rng.permutation(with_rows)
        k = int(rng.integers(0, 12))
        flags, unflagged = np.sort(perm[:k]), perm[k : k + int(rng.integers(0, 5))]
        n_fac, rows, n_att = fast.attach(flags, unflagged)
        ref = build_attachments(
            np.concatenate([flags, unflagged]).astype(np.int32),
            len(flags),
            graph.num_var,
            graph.env_var,
            inst.meas_row_ptr,
            inst.meas_rows,
            inst.meas_class_ptr,
            inst.class_row_ptr,
            inst.class_rows,
            prep.cls_lp,
            prep.null_lp,
            prep.cls_lp_u,
            prep.null_lp_u,
        )
        fac_row_ptr, row_var, fac_cls_ptr, _, member, mem_ptr, slot_lp, att_ptr, att_row = ref
        f_row, f_cls, f_mem, f_mptr, f_slot, att_vars, f_att_ptr, f_att_row = fast._fac  # pyright: ignore[reportPrivateUsage]
        assert n_fac == len(flags) + len(unflagged) and rows == len(row_var)
        np.testing.assert_array_equal(f_row[: n_fac + 1], fac_row_ptr)
        np.testing.assert_array_equal(f_cls[: n_fac + 1], fac_cls_ptr)
        n_slot = int(fac_cls_ptr[-1])
        np.testing.assert_array_equal(f_mptr[: n_slot + 1], mem_ptr)
        np.testing.assert_array_equal(f_mem[: len(member)], member)
        np.testing.assert_allclose(f_slot[:n_slot], np.exp(slot_lp), rtol=1e-15)
        assert sorted(att_vars[:n_att].tolist()) == np.flatnonzero(np.diff(att_ptr)).tolist()
        for a in range(n_att):
            v = int(att_vars[a])
            mine = f_att_row[f_att_ptr[a] : f_att_ptr[a + 1]].tolist()
            assert mine == att_row[att_ptr[v] : att_ptr[v + 1]].tolist()


# --------------------------------------------------------------------------------------------
# Real instances: equal to the reference kernel
# --------------------------------------------------------------------------------------------


def _shots_of(prep: Any, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    batch = shots()
    inputs = shot_inputs(prep.view, batch)
    det = inputs.det.view(np.uint8)
    return [(inputs.heralds(k, candidates_only=True), det[k]) for k in range(n)]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"min_sum": True},
        {"min_sum": True, "min_sum_alpha": 0.8},
        {"damping": 0.3},
        {"unflagged_factors": True},
        {"exactly_one": False},
        {"unflagged_prior": True},
        {"average_from": 4},
        {"min_sum": True, "average_from": 3},
        {"iterations": 14, "average_from": 5, "damping": 0.3},
    ],
    ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "sum_product",
)
def test_fast_flooding_equals_the_reference(options: dict[str, Any]) -> None:
    """Flooding, 10 iterations (or ``iterations``): the fast kernel's marginals, averaged ones
    included (``average_from``, which both kernels implement), equal ``MergedGraph.run`` on 120
    d = 3 shots (sum-product to 1e-9: the arithmetic differs; min-sum to 1e-11), with the same
    first converged iteration."""
    cfg = EnvelopeBPConfig(**options)
    prep = prepare(problem(3), cfg)
    fcfg = EnvelopeBPConfig(**options, kernel="fast")
    session = prepare(problem(3), fcfg).open()
    fast = session.fast
    graph, inst = prep.graph, prep.instance
    assert fast is not None and graph is not None
    tol = 1e-11 if cfg.min_sum else 1e-9
    worst = 0.0
    for flags, det in _shots_of(prep, 120):
        unflagged = prior = None
        if cfg.unflagged_factors:
            assert prep.meas_with_rows is not None
            unflagged = np.setdiff1d(prep.meas_with_rows, flags, assume_unique=True)
        if cfg.exactly_one:
            state = graph.new_state(
                inst,
                flags,
                prep.cls_lp,
                prep.null_lp,
                unflagged=unflagged,
                cls_lp_u=prep.cls_lp_u,
                null_lp_u=prep.null_lp_u,
            )
        else:
            assert prep.row_q is not None
            prior = or_relaxed_prior(graph, inst, flags, prep.row_q)
            state = graph.new_state(inst, flags[:0], prep.cls_lp, prep.null_lp, prior_llr=prior)
        ref = graph.run(
            state,
            det,
            iterations=cfg.iterations,
            min_sum=cfg.min_sum,
            alpha=cfg.min_sum_alpha,
            damping=cfg.damping,
            prior_llr=prior,
            average_from=cfg.average_from,
        )
        res = fast.run(
            flags if cfg.exactly_one else flags[:0], det, unflagged=unflagged, prior_llr=prior
        )
        worst = max(worst, float(np.abs(res.marg - ref.marg).max()))
        assert res.converged == ref.converged
    assert worst < tol, worst


def test_average_and_damping_follow_their_definitions() -> None:
    """``average_from = k`` is the mean of the marginals of runs with k..N iterations (no early
    stop). One flooding iteration from zero messages with check damping d gives the marginal
    ``i + (1 - d) s`` (intrinsic i, check sum s), so it is linear in d."""
    prep = prepare(problem(3), EnvelopeBPConfig())
    graph, inst = prep.graph, prep.instance
    assert graph is not None
    for flags, det in _shots_of(prep, 15):
        for min_sum, layered in itertools.product((False, True), repeat=2):
            base = {"min_sum": min_sum, "layered": layered, "stop_on_converge": False}

            def run(**kw: Any) -> np.ndarray:
                opt = FastOptions(**{**base, **kw})  # noqa: B023
                fast = FastBP(graph, inst, opt, prep.cls_lp, prep.null_lp)
                return fast.run(flags, det).marg.copy()  # noqa: B023

            stepped = [run(iterations=n) for n in range(1, 7)]
            np.testing.assert_allclose(
                run(iterations=6, average_from=3), np.mean(stepped[2:], axis=0), atol=1e-9
            )
            np.testing.assert_allclose(run(iterations=6, average_from=6), stepped[5], atol=1e-12)
            if not layered:
                plain = stepped[0]
                quarter, half = (run(iterations=1, check_damping=d) for d in (0.25, 0.5))
                np.testing.assert_allclose(2 * (plain - quarter), plain - half, atol=1e-9)
                assert np.abs(plain - half).max() > 0.1


def test_options_change_the_messages() -> None:
    """The schedule, the factor rule, the offset and the averaging each change the marginals of
    a heralded shot, and the min-sum offset 0 / check damping 0 are the plain kernels."""
    prep = prepare(problem(3), EnvelopeBPConfig())
    graph, inst = prep.graph, prep.instance
    assert graph is not None
    flags, det = next((f, d) for f, d in _shots_of(prep, 300) if len(f) >= 3 and d.sum() >= 4)

    def marg(**kw: Any) -> np.ndarray:
        opt = FastOptions(**{"stop_on_converge": False, **kw})
        return FastBP(graph, inst, opt, prep.cls_lp, prep.null_lp).run(flags, det).marg.copy()

    base = marg()
    for kw in (
        {"layered": True},
        {"max_product": True},
        {"average_from": 5},
        {"check_damping": 0.3},
    ):
        assert np.abs(marg(**kw) - base).max() > 1e-3, kw
    ms = marg(min_sum=True, alpha=0.8)
    assert np.abs(marg(min_sum=True, alpha=0.8, offset=0.3) - ms).max() > 1e-3
    np.testing.assert_array_equal(marg(min_sum=True, alpha=0.8, offset=0.0), ms)


# --------------------------------------------------------------------------------------------
# Config and session
# --------------------------------------------------------------------------------------------


def test_config_fields() -> None:
    default = EnvelopeBPConfig().to_dict()
    for key in ("kernel", "schedule", "factor_rule", "min_sum_offset", "check_damping"):
        assert key not in default
    cfg = EnvelopeBPConfig(
        kernel="fast",
        schedule="layered",
        factor_rule="max_product",
        min_sum=True,
        min_sum_alpha=0.8,
        min_sum_offset=0.25,
        check_damping=0.2,
        average_from=4,
    )
    table = cfg.to_dict()
    assert table["kernel"] == "fast" and table["average_from"] == 4
    loaded = load_config(config_dict(**{k: v for k, v in table.items() if k != "type"}))
    assert loaded.decoders["bp"] == cfg and load_config(loaded.to_dict()) == loaded
    opt = FastOptions.from_config(cfg)
    assert opt.layered and opt.max_product and opt.offset == 0.25 and opt.average_from == 4
    assert EnvelopeBPConfig(kernel="fast").to_dict()["kernel"] == "fast"


@pytest.mark.parametrize(
    ("decoder", "key", "reason"),
    [
        ({"schedule": "layered"}, "schedule", 'kernel = "fast"'),
        ({"factor_rule": "max_product"}, "factor_rule", 'kernel = "fast"'),
        ({"mode": "relay", "average_from": 2}, "average_from", "not used by mode 'relay'"),
        ({"check_damping": 0.1}, "check_damping", 'kernel = "fast"'),
        ({"kernel": "fast", "min_sum_offset": 0.5}, "min_sum_offset", "min_sum = true"),
        ({"kernel": "fast", "average_from": 11}, "average_from", "[0, 10]"),
        ({"kernel": "fast", "check_damping": 1.0}, "check_damping", "check_damping < 1"),
        ({"kernel": "gpu"}, "kernel", "'reference', 'fast'"),
        ({"kernel": "fast", "schedule": "serial"}, "schedule", "'flooding', 'layered'"),
        ({"mode": "relay", "kernel": "fast"}, "kernel", "not used by mode 'relay'"),
        ({"mode": "icm", "schedule": "layered"}, "schedule", "not used by mode 'icm'"),
    ],
)
def test_config_rejects(decoder: dict[str, Any], key: str, reason: str) -> None:
    with pytest.raises(ConfigError) as info:
        load_config(config_dict(**decoder))
    assert info.value.key == f"decoders.bp.{key}" and reason in info.value.reason


FAST_VARIANTS: list[dict[str, Any]] = [
    {},
    {"schedule": "layered", "iterations": 5},
    {"min_sum": True, "min_sum_alpha": 0.8, "schedule": "layered", "iterations": 5},
    {"min_sum": True, "factor_rule": "max_product", "schedule": "layered", "iterations": 3},
    {"factor_rule": "max_product"},
    {"average_from": 3},
    {"min_sum": True, "min_sum_offset": 0.3, "check_damping": 0.3},
    {"damping": 0.3, "check_damping": 0.3},
    {"exactly_one": False},
    {"unflagged_factors": True},
    {"edge_weight": "llr"},
    {"mode": EnvelopeBPMode.Z_BELIEF_MATCHING},
]


@pytest.mark.parametrize(
    "options", FAST_VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "fast"
)
def test_fast_variants_decode(options: dict[str, Any]) -> None:
    """Every variant decodes d = 3 shots within a few errors of the reference sum-product
    decoder; the fast sum-product flooding decoder makes the same predictions as the
    reference; the prepared decoder pickles."""
    batch = shots()
    ref_opts = {k: v for k, v in options.items() if k in ("mode", "exactly_one", "edge_weight")}
    ref = prepare(problem(3), EnvelopeBPConfig(**ref_opts)).open().decode(batch).pred
    prep = prepare(problem(3), EnvelopeBPConfig(kernel="fast", **options))
    prep = pickle.loads(pickle.dumps(prep))
    session = prep.open()
    assert session.fast is not None
    res = session.decode(batch)
    errors, ref_errors = (int(np.count_nonzero(x != truth(batch))) for x in (res.pred, ref))
    assert errors <= ref_errors + max(4, ref_errors // 4), (errors, ref_errors)
    if set(options) <= {"mode", "exactly_one", "edge_weight"}:  # sum-product flooding
        np.testing.assert_array_equal(res.pred, ref)


def test_parallel_flooding_is_bit_identical() -> None:
    """``threads > 1`` runs the flooding check pass in parallel with the per-variable sums in the
    serial order: the marginals are bit-identical (sum-product, min-sum, averaged, damped); the
    layered schedule stays serial."""
    prep = prepare(problem(3), EnvelopeBPConfig())
    graph, inst = prep.graph, prep.instance
    assert graph is not None
    for kw in (
        {},
        {"min_sum": True, "alpha": 0.8},
        {"average_from": 4, "check_damping": 0.2},
        {"min_sum": True, "offset": 0.1, "max_product": True},
    ):
        serial = FastBP(graph, inst, FastOptions(**kw), prep.cls_lp, prep.null_lp)
        par = FastBP(graph, inst, FastOptions(**kw, threads=2), prep.cls_lp, prep.null_lp)
        for flags, det in _shots_of(prep, 40):
            a, b = serial.run(flags, det), par.run(flags, det)
            np.testing.assert_array_equal(a.marg, b.marg)
            assert (a.converged, a.iterations) == (b.converged, b.iterations)
    with pytest.raises(ValueError, match="flooding"):
        FastOptions(layered=True, threads=2)


def test_average_keeps_converged_marginals() -> None:
    """With the early stop, a shot whose BP converges keeps the converged iteration's marginals
    (also after an unconverged shot left a partial average); otherwise it gets the mean of
    iterations k.. (the rule of the reference kernel's ``average_from``)."""
    prep = prepare(problem(3), EnvelopeBPConfig())
    graph, inst = prep.graph, prep.instance
    assert graph is not None
    seen = {True: 0, False: 0}
    for min_sum in (False, True):
        plain = FastBP(graph, inst, FastOptions(min_sum=min_sum), prep.cls_lp, prep.null_lp)
        avg = FastBP(
            graph, inst, FastOptions(min_sum=min_sum, average_from=2), prep.cls_lp, prep.null_lp
        )
        for flags, det in _shots_of(prep, 80):
            a = plain.run(flags, det)
            b = avg.run(flags, det)
            assert (a.converged, a.iterations) == (b.converged, b.iterations)
            if a.converged >= 0:
                np.testing.assert_array_equal(a.marg, b.marg)
            else:
                stepped = []
                for n in range(2, 11):
                    opt = FastOptions(min_sum=min_sum, iterations=n, stop_on_converge=False)
                    one = FastBP(graph, inst, opt, prep.cls_lp, prep.null_lp)
                    stepped.append(one.run(flags, det).marg.copy())
                np.testing.assert_allclose(b.marg, np.mean(stepped, axis=0), atol=1e-9)
            seen[a.converged >= 0] += 1
    assert seen[True] > 5 and seen[False] > 5, seen
