"""Per-shot diagnostic of the Envelope-BP class search against the Envelope-MLE joint MAP.

On the Z_0 detectors of one Mid-SWAP memory point, for every shot:

1. solve the Envelope-MLE MILP (Pauli Envelope, ``--mip-gap``, default 0) and read the pattern it
   chose for every heralded measurement;
2. map each pattern to a loss class of the graph-like Envelope-BP instance: the class with the
   fewest rows a subset of which XORs to the pattern (the null class for the empty pattern);
3. score that class choice with the class-conditioned matching of Envelope-BP
   (``zgraph.ZGraphSession.score``, objective ``"pattern"``) and compare it with the class
   searches: from the BP class argmax (``icm``), from the prior argmax (``prior_icm``) and from
   the MILP's classes.

The ``"pattern"`` objective is Envelope-MLE-like, not the MILP's objective: its ``-ln P(pattern)``
uses Envelope-BP's class priors (first loss along the path, times ``1 - herald_flip``, plus the
null class) and the graph-like matching instance, while Envelope-MLE's pattern weights
``-ln(P / sum P)`` use the independent event probabilities. ``milp_classes_cost`` is therefore
the Envelope-BP score of the MILP's class choice, not ``milp_objective``, and a search can end
below the MILP's objective.

Printed: the logical error rate of every prediction (MILP; class-conditioned matching given the
MILP's classes; BP argmax; the three searches; Envelope-BP ``belief_matching`` on all detectors
for reference), how often the matching given the MILP's classes agrees with the MILP's
prediction (the model is graph-like given the classes), how often a search ends above the cost of
the MILP's classes, the mean difference between that cost and the MILP's objective, and per shot
the mean numbers of heralds whose MILP pattern is empty (``milp_empty``, null class) or produced
by no class (``milp_no_class``, scored as the null class) and of heralds with a non-empty MILP
pattern whose class differs from the MILP's (``bp_argmax_differs``, ``icm_differs``; an empty
pattern costs the same under every class whose rows the matching leaves unused, so those heralds
are not compared, and a different class can still give the same pattern). A per-shot table is
written with ``--out FILE.csv``.

Needs gurobipy and a license (loaded on use). Shots are split over ``--workers`` forked
processes, each with its own Gurobi environment (the parent never creates one).

    uv run --offline python tools/envelope_bp_vs_mle.py --shots 200 --workers 8
    uv run --offline python tools/envelope_bp_vs_mle.py -d 5 --composition p0.0_l1.0 -p 0.02
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import multiprocessing
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

COLUMNS: list[str] = [
    "shot",
    "flags",
    "milp_empty",
    "milp_no_class",
    "truth",
    "milp_objective",
    "milp_pred",
    "milp_classes_cost",
    "milp_classes_pred",
    "bp_argmax_cost",
    "bp_argmax_pred",
    "icm_cost",
    "icm_pred",
    "prior_icm_cost",
    "prior_icm_pred",
    "milp_icm_cost",
    "milp_icm_pred",
    "belief_matching_pred",
    "bp_argmax_differs",
    "icm_differs",
    "evaluated",
]


@dataclass
class Context:
    """Everything the workers need (inherited by fork)."""

    batch: Any
    mle: Any  # PreparedEnvelopeMLE on the Z_0 detectors
    zgraph: Any  # ZGraph of the Z_0 detectors
    bp: Any  # PreparedEnvelopeBP (belief_matching, all detectors)
    mip_gap: float
    time_limit: float


_CTX: Context | None = None


def _rows_key(zgraph: Any, rows: Sequence[int]) -> tuple[frozenset[int], int]:
    dets: set[int] = set()
    obs = 0
    for r in rows:
        for x in (int(zgraph.env_u[r]), int(zgraph.env_v[r])):
            if x >= 0:
                dets ^= {x}
        obs ^= int(zgraph.inst.env_obs[r])
    return frozenset(dets), obs


def pattern_class(zgraph: Any, m: int, pattern: tuple[tuple[int, ...], bool]) -> int:
    """The class of measurement ``m`` with the fewest rows whose span holds ``pattern`` (-1 for
    the empty pattern, -2 if no class produces it)."""
    target = (frozenset(pattern[0]), int(pattern[1]))
    if target == (frozenset(), 0):
        return -1
    inst = zgraph.inst
    best: tuple[int, int] | None = None
    for c in range(int(inst.meas_class_ptr[m]), int(inst.meas_class_ptr[m + 1])):
        rows = inst.class_rows_of(c).tolist()
        if best is not None and len(rows) >= best[1]:
            continue
        for k in range(len(rows) + 1):
            if any(_rows_key(zgraph, sub) == target for sub in itertools.combinations(rows, k)):
                best = (c, len(rows))
                break
    return -2 if best is None else best[0]


def work(shots: list[int]) -> list[dict[str, Any]]:
    from atomloss.decoders.base import shot_inputs
    from atomloss.decoders.envelope_bp.zgraph import ZGraphSession
    from atomloss.decoders.envelope_mle import EnvelopeMLESession
    from atomloss.decoders.gurobi import SolverParams, solve_parity_milp

    ctx = _CTX
    assert ctx is not None
    session = EnvelopeMLESession(ctx.mle)
    params = SolverParams(time_limit=ctx.time_limit, mip_gap=ctx.mip_gap)
    zs = ZGraphSession(ctx.zgraph, objective="pattern", iterations=30)
    inputs = shot_inputs(ctx.mle.view, ctx.batch, np.asarray(shots, dtype=np.int64))
    bp_pred = ctx.bp.open().decode(ctx.batch, np.asarray(shots, dtype=np.int64)).pred
    out = []
    for k, shot in enumerate(shots):
        det = np.ascontiguousarray(inputs.det[k].view(np.uint8))
        flags = inputs.heralds(k, candidates_only=True)
        sol = solve_parity_milp(session.build(inputs, k), params, env=session.env)
        raw: list[int] = []  # pattern_class of the MILP's pattern of every herald
        if len(flags):
            assert sol.y is not None
            block = ctx.mle.patterns.block(flags)
            for g, m in enumerate(flags.tolist()):
                lo, hi = int(block.group_ptr[g]), int(block.group_ptr[g + 1])
                j = int(np.flatnonzero(sol.y[lo:hi])[0])
                pattern = ctx.mle.patterns.keys(m)[j]
                raw.append(pattern_class(ctx.zgraph, m, pattern))
        z_milp = [c if c != -2 else -1 for c in raw]
        real = [f for f, c in enumerate(raw) if c >= 0]  # a non-empty pattern that a class gives
        cost_m, pred_m = zs.score(det, flags, z_milp)
        z_bp, order = zs.bp_argmax(det, flags)
        cost_bp, pred_bp = zs.score(det, flags, z_bp)
        z_i, cost_i, pred_i, n_eval = zs.icm(det, flags, z_bp, order)
        _, cost_p, pred_p, _ = zs.icm(det, flags, zs.prior_argmax(flags))
        _, cost_mi, pred_mi, _ = zs.icm(det, flags, z_milp)
        out.append(
            {
                "shot": shot,
                "flags": len(flags),
                "milp_empty": raw.count(-1),
                "milp_no_class": raw.count(-2),
                "truth": int(inputs.obs[k]),
                "milp_objective": sol.objective,
                "milp_pred": int(bool(sol.prediction)),
                "milp_classes_cost": cost_m,
                "milp_classes_pred": pred_m,
                "bp_argmax_cost": cost_bp,
                "bp_argmax_pred": pred_bp,
                "icm_cost": cost_i,
                "icm_pred": pred_i,
                "prior_icm_cost": cost_p,
                "prior_icm_pred": pred_p,
                "milp_icm_cost": cost_mi,
                "milp_icm_pred": pred_mi,
                "belief_matching_pred": int(bp_pred[k]),
                "bp_argmax_differs": sum(z_bp[f] != raw[f] for f in real),
                "icm_differs": sum(z_i[f] != raw[f] for f in real),
                "evaluated": n_eval,
            }
        )
    session.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("-d", type=int, default=5, help="code distance (default 5)")
    ap.add_argument("-p", type=float, default=0.0131, help="physical error rate (default 0.0131)")
    ap.add_argument(
        "--composition", default="p0.2_l0.8", help="Pauli/loss mix pX_lY (default p0.2_l0.8)"
    )
    ap.add_argument("--shots", type=int, default=200, help="loss patterns (one shot each)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--mip-gap", type=float, default=0.0)
    ap.add_argument("--time-limit", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=min(8, os.process_cpu_count() or 1))
    ap.add_argument("--out", help="per-shot CSV")
    args = ap.parse_args(argv)
    try:
        import gurobipy  # noqa: F401
    except ImportError:
        print(
            "this diagnostic needs gurobipy (uv sync --extra gurobi) and a license", file=sys.stderr
        )
        return 2

    from atomloss.circuits import CircuitSpec, NoiseRates, build_circuit
    from atomloss.config import EnvelopeBPConfig, EnvelopeMLEConfig
    from atomloss.config.enums import Order, Variant
    from atomloss.decoders.envelope_bp import prepare as prepare_bp
    from atomloss.decoders.envelope_bp.build import graphlike_instance
    from atomloss.decoders.envelope_bp.zgraph import ZGraph
    from atomloss.decoders.envelope_mle import prepare as prepare_mle
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss import LossSampler
    from atomloss.plotting.names import parse_composition

    mix = parse_composition(args.composition)
    if mix is None:
        ap.error(f"--composition must look like p0.2_l0.8, got {args.composition!r}")
    x, y = mix
    pauli, loss = max(x, 1e-8) * args.p, y / 2 * args.p
    noise = NoiseRates(
        reset=pauli,
        gate1=pauli,
        gate2=pauli,
        measure=pauli,
        idle_pauli=pauli,
        loss=loss,
        idle_loss=loss,
        herald_flip=loss,
    )
    spec = CircuitSpec(
        variant=Variant.MIDSWAP, x_order=(Order.N0, Order.N3), z_order=(Order.Z0, Order.Z3)
    )
    bundle = build_circuit(spec, args.d, noise)
    zproblem = LossProblem.build(bundle, ("Z_0",), "")
    mle = prepare_mle(
        zproblem,
        EnvelopeMLEConfig(detectors=("Z_0",), mip_gap=args.mip_gap, time_limit=args.time_limit),
    )
    zgraph = ZGraph.build(graphlike_instance(zproblem, mle.envelope), null_class=True)
    bp = prepare_bp(LossProblem.build(bundle, (), ""), EnvelopeBPConfig())
    batch = LossSampler(bundle.circuit, noise.herald_flip).sample(args.shots, 1, args.seed)
    global _CTX
    _CTX = Context(batch, mle, zgraph, bp, args.mip_gap, args.time_limit)
    chunks = [list(range(i, min(args.shots, i + 10))) for i in range(0, args.shots, 10)]
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        rows = [r for part in pool.map(work, chunks) for r in part]
    truth = np.array([r["truth"] for r in rows])
    print(f"d = {args.d}, {args.composition}, p = {args.p:g}: {len(rows)} shots (Z_0 detectors)")
    for name in (
        "milp_pred",
        "milp_classes_pred",
        "bp_argmax_pred",
        "icm_pred",
        "prior_icm_pred",
        "milp_icm_pred",
        "belief_matching_pred",
    ):
        pred = np.array([r[name] for r in rows])
        print(f"  error rate {name:22s} {np.mean(pred != truth):.4f}")
    agree = np.mean([r["milp_classes_pred"] == r["milp_pred"] for r in rows])
    print(f"  matching given the MILP's classes agrees with the MILP: {agree:.4f}")
    print("  costs below: Envelope-BP's 'pattern' objective (not the MILP's objective)")
    diff = [
        r["milp_classes_cost"] - r["milp_objective"]
        for r in rows
        if math.isfinite(r["milp_classes_cost"]) and math.isfinite(r["milp_objective"])
    ]
    print(f"  mean cost of the MILP's classes - MILP objective: {np.mean(diff):.4f}")
    for name in ("bp_argmax_cost", "icm_cost", "prior_icm_cost"):
        above = np.mean([r[name] > r["milp_classes_cost"] + 1e-6 for r in rows])
        print(f"  {name:16s} above the cost of the MILP's classes: {above:.4f}")
    below = np.mean([r["milp_icm_cost"] < r["milp_classes_cost"] - 1e-6 for r in rows])
    print(f"  search from the MILP's classes finds a lower cost: {below:.4f}")
    for name, what in (
        ("milp_empty", "with an empty MILP pattern (null class)"),
        ("milp_no_class", "with a MILP pattern of no class (scored as null)"),
        ("bp_argmax_differs", "with a non-empty MILP pattern and another class (BP argmax)"),
        ("icm_differs", "with a non-empty MILP pattern and another class (icm)"),
    ):
        print(f"  mean heralds {what}: {np.mean([r[name] for r in rows]):.3f}")
    gap = [r["icm_cost"] - r["milp_classes_cost"] for r in rows if math.isfinite(r["icm_cost"])]
    print(f"  mean cost gap icm - MILP classes: {np.mean(gap):.4f}")
    if args.out:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
