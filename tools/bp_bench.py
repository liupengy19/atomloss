"""Benchmark Envelope-BP kernels end to end and by stage, on one core.

Every run prepares the production decoder (``prepare_decoder``), samples ``--patterns`` loss
patterns x 2 shots (development seed, never the test seed 1001), and reports per variant:

- end to end: ``EnvelopeBPSession.decode`` over the batch (ms/shot and ms/round, rounds = the
  circuit's rounds, 3d here), the quiet shots included as the session skips them;
- by stage, replaying the session's per-shot path with timers: ``heralds`` (the shot's heralded
  measurements), ``attach`` (the shot's factors: ``FastBP.attach`` / ``MergedGraph.new_state``),
  ``bp`` (the iterations), ``projection`` (posteriors to pair weights), ``mbuild`` (the
  PyMatching graph of the shot) and ``mdecode`` (the matching). With the session matcher of the
  in-place matching patch (``session.matcher``), ``mbuild`` is the in-place weight update of the
  session's graph (``set_edge_weights``); when the matcher cannot update in place, its whole
  decode is timed as ``match``;
- BP iterations per decoded shot and the fraction that converged before the budget.

Pin the process to one core with its SMT sibling idle (``taskset -c <core>``); the tool runs
single-threaded numba and refuses ``NUMBA_NUM_THREADS`` > 1 unless ``--threads`` asks for it.
``--threads k`` (with ``NUMBA_NUM_THREADS=k`` and k pinned cores) runs the fast kernel's flooding
check pass on k numba threads (``FastOptions.threads``; same marginals) for per-shot latency.

Points: ``--memory p0.0_l1.0`` (a composition of ``configs/envelope_bp/main``, or a config path)
with ``-d`` and optionally ``-p``; ``--transversal 1.0`` / ``0.5`` (the two-patch transversal
CNOT of ``configs/examples/transversal_cnot.toml`` at loss share eta, observable ``Z_1``, BP on
all detectors, matching on ``Z_1``). Variants are names (``--variants ref,sp_l5,ms0.8_l3``):

    ref           the reference kernel (kernel = "reference", the config's settings)
    sp_f10        fast kernel, sum-product, flooding, 10 iterations   (sp_lN: layered, N)
    ms0.8_l5      min-sum alpha 0.8, layered, 5 iterations            (msA_fN: flooding)
    mx1.0_l3      max-sum: min-sum alpha 1.0 + max-product factors, layered, 3 iterations
    sx_l5         sum-max: sum-product checks + max-product factors, layered, 5 iterations
    suffixes      _avK average_from = K, _offX min_sum_offset = X, _cdX check_damping = X

    python tools/bp_bench.py --memory p0.2_l0.8 -d 5 7 9 --variants ref,sp_l5 --patterns 300
    python tools/bp_bench.py --transversal 0.5 -p 0.005 -d 3 5 --variants ms0.8_l3 --json out.json
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import re
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "configs" / "envelope_bp" / "main"
TRANSVERSAL = ROOT / "configs" / "examples" / "transversal_cnot.toml"
RESERVED_SEEDS = (1001,)
STAGES = ("heralds", "attach", "bp", "projection", "mbuild", "mdecode", "match")

_NAME = re.compile(
    r"^(?P<sp>sp|sx|ms(?P<ma>[0-9.]+)|mx(?P<xa>[0-9.]+))_(?P<s>[fl])(?P<it>\d+)(?P<rest>.*)$"
)
_SUFFIX = re.compile(r"_(av|off|cd)([0-9.]+)")


def variant_overrides(name: str) -> dict[str, Any]:
    """EnvelopeBPConfig overrides of a variant name (see the module docstring)."""
    if name == "ref":
        return {}
    m = _NAME.match(name)
    if m is None:
        raise ValueError(f"unknown variant {name!r}")
    out: dict[str, Any] = {
        "kernel": "fast",
        "iterations": int(m["it"]),
        "schedule": "layered" if m["s"] == "l" else "flooding",
    }
    alpha = m["ma"] or m["xa"]
    if alpha is not None:
        out |= {"min_sum": True, "min_sum_alpha": float(alpha)}
    if m["xa"] is not None or m["sp"] == "sx":
        out["factor_rule"] = "max_product"
    rest = m["rest"]
    for key, value in _SUFFIX.findall(rest):
        field = {"av": "average_from", "off": "min_sum_offset", "cd": "check_damping"}[key]
        out[field] = int(value) if key == "av" else float(value)
    if _SUFFIX.sub("", rest):
        raise ValueError(f"unknown suffix in variant {name!r}: {rest!r}")
    return out


def memory_config(comp: str, d: int, p: float | None) -> dict[str, Any]:
    path = Path(comp) if comp.endswith(".toml") else MAIN / f"{comp}.toml"
    with path.open("rb") as fh:
        raw = tomllib.load(fh)
    raw["sweep"] = {"distances": [d], "p": [p] if p is not None else raw["sweep"]["p"]}
    raw["decoders"] = {"envelope_bp": raw["decoders"]["envelope_bp"]}
    return raw


def transversal_config(eta: float, d: int, p: float) -> dict[str, Any]:
    with TRANSVERSAL.open("rb") as fh:
        raw = tomllib.load(fh)
    pauli = (1.0 - eta) if eta < 1.0 else 1e-8
    raw["noise"] = dict.fromkeys(("reset", "gate1", "gate2", "measure", "idle_pauli"), pauli) | (
        dict.fromkeys(("loss", "idle_loss", "herald_flip"), eta / 2)
    )
    raw["sweep"] = {"distances": [d], "p": [p]}
    raw["decoders"] = {
        "envelope_bp": {"type": "envelope_bp", "observable": "Z_1", "matching_detectors": ["Z_1"]}
    }
    return raw


def _timed_shots(session: Any, prep: Any, batch: Any) -> dict[str, Any]:
    """Replay of ``EnvelopeBPSession.decode`` for the belief-matching mode, by stage."""
    from atomloss.decoders.base import shot_inputs
    from atomloss.decoders.envelope_bp.xz import posterior
    from atomloss.decoders.envelope_bp.zgraph import decode_one

    cfg = prep.config
    graph, projection = prep.graph, prep.projection
    inputs = shot_inputs(prep.view, batch)
    det = inputs.det.view(np.uint8)
    det_m = np.ascontiguousarray(det[:, prep.matching_columns])
    quiet = ~det_m.any(axis=1)
    acc = dict.fromkeys(STAGES, 0.0)
    iters: list[int] = []
    converged = 0
    pred = np.zeros(len(inputs), bool)
    matcher = getattr(session, "matcher", None)
    pairs = projection.pairs
    clock = time.perf_counter
    for k in np.flatnonzero(~quiet).tolist():
        t0 = clock()
        flags = inputs.heralds(k, candidates_only=True)
        t1 = clock()
        if session.fast is not None:
            n_fac, _, n_att = session.fast.attach(flags)
            t2 = clock()
            res = session.fast._run(n_fac, n_att, det[k], None)
            marg, it, conv = res.marg, res.iterations, res.converged
        else:
            state = graph.new_state(prep.instance, flags, prep.cls_lp, prep.null_lp)
            t2 = clock()
            r = graph.run(
                state,
                det[k],
                iterations=cfg.iterations,
                min_sum=cfg.min_sum,
                alpha=cfg.min_sum_alpha,
                damping=cfg.damping,
            )
            marg, conv = r.marg, r.converged
            it = conv + 1 if conv >= 0 else cfg.iterations
        t3 = clock()
        acc["heralds"] += t1 - t0
        acc["attach"] += t2 - t1
        acc["bp"] += t3 - t2
        iters.append(it)
        converged += conv >= 0
        if matcher is not None:  # in-place matching patch: one session graph
            graph_now = getattr(matcher, "_matching", None)
            if graph_now is None or not getattr(matcher, "in_place", False):
                pred[k], _ = projection.decode_with(matcher, marg, det_m[k])
                acc["match"] += clock() - t3
                continue
            w, obs, finite = matcher.weights(marg, projection.key, projection.var)
            t4 = clock()
            if finite:
                graph_now.set_edge_weights(w, obs)
            else:
                graph_now = matcher.fresh_graph(w, obs)
            t5 = clock()
            pred[k], _ = decode_one(graph_now, det_m[k])
            t6 = clock()
            acc["projection"] += t4 - t3
            acc["mbuild"] += t5 - t4
            acc["mdecode"] += t6 - t5
            continue
        q = posterior(marg)[projection.var]
        w, obs = pairs.weights(projection.key, q, cfg.edge_weight, cfg.parallel_merge)
        t4 = clock()
        m = _stock_matching(pairs, w, obs)
        t5 = clock()
        pred[k], _ = decode_one(m, det_m[k])
        t6 = clock()
        acc["projection"] += t4 - t3
        acc["mbuild"] += t5 - t4
        acc["mdecode"] += t6 - t5
    n = len(inputs)
    return {
        "stages_ms": {s: v / n * 1e3 for s, v in acc.items() if v > 0},
        "iterations_mean": float(np.mean(iters)) if iters else 0.0,
        "converged_frac": converged / max(len(iters), 1),
        "decoded_frac": len(iters) / n,
        "pred": pred,
    }


def _stock_matching(pairs: Any, w: np.ndarray, obs: np.ndarray) -> Any:
    """``PairTable.matching`` after its weights (the graph of the finite pairs)."""
    import pymatching
    import scipy.sparse as sp

    cols = np.flatnonzero(np.isfinite(w))
    h = pairs.H if len(cols) == pairs.num_pairs else pairs.H[:, cols]
    faults = sp.csc_matrix(obs[cols].astype(np.uint8).reshape(1, -1))
    return pymatching.Matching.from_check_matrix(
        h, weights=w[cols], faults_matrix=faults, use_virtual_boundary_node=True
    )


def bench_point(
    raw: dict[str, Any], variants: list[str], patterns: int, seed: int, repeat: int, threads: int
) -> list[dict[str, Any]]:
    from atomloss.circuits import build_circuit
    from atomloss.config import EnvelopeBPConfig, load_config
    from atomloss.decoders.base import shot_inputs
    from atomloss.decoders.envelope_bp import prepare
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss import LossSampler

    cfg = load_config(raw)
    (point,) = cfg.points()
    bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    batch = LossSampler(bundle.circuit, point.noise.herald_flip).sample(patterns, 2, seed)
    base = cfg.decoders["envelope_bp"]
    assert isinstance(base, EnvelopeBPConfig)
    problem = LossProblem.build(bundle, base.detectors, base.observable)
    rows = []
    for name in variants:
        dec = dataclasses.replace(base, **variant_overrides(name))
        prep = prepare(problem, dec)
        assert prep.graph is not None
        session = prep.open()
        if threads > 1 and session.fast is not None and not session.fast.options.layered:
            from atomloss.decoders.envelope_bp.fastbp import FastBP

            session.fast = FastBP(
                prep.graph,
                prep.instance,
                dataclasses.replace(session.fast.options, threads=threads),
                prep.cls_lp,
                prep.null_lp,
                cls_lp_u=prep.cls_lp_u,
                null_lp_u=prep.null_lp_u,
            )
        used = session.fast.options.threads if session.fast is not None else 1
        session.decode(batch, np.arange(min(20, batch.num_shots)))  # warm caches
        res = session.decode(batch)
        best = res.seconds
        for _ in range(repeat - 1):
            best = min(best, session.decode(batch).seconds)
        e2e = best / batch.num_shots * 1e3
        staged = _timed_shots(session, prep, batch)
        agree = float(np.mean(staged.pop("pred") == res.pred))
        fails = res.pred != np.asarray(shot_inputs(prep.view, batch).obs, bool).reshape(-1)
        row = {
            "experiment": str(cfg.code.experiment.value),
            "d": point.d,
            "p": point.p,
            "rounds": bundle.rounds,
            "variant": name,
            "overrides": variant_overrides(name),
            "shots": batch.num_shots,
            "seed": seed,
            "threads": used,
            "ms_per_shot": e2e,
            "ms_per_round": e2e / bundle.rounds,
            "errors": int(np.count_nonzero(fails)),
            "staged_agrees": agree,
            "graph": {
                "V": prep.graph.num_var,
                "E": len(prep.graph.var_det),
                "D": prep.graph.num_detectors,
            },
            **staged,
        }
        rows.append(row)
        st = " ".join(f"{k} {v:.3f}" for k, v in row["stages_ms"].items())
        print(
            f"{row['experiment']} d={point.d} p={point.p:.6g} {name:12s} "
            f"{e2e:8.3f} ms/shot {e2e / bundle.rounds:7.4f} ms/round | {st} | "
            f"it {row['iterations_mean']:.2f} conv {row['converged_frac']:.2f}",
            flush=True,
        )
        session.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--memory", help="composition of configs/envelope_bp/main or a config")
    where.add_argument("--transversal", type=float, help="loss share eta of the CNOT circuit")
    ap.add_argument("-d", type=int, nargs="+", required=True)
    ap.add_argument("-p", type=float, help="physical error rate (default: the config's)")
    ap.add_argument("--variants", default="ref,sp_f10", help="comma-separated variant names")
    ap.add_argument("--patterns", type=int, default=200, help="loss patterns (x 2 shots)")
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--repeat", type=int, default=1, help="end-to-end repeats (best kept)")
    ap.add_argument("--threads", type=int, default=1, help="NUMBA_NUM_THREADS expected")
    ap.add_argument("--json", help="append the rows to this JSON-lines file")
    a = ap.parse_args()
    if a.seed in RESERVED_SEEDS:
        raise SystemExit(f"seed {a.seed} is reserved for the final campaigns")
    threads = int(os.environ.get("NUMBA_NUM_THREADS", "0") or 0)
    if threads != a.threads:
        raise SystemExit(f"set NUMBA_NUM_THREADS={a.threads} (got {threads or 'unset'})")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) > a.threads:
        print(f"warning: affinity is {len(cpus)} CPUs; pin with taskset -c <core>", flush=True)
    variants = [v for v in a.variants.split(",") if v]
    for v in variants:
        variant_overrides(v)
    for d in a.d:
        if a.memory is not None:
            raw = memory_config(a.memory, d, a.p)
        else:
            if a.p is None:
                raise SystemExit("--transversal needs -p")
            raw = transversal_config(a.transversal, d, a.p)
        rows = bench_point(copy.deepcopy(raw), variants, a.patterns, a.seed, a.repeat, a.threads)
        if a.json:
            with open(a.json, "a") as fh:
                for row in rows:
                    fh.write(
                        json.dumps(
                            {
                                **row,
                                "cpus": cpus,
                                "point": a.memory or f"transversal_eta{a.transversal}",
                            }
                        )
                        + "\n"
                    )


if __name__ == "__main__":
    main()
