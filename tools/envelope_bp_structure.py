"""Static structure of the Envelope-BP and Envelope-Matching decoders of a config (no shots).

For every distance of each config (at one p of its sweep; the structure does not depend on p) the
tool builds the circuit, prepares an Envelope-BP decoder (BP on its detectors, belief_matching)
and an Envelope-Matching decoder of the config, and reports:

- **circuit**: detectors (per tag, e.g. Z_0 / X_0 / Z_1 / X_1, where a detector of both patches
  counts for both, and per tag set), measurements, loss sites
  (``I_ERROR[loss]`` events), reachable loss events, measurements with a candidate event;
- **merged graph** (``MergedGraph`` of the BP instance): mechanisms, envelope rows, rows that
  coincide with no mechanism (``num_added``, prior ``P_ABSENT``), variables, Tanner edges and
  degrees, and the probability clips (``P_ABSENT``, ``MIN_PROBABILITY``, ``Q_CLIP``);
- **projection** onto the matching detectors (``Projection``): contributions, variables split into
  graph-like parts (``num_split``), keys, pairs, and the pairs that receive contributions with
  both observable flips (only one is kept per shot), with and without a Pauli mechanism on each;
- **exclusivity factors** (one per heralded measurement): non-null classes, distinct rows, rows per
  class (max, mean, distribution), over the measurements with a candidate event;
- **cycles**: per factor with at least two rows, whether two of its row variables lie in one
  connected component of the Tanner graph (the factor then closes a cycle) and the length of the
  shortest such cycle through the factor: 4 when two rows share a detector, 6 when they share a
  neighbouring variable, else at least 8;
- **Envelope-Matching** (``EnvelopeEdges`` on its detectors): contributions, time-like share, the
  largest multiplicity of one edge of one measurement (locations of one flag touching one edge),
  rows split by ``graphlike_parts`` (by patch or by cover, and the parts outside the base graph),
  and the own measurement-flip edges (``zero_own_flip``);
- **class-conditioned graph** (the graph-like instance of the oracle / class-search modes,
  ``ZGraph``): rows, rows whose detector pair has no mechanism (weight ``W_ABSENT`` in
  ``scoring_matching``), rows whose pair has a mechanism only with the other observable, and the
  matching-detector rows of reachable events that are not graph-like.

    uv run --offline python tools/envelope_bp_structure.py configs/envelope_bp/main/p0.2_l0.8.toml
    uv run --offline python tools/envelope_bp_structure.py CFG.toml -d 5,7 --ebp ebp --em em \\
        --json out.json
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import sys
from typing import Any

import numpy as np


def _dist(values: np.ndarray) -> dict[str, Any]:
    """max / mean / histogram of non-negative integers."""
    if not len(values):
        return {"n": 0}
    counts = collections.Counter(values.tolist())
    return {
        "n": len(values),
        "max": int(values.max()),
        "mean": float(values.mean()),
        "hist": {str(k): counts[k] for k in sorted(counts)},
    }


def _labels(cfg: Any, ebp: str | None, em: str | None) -> tuple[str, str]:
    from atomloss.config.decoders import EnvelopeBPConfig, EnvelopeMatchingConfig
    from atomloss.config.enums import EnvelopeBPMode

    if ebp is None:
        ebp = next(
            (
                k
                for k, v in cfg.decoders.items()
                if isinstance(v, EnvelopeBPConfig)
                and v.mode is EnvelopeBPMode.BELIEF_MATCHING
                and not v.detectors
            ),
            None,
        )
    if em is None:
        em = next(
            (k for k, v in cfg.decoders.items() if isinstance(v, EnvelopeMatchingConfig)), None
        )
    if ebp is None or em is None:
        raise SystemExit(
            "the config needs an envelope_bp (belief_matching, all detectors) and an "
            "envelope_matching decoder (or name them with --ebp / --em)"
        )
    return ebp, em


def circuit_stats(bundle: Any, problem: Any) -> dict[str, Any]:
    from atomloss.config.enums import Envelope
    from atomloss.decoders.rows import EventRows

    tags = collections.Counter(t for dt in bundle.detector_tags for t in dt)
    tag_sets = collections.Counter(",".join(dt) for dt in bundle.detector_tags)
    rows = EventRows.build(problem, Envelope.PAULI)
    m2l = problem.model.measurement_to_loss
    return {
        "detectors": bundle.num_detectors,
        "detectors_by_tag": dict(sorted(tags.items())),  # a detector may have several tags
        "detectors_by_tag_set": dict(sorted(tag_sets.items())),  # a partition of the detectors
        "measurements": problem.num_measurements,
        "loss_sites": problem.num_loss,
        "reachable_loss_events": int(np.count_nonzero(rows.reachable)),
        "measurements_with_candidate": int(np.count_nonzero(m2l.lengths() > 0)),
        "observables": list(bundle.observable_tags),
        "rounds": bundle.rounds,
    }


def merged_stats(prep: Any) -> dict[str, Any]:
    from atomloss.decoders.envelope_bp.build import MIN_PROBABILITY
    from atomloss.decoders.envelope_bp.matcher import Q_CLIP
    from atomloss.decoders.envelope_bp.merged import P_ABSENT

    graph, inst = prep.graph, prep.instance
    var_deg = np.diff(graph.var_ptr)
    chk_deg = np.diff(graph.chk_ptr)
    return {
        "bp_detectors": int(inst.num_detectors),
        "mechanisms": int(inst.num_pauli),
        "envelope_rows": int(inst.num_env),
        "rows_without_mechanism": int(graph.num_added),
        "variables": int(graph.num_var),
        "tanner_edges": len(graph.var_det),
        "variable_degree_max": int(var_deg.max()),
        "variable_degree_mean": float(var_deg.mean()),
        "variables_without_detector": int(np.count_nonzero(var_deg == 0)),
        "check_degree_max": int(chk_deg.max()),
        "check_degree_mean": float(chk_deg.mean()),
        "p_absent": P_ABSENT,
        "mechanism_probability_clip": MIN_PROBABILITY,
        "matching_q_clip": Q_CLIP,
    }


def projection_stats(prep: Any) -> dict[str, Any]:
    proj, inst = prep.projection, prep.instance
    pairs = proj.pairs
    num_pauli = inst.num_pauli
    key_pauli = np.zeros(pairs.num_keys, dtype=np.bool_)
    np.logical_or.at(key_pauli, proj.key, proj.var < num_pauli)
    both = (pairs.pair_key[:, 0] >= 0) & (pairs.pair_key[:, 1] >= 0)
    k0, k1 = pairs.pair_key[both, 0], pairs.pair_key[both, 1]
    return {
        "matching_detectors": int(pairs.H.shape[0]),
        "contributions": len(proj.var),
        "variables_projected": len(np.unique(proj.var)),
        "variables_without_matching_detector": int(prep.graph.num_var - len(np.unique(proj.var))),
        "variables_split": int(proj.num_split),
        "keys": int(pairs.num_keys),
        "pairs": int(pairs.num_pairs),
        "pairs_with_both_observables": int(np.count_nonzero(both)),
        "pairs_with_both_observables_both_from_mechanisms": int(
            np.count_nonzero(key_pauli[k0] & key_pauli[k1])
        ),
        "pairs_with_both_observables_one_only_from_rows": int(
            np.count_nonzero(key_pauli[k0] != key_pauli[k1])
        ),
        "pairs_with_both_observables_none_from_mechanisms": int(
            np.count_nonzero(~key_pauli[k0] & ~key_pauli[k1])
        ),
    }


def factor_stats(inst: Any) -> dict[str, Any]:
    classes = np.diff(inst.meas_class_ptr).astype(np.int64)
    rows = np.diff(inst.meas_row_ptr).astype(np.int64)
    has = classes > 0
    return {
        "measurements_with_classes": int(np.count_nonzero(has)),
        "nonnull_classes": _dist(classes[has]),
        "distinct_rows": _dist(rows[has]),
        "rows_per_class": _dist(inst.class_sizes()),
        "factors_with_2plus_rows": int(np.count_nonzero(rows[has] >= 2)),
    }


def cycle_stats(prep: Any) -> dict[str, Any]:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    graph, inst = prep.graph, prep.instance
    nv, nd = graph.num_var, graph.num_detectors
    rows_v = np.repeat(np.arange(nv), np.diff(graph.var_ptr))
    adj = sp.coo_matrix(
        (np.ones(len(rows_v)), (rows_v, nv + graph.var_det.astype(np.int64))),
        shape=(nv + nd, nv + nd),
    )
    _, comp = connected_components(adj, directed=False)
    var_det = [
        set(graph.var_det[graph.var_ptr[v] : graph.var_ptr[v + 1]].tolist()) for v in range(nv)
    ]
    chk_var = [
        graph.edge_var[graph.chk_edge[graph.chk_ptr[c] : graph.chk_ptr[c + 1]]].tolist()
        for c in range(nd)
    ]
    neigh: dict[int, set[int]] = {}

    def n2(v: int) -> set[int]:
        hit = neigh.get(v)
        if hit is None:
            hit = neigh[v] = {u for c in var_det[v] for u in chk_var[c]} - {v}
        return hit

    shortest: collections.Counter[str] = collections.Counter()
    closes = multirow = 0
    for m in range(inst.num_measurements):
        lo, hi = int(inst.meas_row_ptr[m]), int(inst.meas_row_ptr[m + 1])
        if hi - lo < 2 or inst.meas_class_ptr[m + 1] == inst.meas_class_ptr[m]:
            continue
        multirow += 1
        vs = sorted({int(graph.env_var[g]) for g in inst.meas_rows[lo:hi].tolist()})
        cs = collections.Counter(int(comp[v]) for v in vs if var_det[v])
        if not cs or max(cs.values()) < 2:
            shortest["none"] += 1
            continue
        closes += 1
        best = 99
        for i, a in enumerate(vs):
            for b in vs[i + 1 :]:
                if var_det[a] & var_det[b]:
                    best = 4
                    break
                if best > 6 and (n2(a) & n2(b)) - {a, b}:
                    best = 6
            if best == 4:
                break
        shortest["4" if best == 4 else "6" if best == 6 else ">=8"] += 1
    return {
        "factors_with_2plus_rows": multirow,
        "close_a_cycle": closes,
        "shortest_cycle_through_factor": dict(sorted(shortest.items())),
        "tanner_components": int(comp[:nv].max() + 1) if nv else 0,
    }


def matching_stats(problem: Any, em_cfg: Any) -> dict[str, Any]:
    from atomloss.config.enums import Envelope
    from atomloss.decoders.envelope_bp.build import matching_patch
    from atomloss.decoders.envelope_matching import graphlike_parts, measurement_flips, prepare
    from atomloss.decoders.marginal_matching import BaseGraph
    from atomloss.decoders.rows import EventRows

    prep = prepare(problem, dataclasses.replace(em_cfg, zero_own_flip=True))
    edges, table = prep.edges, prep.edges.table
    per_meas_max = np.array(
        [
            int(edges.mult[table.meas_ptr[m] : table.meas_ptr[m + 1]].max())
            for m in range(table.num_measurements)
            if table.meas_ptr[m + 1] > table.meas_ptr[m]
        ],
        dtype=np.int64,
    )
    rows = EventRows.build(problem, Envelope(em_cfg.envelope))
    faults = BaseGraph.from_problem(problem).faults()
    patch = matching_patch(problem)
    big = by_patch = by_cover = remnant = empty = 0
    for e in np.flatnonzero(rows.reachable).tolist():
        for dets, obs in rows.event_keys(e):
            if not dets:
                empty += 1
                continue
            if len(dets) <= 2:
                continue
            big += 1
            parts = graphlike_parts(dets, obs, patch, faults)
            groups = {(int(patch[x, 0]), int(patch[x, 1])) for x in dets}
            if not obs and len(parts) == len(groups) and len(groups) > 1:
                by_patch += 1
            else:
                by_cover += 1
            remnant += sum(p not in faults for p, _ in parts)
    flips = measurement_flips(problem)
    assert prep.own_flip is not None
    return {
        "detectors": problem.num_detectors,
        "contributions": int(edges.mult.size),
        "measurements_with_edges": int(np.count_nonzero(np.diff(table.meas_ptr) > 0)),
        "time_like_contributions": int(np.count_nonzero(edges.time_like)),
        "max_multiplicity": int(edges.mult.max()),
        "max_multiplicity_per_measurement": _dist(per_meas_max),
        "rows_with_3plus_detectors": big,
        "rows_split_by_patch": by_patch,
        "rows_split_by_cover": by_cover,
        "parts_outside_base_graph": remnant,
        "rows_without_detectors_dropped": empty,
        "measurements_whose_flip_touches_the_graph": sum(1 for d, _ in flips if d),
        "own_flip_contributions": int(np.count_nonzero(prep.own_flip)),
        "average_base_weight": float(table.base.avg_weight),
    }


def zgraph_stats(mproblem: Any, envelope: Any) -> dict[str, Any]:
    from atomloss.config.enums import Envelope
    from atomloss.decoders.envelope_bp.build import graphlike_instance
    from atomloss.decoders.envelope_bp.zgraph import W_ABSENT, ZGraph
    from atomloss.decoders.rows import EventRows

    inst = graphlike_instance(mproblem, Envelope(envelope))
    z = ZGraph.build(inst, null_class=True)
    pauli_pairs = set(zip(z.pauli_u.tolist(), z.pauli_v.tolist(), strict=True))
    env_pairs = list(zip(z.env_u.tolist(), z.env_v.tolist(), strict=True))
    no_pair = sum(1 for pr in env_pairs if pr not in pauli_pairs)
    other_obs = sum(1 for g, pr in enumerate(env_pairs) if pr in pauli_pairs and z.env_pauli[g] < 0)
    rows = EventRows.build(mproblem, Envelope(envelope))
    not_graphlike = sum(
        1
        for e in np.flatnonzero(rows.reachable).tolist()
        for dets, _ in rows.event_keys(e)
        if len(dets) > 2
    )
    return {
        "rows": int(inst.num_env),
        "rows_without_mechanism_on_their_pair": no_pair,
        "w_absent": W_ABSENT,
        "rows_whose_pair_has_only_the_other_observable": other_obs,
        "event_rows_not_graphlike": not_graphlike,
        "mechanisms": int(inst.num_pauli),
    }


def point_stats(cfg: Any, d: int, p_index: int, ebp: str, em: str) -> dict[str, Any]:
    from atomloss.circuits import build_circuit
    from atomloss.decoders.envelope_bp import prepare
    from atomloss.decoders.envelope_bp.build import matching_problem
    from atomloss.decoders.problem import LossProblem

    point = next(pt for pt in cfg.points() if pt.d == d and pt.p_index == p_index)
    bundle = build_circuit(cfg.circuit_spec(), point.d, point.noise)
    bcfg, mcfg = cfg.decoders[ebp], cfg.decoders[em]
    problem = LossProblem.build(bundle, bcfg.detectors, bcfg.observable)
    prep = prepare(problem, bcfg)
    mproblem = matching_problem(problem, bcfg.matching_detectors)
    em_problem = LossProblem.build(bundle, mcfg.detectors, mcfg.observable)
    return {
        "d": d,
        "p": point.p,
        "ebp": ebp,
        "em": em,
        "circuit": circuit_stats(bundle, problem),
        "merged": merged_stats(prep),
        "projection": projection_stats(prep),
        "factors": factor_stats(prep.instance),
        "cycles": cycle_stats(prep),
        "envelope_matching": matching_stats(em_problem, mcfg),
        "class_conditioned_graph": zgraph_stats(mproblem, bcfg.envelope),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("configs", nargs="+", help="config TOML files")
    ap.add_argument("-d", "--distances", default="", help="comma list (default: the sweep's)")
    ap.add_argument("--p-index", type=int, default=0, help="p of the sweep (default 0)")
    ap.add_argument(
        "--ebp",
        help="Envelope-BP decoder label (default: the first belief_matching "
        "envelope_bp decoder on all detectors)",
    )
    ap.add_argument("--em", help="Envelope-Matching label (default: the first one)")
    ap.add_argument("--json", help="write the results as JSON here")
    args = ap.parse_args(argv)

    import stim

    import atomloss
    from atomloss.config import load_config

    out: dict[str, Any] = {
        "stim": getattr(stim, "__version__", "?"),
        "atomloss": atomloss.__file__,
        "configs": {},
    }
    want = {int(x) for x in args.distances.split(",") if x}
    for path in args.configs:
        cfg = load_config(path)
        ebp, em = _labels(cfg, args.ebp, args.em)
        dists = sorted({pt.d for pt in cfg.points()})
        res = []
        for d in dists:
            if want and d not in want:
                continue
            s = point_stats(cfg, d, args.p_index, ebp, em)
            res.append(s)
            c, mg, pr, f, cy = s["circuit"], s["merged"], s["projection"], s["factors"], s["cycles"]
            print(
                f"{path} d={d}: {c['detectors']} detectors {c['detectors_by_tag']}, "
                f"{c['measurements']} measurements, {c['loss_sites']} loss sites; "
                f"BP {mg['bp_detectors']} detectors, {mg['variables']} variables "
                f"({mg['rows_without_mechanism']} P_ABSENT), {mg['tanner_edges']} Tanner edges; "
                f"matching {pr['matching_detectors']} detectors, {pr['variables_split']} split, "
                f"{pr['pairs_with_both_observables']} pairs with both observables; classes max "
                f"{f['nonnull_classes'].get('max')}, rows max {f['distinct_rows'].get('max')}, "
                f"rows/class max {f['rows_per_class'].get('max')}; multirow factors "
                f"{cy['factors_with_2plus_rows']}, closing a cycle {cy['close_a_cycle']}, "
                f"shortest {cy['shortest_cycle_through_factor']}; EM max multiplicity "
                f"{s['envelope_matching']['max_multiplicity']}",
                flush=True,
            )
        out["configs"][str(path)] = res
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                out,
                fh,
                indent=1,
                default=lambda o: None if isinstance(o, float) and not math.isfinite(o) else str(o),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
