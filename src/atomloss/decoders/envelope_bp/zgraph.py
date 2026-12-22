"""Matching side of Envelope-BP: matching graphs from edge probabilities, and the decoders that see
the matching detectors only (graph-like instance).

**Matching graphs from probabilities** (``PairTable``). Edge contributions are keyed by
(detector pair, observable). Per shot every contribution has a flip probability ``q``; equal keys
combine with the independent rule (``1 - 2q = prod (1 - 2 q_i)``; ``merge = "sum"``: the original
BeliefMatching rule ``q = sum q_i``, the Envelope-BP option ``parallel_merge``), a pair with both
observables keeps the smaller weight (observable 0 on ties), and the weight of the kept key is
``-ln q`` (``edge_weight = "neg_log"``, the BeliefMatching rule) or ``ln((1 - q) / q)``
(``"llr"``), in one numba pass (``matcher.pair_weights``). The graph is built with
``Matching.from_check_matrix`` (virtual boundary node); pairs without any contribution are left
out. The belief-matching sessions instead keep one graph and set its weights in place
(``matcher.PairMatcher``).

**Class-conditioned matching** (``ZGraphSession.score``). Given one class per heralded
measurement the model is graph-like: the rows of the chosen classes are fair coins (weight 0) and
every other row is absent, so one matching gives the most likely correction for that choice. One
PyMatching graph per session holds every mechanism pair (the smallest LLR weight of its parallel
mechanisms) and every envelope pair (weight ``W_ABSENT`` when no mechanism has it); a score sets
the chosen rows to weight 0 in place (``merge_strategy="replace"``), decodes and restores them.
A choice ``z`` costs

- ``objective = "pattern"`` (Envelope-MLE-like): the weights of the matched mechanism edges plus,
  per heralded measurement, ``-ln P(pattern)`` of the XOR of the rows the matching used, where
  ``P(pattern) = sum over classes c whose rows span it of pi_c 2^-n_c`` (plus the null class for
  the empty pattern); a used row may instead be paid as its coinciding mechanism. The class
  priors ``pi_c`` and the graph-like instance make this cost differ from Envelope-MLE's, whose
  pattern weights ``-ln(P / sum P)`` use the independent event probabilities;
- ``objective = "class"``: the matching weight plus ``-ln pi_c + n_c ln 2`` per measurement.

**Modes on the matching detectors**:

- ``icm``: separate-layout BP (``bp.run_bp``) gives the class posteriors; starting from their
  argmax, coordinate descent visits the measurements from the most ambiguous one (smallest gap
  between its two most likely classes), tries every class and keeps strict improvements of the
  cost, for ``icm_sweeps`` sweeps (every choice scored by one matching);
- ``prior_icm``: the same search from the prior argmax;
- ``prior_marginal``: every row of a heralded measurement at its prior marginal
  ``1/2 sum_{c containing g} pi_c`` next to the mechanisms, one matching;
- ``z_belief_matching``: merged-layout BP on the graph-like instance, then the posterior of every
  variable as an edge (``PairTable``);
- ``oracle``: the true class of every heralded measurement (that of its first lost candidate
  event; the null class when none was lost), scored as above (a diagnostic bound).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pymatching
import scipy.sparse as sp

from atomloss.decoders.envelope_bp.bp import build_shot_graph, run_bp
from atomloss.decoders.envelope_bp.instance import EnvelopeInstance, csr_lists
from atomloss.decoders.envelope_bp.matcher import (
    Q_CLIP,
    ParallelMerge,
    check_merge,
    decode_one,
    pair_weights,
)

__all__ = [
    "Q_CLIP",
    "W_ABSENT",
    "PairTable",
    "ZGraph",
    "ZGraphSession",
    "decode_one",
    "unmatchable",
]

W_ABSENT = 1000.0  # weight of an envelope pair that no mechanism has, outside the chosen classes
LOG2 = math.log(2.0)

EdgeWeight = Literal["neg_log", "llr"]
Key = tuple[tuple[int, ...], bool]


def unmatchable(exc: ValueError) -> bool:
    """pymatching's error for a syndrome without any perfect matching."""
    return "no perfect matching" in str(exc).lower()


@dataclass(frozen=True, slots=True, eq=False)
class PairTable:
    """Keys (detector pair, observable) of edge contributions (see the module docstring)."""

    H: sp.csc_matrix  # uint8 [D, Q]: detectors of every pair
    key_pair: np.ndarray  # int64 [K]
    key_obs: np.ndarray  # uint8 [K]
    pair_key: np.ndarray  # int64 [Q, 2]: key of the pair with observable 0 / 1 (-1: none)

    @classmethod
    def build(cls, num_detectors: int, keys: Sequence[Key]) -> tuple[PairTable, np.ndarray]:
        """The table of the distinct ``keys`` (graph-like) and the key id of every input key."""
        index: dict[Key, int] = {}
        pair_index: dict[tuple[int, ...], int] = {}
        ids = np.empty(len(keys), dtype=np.int64)
        key_pair: list[int] = []
        key_obs: list[bool] = []
        pairs: list[tuple[int, ...]] = []
        for i, key in enumerate(keys):
            k = index.get(key)
            if k is None:
                dets, obs = key
                if not 1 <= len(dets) <= 2:
                    raise ValueError(f"matching edges need one or two detectors, got {dets}")
                k = index[key] = len(key_pair)
                q = pair_index.get(dets)
                if q is None:
                    q = pair_index[dets] = len(pairs)
                    pairs.append(dets)
                key_pair.append(q)
                key_obs.append(obs)
            ids[i] = k
        pair_key = np.full((len(pairs), 2), -1, dtype=np.int64)
        kp = np.asarray(key_pair, dtype=np.int64)
        ko = np.asarray(key_obs, dtype=np.uint8)
        pair_key[kp, ko] = np.arange(len(kp))
        rows = np.asarray([d for dets in pairs for d in dets], dtype=np.int64)
        cols = np.repeat(np.arange(len(pairs)), [len(d) for d in pairs])
        h = sp.csc_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(num_detectors, len(pairs))
        )
        return cls(H=h, key_pair=kp, key_obs=ko, pair_key=pair_key), ids

    @property
    def num_keys(self) -> int:
        return len(self.key_pair)

    @property
    def num_pairs(self) -> int:
        return int(self.H.shape[1])

    def weights(
        self,
        keys: np.ndarray,
        q: np.ndarray,
        edge_weight: EdgeWeight,
        merge: ParallelMerge = "xor",
    ) -> tuple[np.ndarray, np.ndarray]:
        """(float64 [Q] pair weights, inf for pairs without a contribution; bool [Q] observable
        of the kept key) of contributions ``keys`` with flip probabilities ``q`` (the numba kernel
        ``matcher.pair_weights``; ``merge`` combines the contributions of a key)."""
        k = self.num_keys
        w = np.empty(self.num_pairs, dtype=np.float64)
        obs = np.empty(self.num_pairs, dtype=np.uint64)
        keys = np.ascontiguousarray(keys, dtype=np.int64)
        pair_weights(
            np.ascontiguousarray(q, dtype=np.float64),
            keys,
            keys,
            np.ascontiguousarray(self.pair_key, dtype=np.int64),
            False,
            edge_weight == "llr",
            w,
            obs,
            np.empty(k, dtype=np.float64),
            np.empty(k, dtype=np.int64),
            np.empty(k, dtype=np.int64),
            check_merge(merge) == "sum",
        )
        return w, obs.astype(np.bool_)

    def graph(self, w: np.ndarray, obs: np.ndarray) -> pymatching.Matching:
        """A new matching graph of the pairs with a finite weight ``w`` (float64 [Q]) and
        observable ``obs`` ([Q], 0 / 1)."""
        cols = np.flatnonzero(np.isfinite(w))
        h = self.H if len(cols) == self.num_pairs else self.H[:, cols]
        faults = sp.csc_matrix(np.asarray(obs)[cols].astype(np.uint8).reshape(1, -1))
        return pymatching.Matching.from_check_matrix(
            h, weights=w[cols], faults_matrix=faults, use_virtual_boundary_node=True
        )

    def matching(
        self,
        keys: np.ndarray,
        q: np.ndarray,
        edge_weight: EdgeWeight,
        merge: ParallelMerge = "xor",
    ) -> pymatching.Matching:
        """The matching graph of contributions ``keys`` with probabilities ``q``."""
        return self.graph(*self.weights(keys, q, edge_weight, merge))


def _endpoints(ptr: np.ndarray, det: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(u, v) of graph-like CSR columns (v = -1 for a boundary edge)."""
    sizes = np.diff(ptr)
    if len(sizes) and (sizes.min() < 1 or sizes.max() > 2):
        raise ValueError("graph-like columns need one or two detectors")
    u = det[ptr[:-1]].astype(np.int32)
    v = np.where(sizes == 2, det[np.minimum(ptr[:-1] + 1, len(det) - 1)], -1).astype(np.int32)
    return u, v


@dataclass(frozen=True, slots=True, eq=False)
class ZGraph:
    """Picklable data of the decoders on the matching detectors (graph-like instance)."""

    inst: EnvelopeInstance
    pauli_u: np.ndarray  # int32 [P]
    pauli_v: np.ndarray  # int32 [P]: -1 for a boundary edge
    pauli_llr: np.ndarray  # float64 [P]: ln((1 - p) / p)
    env_u: np.ndarray  # int32 [G]
    env_v: np.ndarray  # int32 [G]
    env_pauli: np.ndarray  # int32 [G]: mechanism with the same (pair, observable), or -1
    cls_lp: np.ndarray  # float64 [C]: class log priors given a herald
    null_lp: np.ndarray  # float64 [M]
    row_q: np.ndarray  # float64, aligned with inst.meas_rows: prior row marginals
    pairs: PairTable  # over the mechanisms, then the envelope rows
    pauli_key: np.ndarray  # int64 [P]
    env_key: np.ndarray  # int64 [G]

    @classmethod
    def build(cls, inst: EnvelopeInstance, *, null_class: bool) -> ZGraph:
        pauli_u, pauli_v = _endpoints(inst.pauli_ptr, inst.pauli_det)
        env_u, env_v = _endpoints(inst.env_ptr, inst.env_det)
        pauli_keys, env_keys = inst.pauli_keys(), inst.env_keys()
        index = {key: j for j, key in enumerate(pauli_keys)}
        cls_lp, null_lp = inst.class_log_priors(null_class=null_class)
        pairs, ids = PairTable.build(inst.num_detectors, [*pauli_keys, *env_keys])
        p = inst.pauli_p
        return cls(
            inst=inst,
            pauli_u=pauli_u,
            pauli_v=pauli_v,
            pauli_llr=np.log((1.0 - p) / p),
            env_u=env_u,
            env_v=env_v,
            env_pauli=np.asarray([index.get(k, -1) for k in env_keys], dtype=np.int32),
            cls_lp=cls_lp,
            null_lp=null_lp,
            row_q=inst.row_marginals(cls_lp),
            pairs=pairs,
            pauli_key=ids[: inst.num_pauli],
            env_key=ids[inst.num_pauli :],
        )


class ZGraphSession:
    """Per-process decoders on the matching detectors (holds the pymatching graphs)."""

    def __init__(
        self,
        graph: ZGraph,
        *,
        objective: Literal["pattern", "class"] = "pattern",
        sweeps: int = 1,
        iterations: int = 10,
        min_sum: bool = False,
        alpha: float = 1.0,
        edge_weight: EdgeWeight = "llr",
    ) -> None:
        self.graph = graph
        self.objective = objective
        self.sweeps = sweeps
        self.iterations = iterations
        self.min_sum = min_sum
        self.alpha = alpha
        self.edge_weight: EdgeWeight = edge_weight
        inst = graph.inst
        self.inst = inst
        self.cls_nrows = inst.class_sizes()
        self._patterns: dict[int, dict[tuple[int, ...], float]] = {}
        self._matching: pymatching.Matching | None = None
        self._pair_orig: dict[tuple[int, int], tuple[float, bool]] = {}
        self.class_rows = csr_lists(inst.class_row_ptr, inst.class_rows)

    # -- the scoring graph -----------------------------------------------------------------------

    def scoring_matching(self) -> pymatching.Matching:
        if self._matching is None:
            g = self.graph
            best: dict[tuple[int, int], tuple[float, bool]] = {}
            obs = g.inst.pauli_obs.astype(bool).tolist()
            for j, (u, v, w) in enumerate(
                zip(g.pauli_u.tolist(), g.pauli_v.tolist(), g.pauli_llr.tolist(), strict=True)
            ):
                if (u, v) not in best or w < best[(u, v)][0]:
                    best[(u, v)] = (w, obs[j])
            env_obs = g.inst.env_obs.astype(bool).tolist()
            for k, (u, v) in enumerate(zip(g.env_u.tolist(), g.env_v.tolist(), strict=True)):
                best.setdefault((u, v), (W_ABSENT, env_obs[k]))
            matching = pymatching.Matching()
            for (u, v), (w, o) in best.items():
                self._add(matching, u, v, w, o, "disallow")
            matching.ensure_num_fault_ids(1)
            self._matching, self._pair_orig = matching, best
        return self._matching

    @staticmethod
    def _add(matching: pymatching.Matching, u: int, v: int, w: float, o: bool, merge: str) -> None:
        fault_ids = {0} if o else set()
        if v < 0:
            matching.add_boundary_edge(u, fault_ids=fault_ids, weight=w, merge_strategy=merge)
        else:
            matching.add_edge(u, v, fault_ids=fault_ids, weight=w, merge_strategy=merge)

    # -- priors and pattern tables ---------------------------------------------------------------

    def class_cost(self, m: int, c: int) -> float:
        """``-ln pi_c + n_c ln 2`` of class ``c`` of measurement ``m`` (``-ln pi_null`` for -1)."""
        if c < 0:
            return -float(self.graph.null_lp[m])
        return -float(self.graph.cls_lp[c]) + LOG2 * float(self.cls_nrows[c])

    def _rows_key(self, rows: Sequence[int]) -> tuple[int, ...]:
        """Detectors (ascending) and the observable (as -1 - obs) of the XOR of ``rows``."""
        g = self.graph
        dets: set[int] = set()
        obs = 0
        for r in rows:
            for x in (int(g.env_u[r]), int(g.env_v[r])):
                if x >= 0:
                    dets ^= {x}
            obs ^= int(g.inst.env_obs[r])
        if not dets and not obs:
            return ()
        return (*sorted(dets), -1 - obs)

    def pattern_table(self, m: int) -> dict[tuple[int, ...], float]:
        """``-ln P(pattern)`` of every syndrome pattern that a herald of ``m`` can produce."""
        table = self._patterns.get(m)
        if table is not None:
            return table
        g, inst = self.graph, self.inst
        probs: dict[tuple[int, ...], float] = {}
        if g.null_lp[m] > -np.inf:
            probs[()] = math.exp(float(g.null_lp[m]))
        for c in range(int(inst.meas_class_ptr[m]), int(inst.meas_class_ptr[m + 1])):
            rows = self.class_rows[c]
            n = len(rows)
            pc = math.exp(float(g.cls_lp[c])) * 0.5**n
            if pc <= 0.0:
                continue
            for mask in range(1 << n):
                key = self._rows_key([rows[i] for i in range(n) if mask >> i & 1])
                probs[key] = probs.get(key, 0.0) + pc
        table = {k: -math.log(v) for k, v in probs.items() if v > 0.0}
        self._patterns[m] = table
        return table

    # -- scoring ---------------------------------------------------------------------------------

    def score(self, det: np.ndarray, flags: np.ndarray, z: Sequence[int]) -> tuple[float, int]:
        """(cost of the class choice ``z``, predicted flip); cost inf when the syndrome has no
        perfect matching (prediction 0)."""
        matching = self.scoring_matching()
        nodes = matching.num_detectors  # detectors after the last one with an edge are not nodes
        if det[nodes:].any():
            return math.inf, 0
        det = det[:nodes]
        g = self.graph
        owner: dict[tuple[int, int], tuple[int, int]] = {}
        for f, c in enumerate(z):
            if c < 0:
                continue
            for r in self.class_rows[c]:
                key = (int(g.env_u[r]), int(g.env_v[r]))
                if key not in owner:
                    owner[key] = (f, r)
                    self._add(matching, key[0], key[1], 0.0, bool(g.inst.env_obs[r]), "replace")
        try:
            if self.objective == "class":
                pred, weight = matching.decode(det, return_weight=True)
                edges = None
            else:
                edges = matching.decode_to_edges_array(det)
                pred, weight = None, 0.0
        except ValueError as exc:
            if not unmatchable(exc):
                raise
            return math.inf, 0
        finally:
            for key in owner:
                w, o = self._pair_orig[key]
                self._add(matching, key[0], key[1], w, o, "replace")
        if edges is None:
            cost = float(weight) + sum(
                self.class_cost(int(m), c) for m, c in zip(flags.tolist(), z, strict=True)
            )
            return cost, int(np.asarray(pred).reshape(-1)[0])
        flip = 0
        cost = 0.0
        used: dict[int, list[int]] = {}
        for a, b in np.asarray(edges, dtype=np.int64).tolist():
            key = (max(a, b), -1) if a < 0 or b < 0 else (min(a, b), max(a, b))
            hit = owner.get(key)
            if hit is not None:
                used.setdefault(hit[0], []).append(hit[1])
                flip ^= int(g.inst.env_obs[hit[1]])
            else:
                w, o = self._pair_orig[key]
                cost += w
                flip ^= int(o)
        for f, m in enumerate(flags.tolist()):
            cost += self._flag_cost(m, used.get(f, []))
        return cost, flip

    def _flag_cost(self, m: int, rows: list[int]) -> float:
        """``-ln P`` of the pattern of the used ``rows``; each used row may instead be paid as its
        coinciding mechanism (rows without one cannot)."""
        table = self.pattern_table(m)
        g = self.graph
        best = math.inf
        for mask in range(1 << len(rows)):
            keep = [rows[i] for i in range(len(rows)) if not mask >> i & 1]
            extra = 0.0
            for i in range(len(rows)):
                if mask >> i & 1:
                    j = int(g.env_pauli[rows[i]])
                    extra += float(g.pauli_llr[j]) if j >= 0 else math.inf
            best = min(best, table.get(self._rows_key(keep), math.inf) + extra)
        return best

    # -- class searches --------------------------------------------------------------------------

    def prior_argmax(self, flags: np.ndarray) -> list[int]:
        g, inst = self.graph, self.inst
        z: list[int] = []
        for m in flags.tolist():
            c0, c1 = int(inst.meas_class_ptr[m]), int(inst.meas_class_ptr[m + 1])
            if c1 == c0:
                z.append(-1)
                continue
            k = int(np.argmax(g.cls_lp[c0:c1]))
            z.append(-1 if g.null_lp[m] > g.cls_lp[c0 + k] else c0 + k)
        return z

    def bp_argmax(self, det: np.ndarray, flags: np.ndarray) -> tuple[list[int], list[int]]:
        """(class argmax of separate-layout BP, the measurements from most to least ambiguous)."""
        g, inst = self.graph, self.inst
        shot = build_shot_graph(
            flags,
            inst.num_detectors,
            inst.pauli_ptr,
            inst.pauli_det,
            inst.env_ptr,
            inst.env_det,
            inst.meas_row_ptr,
            inst.meas_rows,
            inst.meas_class_ptr,
            inst.class_row_ptr,
            inst.class_rows,
            g.cls_lp,
            g.null_lp,
        )
        var_ptr, var_det, frp, fcp, cls_global, member, mem_ptr, slot_lp, cptr, cedge, evar = shot
        num_var = len(var_ptr) - 1
        llr = np.zeros(num_var, dtype=np.float64)
        llr[: inst.num_pauli] = g.pauli_llr
        cls_post = np.zeros(len(slot_lp), dtype=np.float64)
        run_bp(
            inst.num_pauli,
            var_ptr,
            llr,
            det,
            cptr,
            cedge,
            evar,
            frp,
            fcp,
            member,
            mem_ptr,
            slot_lp,
            np.zeros(len(var_det), dtype=np.float64),
            np.zeros(num_var, dtype=np.float64),
            np.zeros(num_var, dtype=np.float64),
            cls_post,
            np.zeros(num_var, dtype=np.uint8),
            np.zeros(num_var, dtype=np.float64),
            llr.copy(),
            int(self.iterations),
            bool(self.min_sum),
            float(self.alpha),
            True,
        )
        z: list[int] = []
        margins: list[tuple[float, int]] = []
        for f in range(len(flags)):
            s0, s1 = int(fcp[f]), int(fcp[f + 1])
            lp = cls_post[s0:s1]
            p = np.exp(lp - lp.max())
            p /= p.sum()
            z.append(int(cls_global[s0 + int(np.argmax(p))]))
            top = np.sort(p)[::-1]
            margins.append((float(top[0] - top[1]) if len(top) > 1 else math.inf, f))
        return z, [f for _, f in sorted(margins)]

    def icm(
        self,
        det: np.ndarray,
        flags: np.ndarray,
        z: Sequence[int],
        order: Sequence[int] | None = None,
    ) -> tuple[list[int], float, int, int]:
        """Coordinate descent over the classes from ``z``: (classes, cost, prediction, number of
        evaluated choices)."""
        g, inst = self.graph, self.inst
        z = list(z)
        cost, pred = self.score(det, flags, z)
        evaluated = {tuple(z): (cost, pred)}
        visit = list(range(len(flags))) if order is None else list(order)
        for _ in range(self.sweeps):
            improved = False
            for f in visit:
                m = int(flags[f])
                choices = [-1, *range(int(inst.meas_class_ptr[m]), int(inst.meas_class_ptr[m + 1]))]
                for c in choices:
                    if c == z[f] or (c < 0 and g.null_lp[m] == -np.inf):
                        continue
                    trial = list(z)
                    trial[f] = c
                    key = tuple(trial)
                    hit = evaluated.get(key)
                    if hit is None:
                        hit = evaluated[key] = self.score(det, flags, trial)
                    if hit[0] < cost - 1e-9:
                        z, (cost, pred) = trial, hit
                        improved = True
            if not improved:
                break
        return z, cost, pred, len(evaluated)

    def prior_marginal(self, det: np.ndarray, flags: np.ndarray) -> tuple[bool, bool]:
        """(prediction, unmatched) with the rows of ``flags`` at their prior marginals."""
        g, inst = self.graph, self.inst
        ptr = inst.meas_row_ptr.astype(np.int64)
        idx = _ranges(ptr, flags.astype(np.int64))
        keys = np.concatenate([g.pauli_key, g.env_key[inst.meas_rows[idx]]])
        q = np.concatenate([inst.pauli_p, g.row_q[idx]])
        return decode_one(g.pairs.matching(keys, q, self.edge_weight), det)

    def oracle_classes(self, flags: np.ndarray, lost: np.ndarray) -> list[int]:
        """Class of the first lost candidate event of every heralded measurement (-1: none)."""
        inst = self.inst
        first: dict[int, int] = {}
        for e in np.sort(lost).tolist():  # ascending: along every atom's path
            m = int(inst.event_meas[e])
            if m >= 0 and m not in first:
                first[m] = int(inst.event_class[e])
        return [first.get(m, -1) for m in flags.tolist()]


def _ranges(ptr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Concatenated ``arange(ptr[r], ptr[r + 1])`` of ``rows``."""
    start = ptr[rows]
    lengths = ptr[rows + 1] - start
    offsets = np.arange(int(lengths.sum()), dtype=np.int64)
    offsets -= np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.repeat(start, lengths) + offsets
