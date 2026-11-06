"""Soft-output gating of Envelope-BP: the complementary gap of BeliefMatching, and Envelope-MLE
(HiGHS) on the shots whose gap is small.

**Complementary gap** (``GapMatcher``). On a memory circuit every matching key that flips the
observable is a boundary key (the observable is a boundary of the matching graph). Joining the
boundary keys of observable 0 to one extra node ``B0`` and those of observable 1 to ``B1`` (no
virtual boundary), the corrections with an even or odd number of chains ending on ``B1``, i.e.
predicting observable 0 or 1, are the perfect matchings of the syndrome with ``B1 = c`` and
``B0`` = the syndrome parity XOR ``c``, c = 0, 1. Two decodes give their weights ``W_0, W_1``
(BeliefMatching weights of the parallel-merged keys, as ``PairTable``); the prediction is the
lighter class, as in plain BeliefMatching, and ``gap = |W_1 - W_0|`` is its soft output (about
the log-likelihood ratio of the two logical classes in the matching approximation).

**Gated Envelope-MLE** (``MleGate``). A shot with ``gap < gate_gap`` is decoded again with the
Envelope-MLE parity MILP (``atomloss.decoders.envelope_mle``; Pauli DEM columns and the loss
patterns of its heralded measurements) solved with HiGHS (``scipy.optimize.milp``), keeping only
the Pauli columns whose BP posterior is at least ``gate_prune`` (then 1e-3 of it, then all of
them, if the pruned MILP is infeasible). The MILP's prediction (at the time limit: that of the
best solution found) replaces BeliefMatching's; a solve without a solution keeps BeliefMatching's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pymatching
import scipy.sparse as sp

from atomloss.decoders.envelope_bp.zgraph import Q_CLIP

if TYPE_CHECKING:
    from atomloss.decoders.envelope_bp.merged import MergedGraph
    from atomloss.decoders.envelope_bp.xz import Projection
    from atomloss.decoders.patterns import MeasurementPatterns
    from atomloss.decoders.problem import LossProblem

__all__ = ["GapMatcher", "MleGate"]


@dataclass(frozen=True, slots=True, eq=False)
class GapMatcher:
    """Matching of a projection's keys with two boundary nodes (see the module docstring)."""

    key: np.ndarray  # int64 [K']: key of every contribution (Projection.key)
    var: np.ndarray  # int64 [K']: variable of every contribution (Projection.var)
    h: sp.csc_matrix  # uint8 [D + 2, K]: detectors of every key, boundary keys on B0 / B1
    key_obs: np.ndarray  # uint8 [K]

    @classmethod
    def build(cls, projection: Projection) -> GapMatcher:
        pairs = projection.pairs
        hp = pairs.H.tocsc()
        deg = np.diff(hp.indptr)
        kp, ko = pairs.key_pair, pairs.key_obs.astype(bool)
        if np.any(ko & (deg[kp] != 1)):
            raise ValueError(
                "the complementary gap needs every observable edge of the matching graph on the "
                "boundary (a memory circuit); this matching graph has observable edges inside"
            )
        d = hp.shape[0]
        lengths = deg[kp] + (deg[kp] == 1)
        rows = np.empty(int(lengths.sum()), dtype=np.int64)
        pos = 0
        for k in range(len(kp)):
            q = kp[k]
            dets = hp.indices[hp.indptr[q] : hp.indptr[q + 1]]
            rows[pos : pos + len(dets)] = dets
            pos += len(dets)
            if len(dets) == 1:
                rows[pos] = d + int(ko[k])
                pos += 1
        cols = np.repeat(np.arange(len(kp)), lengths)
        h = sp.csc_matrix(
            (np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(d + 2, len(kp))
        )
        return cls(projection.key, projection.var, h, ko.astype(np.uint8))

    @property
    def num_detectors(self) -> int:
        return int(self.h.shape[0]) - 2

    def weights(self, q: np.ndarray, edge_weight: str) -> np.ndarray:
        """float64 [K] key weights (inf: no contribution) of contribution probabilities q."""
        k = len(self.key_obs)
        f = 1.0 - 2.0 * np.clip(q, Q_CLIP, 1.0 - Q_CLIP)
        log_abs = np.bincount(self.key, weights=np.log(np.abs(f) + 1e-300), minlength=k)
        negative = np.bincount(self.key, weights=(f < 0).astype(np.float64), minlength=k)
        present = np.bincount(self.key, minlength=k) > 0
        prod = np.exp(log_abs) * np.where(negative % 2 == 1, -1.0, 1.0)
        qq = np.clip(0.5 * (1.0 - prod), Q_CLIP, 1.0 - Q_CLIP)
        w = -np.log(qq) if edge_weight == "neg_log" else np.log((1.0 - qq) / qq)
        return np.where(present, w, np.inf)

    def decode(
        self, marg: np.ndarray, syndrome: np.ndarray, edge_weight: str = "neg_log"
    ) -> tuple[bool, float, bool]:
        """(prediction, gap, unmatched) of uint8 [D] ``syndrome`` from posterior LLRs."""
        q = 1.0 / (1.0 + np.exp(np.clip(marg, -50.0, 50.0)))
        return self.decode_weights(self.weights(q[self.var], edge_weight), syndrome)

    def decode_weights(self, w: np.ndarray, syndrome: np.ndarray) -> tuple[bool, float, bool]:
        """(prediction, gap, unmatched) with key weights ``w`` (inf: no edge)."""
        cols = np.flatnonzero(np.isfinite(w))
        h = self.h if len(cols) == len(w) else self.h[:, cols]
        faults = sp.csc_matrix(self.key_obs[cols].reshape(1, -1))
        matching = pymatching.Matching.from_check_matrix(
            h, weights=w[cols], faults_matrix=faults, use_virtual_boundary_node=False
        )
        d = self.num_detectors
        parity = int(np.count_nonzero(syndrome) & 1)
        best: list[tuple[float, bool]] = []
        for c in (0, 1):
            s = np.zeros(d + 2, dtype=np.uint8)
            s[:d] = syndrome
            s[d] = parity ^ c
            s[d + 1] = c
            try:
                pred, weight = matching.decode(s, return_weight=True)
            except ValueError:
                best.append((math.inf, bool(c)))
                continue
            best.append((float(weight), bool(pred[0])))
        (w0, p0), (w1, p1) = best
        if math.isinf(w0) and math.isinf(w1):
            return False, 0.0, True
        if w1 < w0:
            return p1, w0 - w1, False
        return p0, w1 - w0, False


@dataclass(frozen=True, slots=True, eq=False)
class MleGate:
    """Envelope-MLE parity MILPs of single shots, solved with HiGHS (module docstring)."""

    pauli_columns: sp.csc_array  # int8 [D, E]
    pauli_weights: np.ndarray  # float64 [E]: ln((1 - p) / p)
    pauli_obs: np.ndarray  # bool [E]
    pauli_var: np.ndarray  # int64 [E]: merged-graph variable of every Pauli column
    patterns: MeasurementPatterns
    prune: float
    time_limit: float

    @classmethod
    def build(
        cls,
        problem: LossProblem,
        graph: MergedGraph,
        patterns: MeasurementPatterns,
        *,
        prune: float,
        time_limit: float,
    ) -> MleGate:
        pauli = problem.loss_free_dem()
        cols = sp.csc_array(pauli.H, dtype=np.int8)
        index: dict[tuple[tuple[int, ...], bool], int] = {}
        for v in range(graph.num_var):
            dets = graph.var_det[graph.var_ptr[v] : graph.var_ptr[v + 1]]
            index[(tuple(dets.tolist()), bool(graph.obs[v]))] = v
        var = np.full(cols.shape[1], -1, dtype=np.int64)
        for j in range(cols.shape[1]):
            dets = np.sort(cols.indices[cols.indptr[j] : cols.indptr[j + 1]])
            var[j] = index.get((tuple(dets.tolist()), bool(pauli.obs[j])), -1)
        return cls(cols, pauli.weights(), pauli.obs, var, patterns, prune, time_limit)

    def solve(
        self, syndrome: np.ndarray, heralds: np.ndarray, marg: np.ndarray
    ) -> tuple[bool | None, float]:
        """(prediction or None without a solution, objective) of one shot: uint8 [D] syndrome,
        heralded measurements with candidate events, BP posterior LLRs [V] for the pruning."""
        q = 1.0 / (1.0 + np.exp(np.clip(marg, -50.0, 50.0)))
        known = self.pauli_var >= 0
        qx = np.where(known, q[np.maximum(self.pauli_var, 0)], 1.0)  # unknown columns: kept
        for tau in (self.prune, self.prune * 1e-3, 0.0):
            keep = qx >= tau if tau > 0 else np.ones(len(qx), dtype=np.bool_)
            pred, objective, infeasible = self._solve(syndrome, heralds, keep)
            if not infeasible:
                return pred, objective
        return None, math.nan

    def _solve(
        self, syndrome: np.ndarray, heralds: np.ndarray, keep: np.ndarray
    ) -> tuple[bool | None, float, bool]:
        """(prediction or None, objective, infeasible) of the MILP with Pauli columns ``keep``
        (None without infeasibility: no solution within the time limit)."""
        from scipy.optimize import Bounds, LinearConstraint, milp

        blocks = [self.pauli_columns[:, np.flatnonzero(keep)]]
        cost = [self.pauli_weights[keep]]
        obs = [self.pauli_obs[keep]]
        group_ptr = None
        if len(heralds):
            block = self.patterns.block(np.asarray(heralds, dtype=np.int64))
            blocks.append(block.a_y)
            cost.append(block.w)
            obs.append(block.o_y)
            group_ptr = block.group_ptr
        left = sp.hstack(blocks, format="csr", dtype=np.float64)
        n_b = left.shape[1]
        d = left.shape[0]
        deg = np.diff(left.indptr)
        a = sp.hstack([left, -2.0 * sp.eye_array(d, format="csr")], format="csr")
        s = np.asarray(syndrome, dtype=np.float64)
        constraints = [LinearConstraint(a, s, s)]
        if group_ptr is not None:
            n_x = n_b - int(group_ptr[-1])
            rows = np.repeat(np.arange(len(group_ptr) - 1), np.diff(group_ptr))
            b = sp.csr_array(
                (np.ones(len(rows)), (rows, n_x + np.arange(int(group_ptr[-1])))),
                shape=(len(group_ptr) - 1, n_b + d),
            )
            constraints.append(LinearConstraint(b, 1.0, 1.0))
        c = np.concatenate([*cost, np.zeros(d)])
        upper = np.concatenate([np.ones(n_b), (deg // 2).astype(np.float64)])
        res = milp(
            c,
            constraints=constraints,
            integrality=np.ones(n_b + d, dtype=np.uint8),
            bounds=Bounds(np.zeros(n_b + d), upper),
            options={"disp": False, "time_limit": self.time_limit, "mip_rel_gap": 0.0},
        )
        if res.x is None:
            return None, math.nan, res.status == 2
        z = np.round(res.x[:n_b]).astype(np.int64)
        flips = np.concatenate(obs).astype(np.int64)
        return bool(int(z @ flips) & 1), float(np.concatenate(cost) @ z), False
