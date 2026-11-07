"""Envelope-BP over the decoder's detectors with matching on the matching detectors: the
BeliefMatching projection and the relay legs.

Envelope-Matching decodes the Z observable from the Z-type detectors only. A lost atom also gets
Z_ERROR(1/2) faults, which flip X-type detectors near the place and time of the loss, and
depolarizing noise correlates X- and Z-type detectors through Y errors. As in BeliefMatching,
BP runs on the undecomposed error model of all the decoder's detectors (``build.bp_instance``,
merged layout), the exactly-one factor of every heralded measurement fusing the evidence of both
detector types through the shared loss class, while matching stays on the matching detectors.

**Projection** (``Projection.build``): every variable of the merged graph keeps the matching
detectors among its detectors; one or two of them make one edge contribution with the variable's
observable, more are split by ``envelope_matching.graphlike_parts`` (each part with the
variable's posterior), none drop the variable. Per shot the posterior flip probabilities
``q = 1 / (1 + exp(marg))`` become edge weights through ``zgraph.PairTable`` (independent rule per
key, or the sum of the ``q`` with ``parallel_merge = "sum"``; ``-ln q`` or ``ln((1 - q) / q)``), in
one numba pass; a session keeps one matching graph and sets its weights in place where PyMatching
can (``matcher``).

**Relay legs** (``RelaySession``; Relay-BP, arXiv:2506.01779). Leg 0 is the merged BP of the
belief-matching mode with memory strength ``gamma0``; every further leg resets the messages, keeps
the marginals as memory and draws a fresh strength ``gamma_v ~ U[gamma_min, gamma_max]`` per
variable, for ``relay_iterations`` iterations. Every leg whose hard decision satisfies all checks
gives a solution, scored with its exact joint cost (``solution_cost``): per heralded measurement
the cheapest row pattern ``P`` (a subset of the rows of one of its classes, ``-ln P(P)`` summed
over the classes and the null class that produce it) plus the prior weights of the variables that
reconcile ``P`` with the flipped rows, plus the prior weights of every other flipped variable
(measurements in order; a variable explained once is not reused). The prediction is that of the
cheapest solution, or BeliefMatching from leg 0 when no leg converged. ``relay_stop_converged``
stops after that many solutions. The strengths come from a generator seeded by ``relay_seed`` and
a hash of the shot's syndrome and heralds, so a shot decodes the same in any task split.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from atomloss.decoders.envelope_bp.instance import csr_lists
from atomloss.decoders.envelope_bp.matcher import PairMatcher, ParallelMerge
from atomloss.decoders.envelope_bp.zgraph import EdgeWeight, PairTable, decode_one
from atomloss.decoders.envelope_matching import graphlike_parts

if TYPE_CHECKING:
    from collections.abc import Mapping

    from atomloss.decoders.envelope_bp.instance import EnvelopeInstance
    from atomloss.decoders.envelope_bp.merged import BPState, MergedGraph, MergedResult

__all__ = ["Projection", "RelaySession", "posterior", "relay_rng", "run_relay"]


def posterior(marg: np.ndarray) -> np.ndarray:
    """float64 flip probabilities of posterior LLRs."""
    return 1.0 / (1.0 + np.exp(np.clip(marg, -50.0, 50.0)))


@dataclass(frozen=True, slots=True, eq=False)
class Projection:
    """Edge contributions of the variables of a merged graph to the matching graph."""

    pairs: PairTable
    var: np.ndarray  # int64 [K']: variable of every contribution
    key: np.ndarray  # int64 [K']: key of every contribution
    num_split: int  # variables split into several graph-like parts

    @classmethod
    def build(
        cls,
        graph: MergedGraph,
        det_index: np.ndarray,
        num_matching: int,
        patch: np.ndarray,
        faults: Mapping[tuple[int, ...], bool],
    ) -> Projection:
        """``det_index``: int64 [D], matching detector of every detector of the graph (-1:
        none); ``patch`` / ``faults``: patch coordinates and base-graph observables of the
        matching detectors (for ``graphlike_parts``)."""
        keys: list[tuple[tuple[int, ...], bool]] = []
        var: list[int] = []
        split = 0
        index = det_index.tolist()
        obs = graph.obs.astype(bool).tolist()
        for v, dets in enumerate(csr_lists(graph.var_ptr, graph.var_det)):
            z = tuple(sorted(index[d] for d in dets if index[d] >= 0))
            if not z:
                continue
            parts = [(z, obs[v])] if len(z) <= 2 else graphlike_parts(z, obs[v], patch, faults)
            split += len(parts) > 1
            keys.extend(parts)
            var.extend([v] * len(parts))
        pairs, ids = PairTable.build(num_matching, keys)
        return cls(pairs, np.asarray(var, dtype=np.int64), ids, split)

    def decode(
        self,
        marg: np.ndarray,
        syndrome: np.ndarray,
        edge_weight: EdgeWeight,
        merge: ParallelMerge = "xor",
    ) -> tuple[bool, bool]:
        """(prediction, unmatched): BeliefMatching of uint8 matching-detector ``syndrome``, on a
        new matching graph (sessions use ``matcher`` / ``decode_with``)."""
        q = posterior(marg)[self.var]
        return decode_one(self.pairs.matching(self.key, q, edge_weight, merge), syndrome)

    def matcher(
        self,
        edge_weight: EdgeWeight,
        *,
        in_place: bool | None = None,
        merge: ParallelMerge = "xor",
    ) -> PairMatcher:
        """A matcher of this projection for one session (persistent matching graph whose weights
        are set in place where PyMatching can; see ``matcher.PairMatcher``)."""
        return PairMatcher(self.pairs, edge_weight, in_place=in_place, merge=merge)

    def decode_with(
        self, matcher: PairMatcher, marg: np.ndarray, syndrome: np.ndarray
    ) -> tuple[bool, bool]:
        """``decode`` with the weights of the edge rule of ``matcher`` (same predictions)."""
        return matcher.decode(marg, self.key, syndrome, var=self.var)


def relay_rng(seed: int, syndrome: np.ndarray, flags: np.ndarray) -> np.random.Generator:
    """Generator of the memory strengths of one shot, from its content only."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(np.packbits(syndrome.astype(np.uint8)).tobytes())
    digest.update(b"|")
    digest.update(np.asarray(flags, dtype=np.int32).tobytes())
    words = np.frombuffer(digest.digest(), dtype=np.uint32).tolist()
    return np.random.default_rng(np.random.SeedSequence([int(seed), *words]))


class RelaySession:
    """Exact joint costs of hard decisions on a merged graph (cached per measurement)."""

    def __init__(
        self, graph: MergedGraph, inst: EnvelopeInstance, cls_lp: np.ndarray, null_lp: np.ndarray
    ) -> None:
        self.graph = graph
        self.inst = inst
        self.cls_lp = cls_lp
        self.null_lp = null_lp
        self._tables: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def table(self, m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(int64 [n] variables of the rows of ``m``, float64 [n_pat, n] row patterns as 0/1,
        float64 [n_pat] ``-ln P(pattern)``)."""
        hit = self._tables.get(m)
        if hit is not None:
            return hit
        inst = self.inst
        lo, hi = int(inst.meas_row_ptr[m]), int(inst.meas_row_ptr[m + 1])
        rows = inst.meas_rows[lo:hi]
        local = {int(g): i for i, g in enumerate(rows.tolist())}
        probs: dict[int, float] = {}
        if self.null_lp[m] > -np.inf:
            probs[0] = math.exp(float(self.null_lp[m]))
        for c in range(int(inst.meas_class_ptr[m]), int(inst.meas_class_ptr[m + 1])):
            bits = [local[int(g)] for g in inst.class_rows_of(c).tolist()]
            pc = math.exp(float(self.cls_lp[c])) * 0.5 ** len(bits)
            if pc <= 0.0:
                continue
            for mask in range(1 << len(bits)):
                pattern = 0
                for i, b in enumerate(bits):
                    if mask >> i & 1:
                        pattern |= 1 << b
                probs[pattern] = probs.get(pattern, 0.0) + pc
        masks = [k for k, v in probs.items() if v > 0.0]
        pats = np.array([[(k >> i) & 1 for i in range(len(rows))] for k in masks], dtype=np.float64)
        cost = np.array([-math.log(probs[k]) for k in masks], dtype=np.float64)
        out = (self.graph.env_var[rows].astype(np.int64), pats.reshape(len(masks), len(rows)), cost)
        self._tables[m] = out
        return out

    def solution_cost(self, flags: np.ndarray, hard: np.ndarray) -> float:
        """Exact joint cost of the hard decision ``hard`` (see the module docstring)."""
        w = self.graph.prior_llr
        flipped = hard.astype(np.bool_)
        cost = 0.0
        for m in flags.tolist():
            var, pats, pcost = self.table(m)
            if not len(var):
                cost += float(pcost.min()) if len(pcost) else 0.0
                continue
            r = flipped[var].astype(np.float64)
            wr = w[var]
            cost += float(np.min(pcost + pats @ (wr * (1.0 - 2.0 * r))) + wr @ r)
            flipped[var] = False
        return cost + float(w[flipped].sum())

    def prediction(self, hard: np.ndarray) -> int:
        return int(np.count_nonzero(self.graph.obs[hard.astype(np.bool_)]) % 2)


def run_relay(
    graph: MergedGraph,
    session: RelaySession,
    state: BPState,
    syndrome: np.ndarray,
    flags: np.ndarray,
    *,
    iterations: int,
    legs: int,
    leg_iterations: int,
    gamma0: float,
    gamma_min: float,
    gamma_max: float,
    stop_converged: int,
    rng: np.random.Generator,
    min_sum: bool,
    alpha: float,
    damping: float,
) -> tuple[MergedResult, int | None]:
    """(result of leg 0, prediction of the cheapest converged leg or None)."""
    num_var = graph.num_var

    def leg(n: int, gamma: np.ndarray) -> MergedResult:
        return graph.run(
            state,
            syndrome,
            iterations=n,
            min_sum=min_sum,
            alpha=alpha,
            damping=damping,
            gamma=gamma,
        )

    solutions: list[tuple[float, int]] = []

    def record(res: MergedResult) -> None:
        if res.converged >= 0:
            solutions.append((session.solution_cost(flags, res.hard), session.prediction(res.hard)))

    first = leg(iterations, np.full(num_var, gamma0, dtype=np.float64))
    record(first)
    for _ in range(legs):
        if stop_converged and len(solutions) >= stop_converged:
            break
        state.reset_messages()
        record(leg(leg_iterations, rng.uniform(gamma_min, gamma_max, num_var)))
    return first, (min(solutions)[1] if solutions else None)
