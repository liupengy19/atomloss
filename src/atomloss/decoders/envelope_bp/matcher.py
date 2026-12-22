"""Per-shot matching of Envelope-BP: the edge weights of a ``PairTable`` in one numba pass, and a
matching graph per session whose weights are rewritten in place.

**Weights** (``pair_weights``). The rule of ``zgraph.PairTable`` (independent rule per key,
``-ln q`` or ``ln((1 - q) / q)``, the smaller weight of the two observables of a pair, observable
0 on ties) with the same floating-point operations in the same order as the numpy reference
(``1 - 2q`` per contribution after clipping ``q`` to ``[Q_CLIP, 1 - Q_CLIP]``, the sum of
``log(|1 - 2q| + 1e-300)`` and the count of negative factors per key, then ``exp``), so the weights
are bit-identical to it. ``from_marg`` reads posterior LLRs of the variables of the contributions
(``q = 1 / (1 + exp(clip(marg, -50, 50)))``, ``xz.posterior``) instead of flip probabilities.
With ``sum_merge`` (``parallel_merge = "sum"``, the original BeliefMatching rule) the
contributions of a key are added instead, ``q = sum_i q_i`` (each ``q_i`` clipped as above, the
sum clipped to ``[Q_CLIP, 1 - Q_CLIP]``).

**In-place matching** (``PairMatcher``). PyMatching rebuilds its internal matching graph
(``UserGraph::to_mwpm``) at the first decode of a new graph and after any edit, which at d = 9
costs about 20x the decode itself (0.15 ms). A PyMatching build with
``Matching.set_edge_weights`` (a patch of 2.4.0) instead rewrites the discretised weights and
observables of the graph it already built, with the normalising constant a rebuild would use, so
a decode gives the prediction of a graph built from scratch with these weights. The matcher
builds one graph of all pairs per session (``Matching.from_check_matrix``, virtual boundary,
edges in pair order, which it checks once) and then only sets its weights. Without that method
(stock PyMatching), with ``ATOMLOSS_PYMATCHING_IN_PLACE=0``, or for a shot with a pair without
contribution (infinite weight), it builds a new graph of the finite pairs for the shot, exactly as
``PairTable.matching`` does.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Literal

import numpy as np
import pymatching
import scipy.sparse as sp
from numba import njit

from atomloss.decoders.naive_matching import decode_or_zero

if TYPE_CHECKING:
    from atomloss.decoders.envelope_bp.zgraph import EdgeWeight, PairTable

ParallelMerge = Literal["xor", "sum"]

__all__ = [
    "IN_PLACE_ENV",
    "PARALLEL_MERGES",
    "Q_CLIP",
    "PairMatcher",
    "ParallelMerge",
    "check_merge",
    "decode_one",
    "in_place_available",
    "pair_weights",
    "warm_up",
]

log = logging.getLogger(__name__)

IN_PLACE_ENV = "ATOMLOSS_PYMATCHING_IN_PLACE"
Q_CLIP = 1e-14  # flip probabilities are clipped to [Q_CLIP, 1 - Q_CLIP]
PARALLEL_MERGES = ("xor", "sum")  # independent (XOR) rule, or the sum of the q (BeliefMatching)


def check_merge(merge: str) -> str:
    """``merge`` if it is one of ``PARALLEL_MERGES`` (ValueError otherwise)."""
    if merge not in PARALLEL_MERGES:
        raise ValueError(f"parallel merge must be one of {PARALLEL_MERGES}, got {merge!r}")
    return merge


def decode_one(matching: pymatching.Matching, syndrome: np.ndarray) -> tuple[bool, bool]:
    """(predicted flip, no perfect matching) of one uint8 [D] syndrome."""
    pred, unmatched = decode_or_zero(matching, syndrome.reshape(1, -1))
    flip = bool(pred[0, 0]) if pred.ndim == 2 and pred.shape[1] else False
    return flip, bool(unmatched[0])


def in_place_available() -> bool:
    """Whether the installed PyMatching can set edge weights in place (and it is not disabled by
    ``ATOMLOSS_PYMATCHING_IN_PLACE=0``)."""
    if os.environ.get(IN_PLACE_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    return callable(getattr(pymatching.Matching, "set_edge_weights", None))


@njit(cache=True)
def pair_weights(
    values: np.ndarray,
    var: np.ndarray,
    keys: np.ndarray,
    pair_key: np.ndarray,
    from_marg: bool,
    llr: bool,
    w_out: np.ndarray,
    obs_out: np.ndarray,
    log_abs: np.ndarray,
    negative: np.ndarray,
    count: np.ndarray,
    sum_merge: bool = False,
) -> bool:
    """Fill float64 [Q] ``w_out`` (inf for a pair without contribution) and uint64 [Q] ``obs_out``
    (observable of the kept key, 0 / 1) from contributions ``keys`` (int64 [K']): flip
    probabilities ``values[i]`` (float64 [K']), or with ``from_marg`` the posterior LLRs
    ``values[var[i]]``. ``pair_key``: int64 [Q, 2]; ``log_abs`` (float64), ``negative`` and
    ``count`` (int64) are [K] scratch (with ``sum_merge``, ``log_abs`` holds the sum of the
    ``q``). Returns whether every weight is finite."""
    num_keys = log_abs.shape[0]
    for k in range(num_keys):
        log_abs[k] = 0.0
        negative[k] = 0
        count[k] = 0
    for i in range(keys.shape[0]):
        if from_marg:
            m = values[var[i]]
            m = min(max(m, -50.0), 50.0)
            q = 1.0 / (1.0 + np.exp(m))
        else:
            q = values[i]
        q = min(max(q, Q_CLIP), 1.0 - Q_CLIP)
        k = keys[i]
        if sum_merge:
            log_abs[k] += q
        else:
            f = 1.0 - 2.0 * q
            log_abs[k] += np.log(np.abs(f) + 1e-300)
            if f < 0.0:
                negative[k] += 1
        count[k] += 1
    finite = True
    for p in range(pair_key.shape[0]):
        best = np.inf
        obs = 0
        for o in range(2):
            k = pair_key[p, o]
            if k < 0 or count[k] == 0:
                continue
            if sum_merge:
                qq = min(max(log_abs[k], Q_CLIP), 1.0 - Q_CLIP)
            else:
                prod = np.exp(log_abs[k])
                if negative[k] % 2 == 1:
                    prod = -prod
                qq = min(max(0.5 * (1.0 - prod), Q_CLIP), 1.0 - Q_CLIP)
            w = -np.log(qq) if not llr else np.log((1.0 - qq) / qq)
            if w < best:  # observable 1 only when strictly smaller
                best = w
                obs = o
        w_out[p] = best
        obs_out[p] = obs
        if best == np.inf:
            finite = False
    return finite


class PairMatcher:
    """Matching of the pairs of one ``PairTable`` with new weights every shot (one per session,
    not picklable; see the module docstring)."""

    def __init__(
        self,
        pairs: PairTable,
        edge_weight: EdgeWeight,
        *,
        in_place: bool | None = None,
        merge: ParallelMerge = "xor",
    ) -> None:
        self.pairs = pairs
        self.llr = edge_weight == "llr"
        self.sum_merge = check_merge(merge) == "sum"
        self.in_place = in_place_available() if in_place is None else in_place
        num_pairs, num_keys = pairs.num_pairs, pairs.num_keys
        self.pair_key = np.ascontiguousarray(pairs.pair_key, dtype=np.int64)
        self.w = np.empty(num_pairs, dtype=np.float64)
        self.obs = np.empty(num_pairs, dtype=np.uint64)
        self._log_abs = np.empty(num_keys, dtype=np.float64)
        self._negative = np.empty(num_keys, dtype=np.int64)
        self._count = np.empty(num_keys, dtype=np.int64)
        self._matching: pymatching.Matching | None = None
        self.graphs_built = 0  # PyMatching graphs built so far (one per shot on the stock path)

    def weights(
        self, values: np.ndarray, keys: np.ndarray, var: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """(float64 [Q] weights, uint64 [Q] observables, all finite) of contributions ``keys``
        with flip probabilities ``values``, or posterior LLRs ``values[var]`` when ``var`` is
        given. The arrays are the matcher's buffers, overwritten by the next call."""
        from_marg = var is not None
        finite = pair_weights(
            values,
            var if from_marg else keys,
            keys,
            self.pair_key,
            from_marg,
            self.llr,
            self.w,
            self.obs,
            self._log_abs,
            self._negative,
            self._count,
            self.sum_merge,
        )
        return self.w, self.obs, bool(finite)

    def decode(
        self,
        values: np.ndarray,
        keys: np.ndarray,
        syndrome: np.ndarray,
        var: np.ndarray | None = None,
    ) -> tuple[bool, bool]:
        """(prediction, unmatched) of uint8 matching-detector ``syndrome`` with the weights of
        ``weights(values, keys, var)``."""
        w, obs, finite = self.weights(values, keys, var)
        if not (self.in_place and finite):
            return decode_one(self.fresh_graph(w, obs), syndrome)
        matching = self._matching
        if matching is None:
            matching = self._persistent_graph(w, obs)
            if matching is None:
                return decode_one(self.fresh_graph(w, obs), syndrome)
        else:
            matching.set_edge_weights(w, obs)  # pyright: ignore[reportAttributeAccessIssue]
        return decode_one(matching, syndrome)

    def fresh_graph(self, w: np.ndarray, obs: np.ndarray) -> pymatching.Matching:
        """A new graph of the pairs with a finite weight (``PairTable.matching``)."""
        self.graphs_built += 1
        return self.pairs.graph(w, obs)

    def _persistent_graph(self, w: np.ndarray, obs: np.ndarray) -> pymatching.Matching | None:
        pairs = self.pairs
        h = pairs.H
        faults = sp.csc_matrix(obs.astype(np.uint8).reshape(1, -1))
        matching = pymatching.Matching.from_check_matrix(
            h, weights=w, faults_matrix=faults, use_virtual_boundary_node=True
        )
        self.graphs_built += 1
        # set_edge_weights takes the weights in edge order: pair order unless pymatching merged
        indptr, indices = h.indptr, h.indices
        edges = matching.edges()
        ordered = len(edges) == pairs.num_pairs and all(
            u == indices[indptr[c]]
            and (v is None if indptr[c + 1] - indptr[c] == 1 else v == indices[indptr[c] + 1])
            for c, (u, v, _) in enumerate(edges)
        )
        if not ordered:
            log.warning(
                "PyMatching reordered the edges of the projection graph; setting weights in place "
                "is disabled for this session"
            )
            self.in_place = False
            return None
        self._matching = matching
        return matching


_WARM = False


def warm_up() -> None:
    """Compile (or load from the on-disk cache) ``pair_weights`` with the production dtypes, once
    per process (``prepare`` calls it in the parent, before the workers fork)."""
    global _WARM
    if _WARM:
        return
    i64 = np.int64
    pair_key = np.array([[0, 1], [2, -1]], i64)
    keys = np.array([0, 1, 2, 2], i64)
    var = np.array([0, 1, 1, 2], i64)
    out = np.empty(2), np.empty(2, np.uint64)
    scratch = np.empty(3), np.empty(3, i64), np.empty(3, i64)
    for from_marg in (False, True):
        for llr in (False, True):
            for sum_merge in (False, True):
                pair_weights(
                    np.full(4, 0.25), var, keys, pair_key, from_marg, llr, *out, *scratch, sum_merge
                )
    _WARM = True
