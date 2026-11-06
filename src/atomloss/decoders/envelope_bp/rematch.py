"""Two-pass correlated BeliefMatching over the other basis (``x_rematch``).

BP runs on all detectors, so a Y-type mechanism (and any mechanism with detectors of both
bases) has one posterior ``q_v``, which BeliefMatching projects onto the Z graph as if the Z part
were independent of what happens on the X detectors. The rematch (Fowler / Cain style correlated
decoding) first matches the X detectors with the same posteriors (``Projection`` of the X tags of
the matching detectors' patches), then, for every mechanism with a Z part whose X part lies on a
matched X edge (key ``k``), lowers the weight of its Z keys to ``min(w, -ln P(v | k))`` with
``P(v | k) = q_v (1 - r) / q_k`` (``r``: the other contributions of ``k`` XORed, ``q_k`` the
key's flip probability), and matches the Z detectors with these weights. The prediction (and the
complementary gap of the gate) come from the second Z matching.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymatching
import scipy.sparse as sp

from atomloss.decoders.envelope_bp.xz import Projection, posterior
from atomloss.decoders.envelope_bp.zgraph import Q_CLIP, PairTable, decode_one

__all__ = ["XRematch", "decode_keys", "key_weights", "pair_weights"]


def key_weights(projection: Projection, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(float64 [K] ``-ln q_k`` weights, inf without a contribution; float64 [K]
    ``prod (1 - 2 q)`` of every key) of contribution probabilities ``q``."""
    k = projection.pairs.num_keys
    f = 1.0 - 2.0 * np.clip(q, Q_CLIP, 1.0 - Q_CLIP)
    log_abs = np.bincount(projection.key, weights=np.log(np.abs(f) + 1e-300), minlength=k)
    negative = np.bincount(projection.key, weights=(f < 0).astype(np.float64), minlength=k)
    present = np.bincount(projection.key, minlength=k) > 0
    prod = np.exp(log_abs) * np.where(negative % 2 == 1, -1.0, 1.0)
    qq = np.clip(0.5 * (1.0 - prod), Q_CLIP, 1.0 - Q_CLIP)
    return np.where(present, -np.log(qq), np.inf), prod


def pair_weights(pairs: PairTable, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(float64 [Q] pair weights, bool [Q] observable of the kept key) of key weights ``w``, as
    ``PairTable.weights`` (smaller weight, observable 0 on ties)."""
    k0, k1 = pairs.pair_key[:, 0], pairs.pair_key[:, 1]
    w0 = np.where(k0 >= 0, w[np.maximum(k0, 0)], np.inf)
    w1 = np.where(k1 >= 0, w[np.maximum(k1, 0)], np.inf)
    use1 = w1 < w0
    return np.where(use1, w1, w0), use1


def _matching(pairs: PairTable, w: np.ndarray) -> tuple[pymatching.Matching, np.ndarray]:
    pw, use1 = pair_weights(pairs, w)
    cols = np.flatnonzero(np.isfinite(pw))
    h = pairs.H if len(cols) == pairs.num_pairs else pairs.H[:, cols]
    faults = sp.csc_matrix(use1[cols].astype(np.uint8).reshape(1, -1))
    m = pymatching.Matching.from_check_matrix(
        h, weights=pw[cols], faults_matrix=faults, use_virtual_boundary_node=True
    )
    return m, use1


def decode_keys(pairs: PairTable, w: np.ndarray, syndrome: np.ndarray) -> tuple[bool, bool]:
    """(prediction, unmatched) of the matching with key weights ``w``."""
    return decode_one(_matching(pairs, w)[0], syndrome)


@dataclass(frozen=True, slots=True, eq=False)
class XRematch:
    """Data of the rematch (module docstring); picklable."""

    zproj: Projection  # the BeliefMatching projection (matching detectors)
    xproj: Projection  # the projection onto the other basis
    x_columns: np.ndarray  # int64: the other basis' detectors among the problem's
    x_pair: dict[tuple[int, int], int]  # (u, v) of an X pair (v = -1: boundary) -> pair
    x_sel: np.ndarray  # int64: X contributions of variables that also have Z contributions

    @classmethod
    def build(cls, zproj: Projection, xproj: Projection, x_columns: np.ndarray) -> XRematch:
        h = xproj.pairs.H.tocsc()
        index: dict[tuple[int, int], int] = {}
        for p in range(h.shape[1]):
            dets = sorted(h.indices[h.indptr[p] : h.indptr[p + 1]].tolist())
            index[(dets[0], dets[1]) if len(dets) == 2 else (dets[0], -1)] = p
        num_var = int(max(zproj.var.max(initial=-1), xproj.var.max(initial=-1))) + 1
        has_z = np.zeros(num_var, dtype=np.bool_)
        has_z[zproj.var] = True
        x_sel = np.flatnonzero(has_z[xproj.var]).astype(np.int64)
        return cls(zproj, xproj, np.asarray(x_columns, dtype=np.int64), index, x_sel)

    def _used_x_keys(self, w: np.ndarray, syndrome: np.ndarray) -> np.ndarray | None:
        pairs = self.xproj.pairs
        matching, use1 = _matching(pairs, w)
        try:
            edges = matching.decode_to_edges_array(syndrome)
        except ValueError:  # no perfect matching on the X graph: no rematch
            return None
        used = np.zeros(pairs.num_keys, dtype=np.bool_)
        for a, b in edges.tolist():
            if a < 0:
                a, b = b, a
            p = self.x_pair.get((min(a, b), max(a, b)) if b >= 0 else (a, -1))
            if p is not None:
                k = pairs.pair_key[p, int(use1[p])]
                if k >= 0:
                    used[k] = True
        return used

    def z_weights(self, marg: np.ndarray, det: np.ndarray) -> np.ndarray:
        """float64 [K] Z key weights after the X matching of uint8 [D] ``det`` (all of the
        problem's detectors) with posterior LLRs ``marg``."""
        q = posterior(marg)
        wz, _ = key_weights(self.zproj, q[self.zproj.var])
        syn_x = np.ascontiguousarray(det[self.x_columns])
        if not syn_x.any() or not len(self.x_sel):
            return wz
        qx = q[self.xproj.var]
        wx, prod = key_weights(self.xproj, qx)
        used = self._used_x_keys(wx, syn_x)
        if used is None:
            return wz
        sel = self.x_sel[used[self.xproj.key[self.x_sel]]]
        if not len(sel):
            return wz
        # P(v | its X key flipped) = q_v (1 - r) / q_k, r = XOR of the key's other contributions
        f = 1.0 - 2.0 * np.clip(qx[sel], Q_CLIP, 0.5 - 1e-12)
        rest = prod[self.xproj.key[sel]] / f
        q_k = 0.5 * (1.0 - prod[self.xproj.key[sel]])
        cond = np.clip(qx[sel] * 0.5 * (1.0 + rest) / np.maximum(q_k, Q_CLIP), Q_CLIP, 1.0)
        best = np.zeros(len(q))
        np.maximum.at(best, self.xproj.var[sel], cond)
        zsel = np.flatnonzero(best[self.zproj.var] > 0)
        out = wz.copy()
        np.minimum.at(out, self.zproj.key[zsel], -np.log(best[self.zproj.var[zsel]]))
        return out
