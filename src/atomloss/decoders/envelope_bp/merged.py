"""MergedGraph: the static Tanner graph of merged-layout Envelope-BP, and its per-shot runs.

One variable per mechanism (detectors, observable) of an instance: the instance's mechanisms
(distinct), then one zero-prior mechanism (``P_ABSENT``) for every envelope row that coincides
with no mechanism. ``env_var[g]`` is the
variable of row ``g``, so the variable of mechanism ``j`` is ``y_j = e_j XOR (XOR of the rows of
the heralded measurements on j)`` and only the mixture factors change from shot to shot
(``bp.build_attachments``).

Variants of the factors, all built here:

- *exactly-one* (default): one mixture factor per heralded measurement with its herald priors;
- *OR relaxation* (``exactly_one = false``, ``or_relaxed_prior``): no factors; every row of a
  heralded measurement is XORed into the prior of its variable at its prior marginal
  ``q_g = 1/2 sum_{c containing g} pi_c`` (null class included in the normalisation), as if the
  rows were independent;
- *unheralded factors* (``unflagged_factors``): additionally one factor per measurement with rows
  whose herald is down, with the priors given no herald (the null class then dominates);
- *unheralded prior* (``unflagged_prior``, static): every variable's prior is XORed with
  ``1/2 sum_c P(c | no herald)`` over the rows of every measurement, a first-order model of the
  losses that were not heralded (it is applied whatever the shot's heralds).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from atomloss.decoders.envelope_bp.bp import build_attachments, run_bp_merged_avg

if TYPE_CHECKING:
    from atomloss.decoders.envelope_bp.instance import EnvelopeInstance

__all__ = ["P_ABSENT", "BPState", "MergedGraph", "MergedResult", "or_relaxed_prior"]

P_ABSENT = 1e-13  # prior of the mechanism added for an envelope row outside the error model


def _xor_into(p: np.ndarray, var: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``p`` with independent flips ``q`` XORed into variables ``var`` (repeats allowed)."""
    f = np.ones(len(p), dtype=np.float64)
    np.multiply.at(f, var, 1.0 - 2.0 * q)
    return 0.5 * (1.0 - (1.0 - 2.0 * p) * f)


@dataclass(slots=True, eq=False)
class BPState:
    """Messages and factor structure of one shot, kept between calls (relay legs)."""

    attachments: tuple[np.ndarray, ...]
    msg: np.ndarray  # float64 [E]: check-to-variable messages
    row_out: np.ndarray  # float64 [R]: factor-to-row messages
    memory: np.ndarray  # float64 [V]: marginals of the last iteration
    hard: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))

    def reset_messages(self) -> None:
        self.msg[:] = 0.0
        self.row_out[:] = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class MergedResult:
    marg: np.ndarray  # float64 [V]: posterior LLR of every variable
    hard: np.ndarray  # uint8 [V]: hard decision (marg < 0)
    converged: int  # first iteration whose hard decision satisfies every check, or -1


@dataclass(frozen=True, slots=True, eq=False)
class MergedGraph:
    """Static merged-layout Tanner graph of an instance (see the module docstring)."""

    num_detectors: int
    var_ptr: np.ndarray  # int32 [V + 1]: detectors of variable v (ascending)
    var_det: np.ndarray  # int32 [E]: one Tanner edge per entry
    obs: np.ndarray  # uint8 [V]
    p: np.ndarray  # float64 [V]: prior flip probability
    prior_llr: np.ndarray  # float64 [V]: ln((1 - p) / p)
    env_var: np.ndarray  # int32 [G]: variable of every envelope row
    num_added: int  # P_ABSENT variables
    chk_ptr: np.ndarray  # int32 [D + 1]
    chk_edge: np.ndarray  # int32 [E]
    edge_var: np.ndarray  # int32 [E]

    @classmethod
    def build(cls, inst: EnvelopeInstance, *, unflagged_prior: bool = False) -> MergedGraph:
        index: dict[tuple[tuple[int, ...], bool], int] = {}
        dets: list[tuple[int, ...]] = []
        obs: list[bool] = []
        p: list[float] = []
        for key, q in zip(inst.pauli_keys(), inst.pauli_p.tolist(), strict=True):
            if key in index:
                raise ValueError(f"the instance repeats the mechanism {key}")
            index[key] = len(p)
            dets.append(key[0])
            obs.append(key[1])
            p.append(q)
        env_var = np.empty(inst.num_env, dtype=np.int32)
        for g, key in enumerate(inst.env_keys()):
            v = index.get(key)
            if v is None:
                v = index[key] = len(p)
                dets.append(key[0])
                obs.append(key[1])
                p.append(P_ABSENT)
            env_var[g] = v
        num_var = len(p)
        var_ptr = np.zeros(num_var + 1, dtype=np.int32)
        var_ptr[1:] = np.cumsum([len(d) for d in dets])
        var_det = np.asarray([x for d in dets for x in d], dtype=np.int32)
        prob = np.asarray(p, dtype=np.float64)
        if unflagged_prior:
            prob = _xor_into(prob, *_unflagged_rows(inst, env_var))
        prob = np.clip(prob, P_ABSENT, 0.5)
        counts = np.bincount(var_det, minlength=inst.num_detectors)
        chk_ptr = np.zeros(inst.num_detectors + 1, dtype=np.int32)
        chk_ptr[1:] = np.cumsum(counts)
        return cls(
            num_detectors=inst.num_detectors,
            var_ptr=var_ptr,
            var_det=var_det,
            obs=np.asarray(obs, dtype=np.uint8),
            p=prob,
            prior_llr=np.log((1.0 - prob) / prob),
            env_var=env_var,
            num_added=num_var - inst.num_pauli,
            chk_ptr=chk_ptr,
            chk_edge=np.argsort(var_det, kind="stable").astype(np.int32),
            edge_var=np.repeat(np.arange(num_var, dtype=np.int32), np.diff(var_ptr)),
        )

    @property
    def num_var(self) -> int:
        return len(self.var_ptr) - 1

    def new_state(
        self,
        inst: EnvelopeInstance,
        flags: np.ndarray,
        cls_lp: np.ndarray,
        null_lp: np.ndarray,
        *,
        unflagged: np.ndarray | None = None,
        cls_lp_u: np.ndarray | None = None,
        null_lp_u: np.ndarray | None = None,
        prior_llr: np.ndarray | None = None,
    ) -> BPState:
        """Fresh messages and the factors of heralded measurements ``flags`` (int32, then the
        unheralded ``unflagged`` ones with priors ``cls_lp_u`` / ``null_lp_u``)."""
        flags = np.asarray(flags, dtype=np.int32)
        meas = flags
        if unflagged is not None and len(unflagged):
            meas = np.concatenate([flags, np.asarray(unflagged, dtype=np.int32)])
        att = build_attachments(
            meas,
            len(flags),
            self.num_var,
            self.env_var,
            inst.meas_row_ptr,
            inst.meas_rows,
            inst.meas_class_ptr,
            inst.class_row_ptr,
            inst.class_rows,
            cls_lp,
            null_lp,
            cls_lp if cls_lp_u is None else cls_lp_u,
            null_lp if null_lp_u is None else null_lp_u,
        )
        prior = self.prior_llr if prior_llr is None else prior_llr
        return BPState(
            attachments=att,
            msg=np.zeros(len(self.var_det), dtype=np.float64),
            row_out=np.zeros(len(att[1]), dtype=np.float64),
            memory=prior.copy(),
            hard=np.zeros(self.num_var, dtype=np.uint8),
        )

    def run(
        self,
        state: BPState,
        syndrome: np.ndarray,
        *,
        iterations: int,
        min_sum: bool = False,
        alpha: float = 1.0,
        damping: float = 0.0,
        gamma: np.ndarray | None = None,
        prior_llr: np.ndarray | None = None,
        stop_on_converge: bool = True,
        average_from: int = 0,
    ) -> MergedResult:
        """Run merged BP from ``state`` (updated in place) on uint8 [D] ``syndrome``.

        ``average_from = k > 0``: the result's ``marg`` is the mean of the marginals of
        iterations k, k + 1, ... (1-based), or those of the last iteration when fewer than k
        iterations ran or BP stopped early on a converged iteration (``bp.run_bp_merged_avg``);
        ``hard`` and ``state.memory`` stay those of the last iteration."""
        (
            fac_row_ptr,
            row_var,
            fac_cls_ptr,
            _,
            member,
            mem_ptr,
            slot_lp,
            att_ptr,
            att_row,
        ) = state.attachments
        num_var = self.num_var
        marg = np.zeros(num_var, dtype=np.float64)
        cls_post = np.zeros(len(slot_lp), dtype=np.float64)  # scratch: log class posteriors
        average = np.zeros(num_var if average_from > 0 else 0, dtype=np.float64)
        converged = run_bp_merged_avg(
            self.var_ptr,
            self.prior_llr if prior_llr is None else prior_llr,
            syndrome,
            self.chk_ptr,
            self.chk_edge,
            self.edge_var,
            fac_row_ptr,
            row_var,
            fac_cls_ptr,
            member,
            mem_ptr,
            slot_lp,
            att_ptr,
            att_row,
            state.msg,
            marg,
            state.row_out,
            cls_post,
            state.hard,
            np.zeros(num_var, dtype=np.float64) if gamma is None else gamma,
            state.memory,
            int(iterations),
            bool(min_sum),
            float(alpha),
            float(damping),
            bool(stop_on_converge),
            int(average_from),
            average,
        )
        return MergedResult(average if average_from > 0 else marg, state.hard.copy(), converged)


def _unflagged_rows(inst: EnvelopeInstance, env_var: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(variables, flip probabilities) of the static prior of the unheralded losses."""
    cls_lp_u, _ = inst.class_log_priors_unflagged()
    q = inst.row_marginals(cls_lp_u)
    return env_var[inst.meas_rows].astype(np.int64), q


def or_relaxed_prior(
    graph: MergedGraph,
    inst: EnvelopeInstance,
    flags: np.ndarray,
    row_q: np.ndarray,
) -> np.ndarray:
    """float64 [V] prior LLRs with every row of the heralded measurements ``flags`` XORed in at
    its prior marginal (``row_q``, aligned with ``inst.meas_rows``)."""
    flags = np.asarray(flags, dtype=np.int64)
    if not len(flags):
        return graph.prior_llr
    ptr = inst.meas_row_ptr.astype(np.int64)
    start = ptr[flags]
    lengths = ptr[flags + 1] - start
    offsets = np.arange(int(lengths.sum()), dtype=np.int64)
    offsets -= np.repeat(np.cumsum(lengths) - lengths, lengths)
    idx = np.repeat(start, lengths) + offsets
    var = graph.env_var[inst.meas_rows[idx]].astype(np.int64)
    p = np.clip(_xor_into(graph.p, var, row_q[idx]), 1e-15, 0.5)
    return np.log((1.0 - p) / p)
