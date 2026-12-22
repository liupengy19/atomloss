"""Numba kernels of Envelope-BP: sum-product belief propagation with exactly-one loss factors.

**Factor graph of one shot.** Binary variables are error mechanisms (any number of detectors,
hyperedges allowed) and the envelope rows of the heralded measurements; parity checks are the
detectors with their observed syndrome bits. Every heralded measurement ``m`` adds one *mixture
factor* over its rows ``f_g`` (``g`` in the union of the rows of its candidate loss classes)::

    Psi_m(f) = sum_c pi_c prod_g phi_cg(f_g),   phi_cg = 1/2 if g in c, else [f_g = 0],

where class slot 0 is the null class (a false herald, no rows). The class is summed out inside the
factor, so its messages are exact and cost O(classes x rows). With incoming row LLRs ``mu_g``
(``log P(f_g = 0) / P(f_g = 1)``) and ``T_c = pi_c prod_g t_cg`` (``t_cg = 1/2`` for ``g in c``,
else ``sigmoid(mu_g) = P(f_g = 0)``), the message to row ``g`` is::

    L(Psi -> g) = log(1 + sum_{c not containing g} T_c / sigmoid(mu_g) / sum_{c containing g} T_c),

which is >= 0 (a factor only ever pushes a row towards "not flipped"; LLR_CLIP when no class
contains ``g``), and the class posterior is proportional to ``T_c``.

**Two layouts.**

- *Separate variables* (``build_shot_graph`` + ``run_bp``): mechanisms first, then one variable per
  row of every heralded measurement, each with its own detectors. Used by the ``icm`` mode, whose
  class search needs the class posteriors; its mixture update can also run max-product
  (``min_sum``).
- *Merged variables* (``build_attachments`` + ``run_bp_merged``): every row coincides with a
  mechanism ``j`` of the static Tanner graph (``merged.MergedGraph`` adds a zero-prior mechanism
  where none does), and the variable of ``j`` is ``y_j = e_j XOR (XOR of the rows attached to
  j)``. The XOR is resolved locally with the box-plus, so separate mechanism and row variables on
  the same checks (one 4-cycle per row) never appear. The intrinsic LLR of ``y_j`` is
  ``boxplus(prior_j, messages of its attached rows)``; the input of an attached row is
  ``boxplus(prior_j, check sum of j, the other attached rows)``. Mixture nodes are always
  sum-product here; ``min_sum`` changes the check nodes only.

**Check nodes**: sum-product (tanh rule with prefix/suffix products) or normalized min-sum
(``alpha * sign * min``). **Memory** (Relay-BP / DMem-BP): the prior of variable ``v`` at an
iteration is ``(1 - gamma_v) * base_v + gamma_v * M_v``, where ``base_v`` is its intrinsic LLR and
``M_v`` its marginal at the previous iteration (``memory``, updated in place, so it carries over
between calls). Every message is clipped to ``±LLR_CLIP``. A run stops early (``stop_on_converge``)
once the hard decision of the marginals satisfies every check (the separate layout also requires
every factor to have a class that contains all its flipped rows).

Index arrays are int32, flags and bits uint8, values float64, so each kernel compiles once
(``warm_up``); ``cache=True`` keeps the machine code on disk for later processes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit

__all__ = [
    "LLR_CLIP",
    "boxplus",
    "build_attachments",
    "build_shot_graph",
    "check_update",
    "log_sigmoid",
    "mixture_update",
    "mixture_update_rows",
    "run_bp",
    "run_bp_merged",
    "run_bp_merged_avg",
    "warm_up",
]

# A float64 scalar inside a kernel (pyright sees numpy indexing results as arrays).
type Real = Any

LLR_CLIP = 30.0
LOG_HALF = float(np.log(0.5))
_ATANH_EDGE = 1.0 - 1e-15  # |prod of tanh| below 1, so 2 atanh stays finite


@njit(cache=True)
def log_sigmoid(x: Real) -> float:
    """``log(1 / (1 + exp(-x)))`` = log P(bit = 0) of an LLR ``x``, computed stably."""
    if x >= 0:
        return -np.log1p(np.exp(-x))
    return x - np.log1p(np.exp(x))


@njit(cache=True)
def boxplus(a: Real, b: Real) -> float:
    """LLR of the XOR of two independent bits with LLRs ``a`` and ``b``."""
    s = 1.0 if (a >= 0) == (b >= 0) else -1.0
    return s * min(abs(a), abs(b)) + np.log1p(np.exp(-abs(a + b))) - np.log1p(np.exp(-abs(a - b)))


@njit(cache=True)
def _clip(x: Real) -> float:
    if x > LLR_CLIP:
        return LLR_CLIP
    if x < -LLR_CLIP:
        return -LLR_CLIP
    return x


@njit(cache=True)
def check_update(
    syndrome: np.ndarray,  # uint8 [D]
    chk_ptr: np.ndarray,  # int32 [D + 1]: Tanner edges of check c
    chk_edge: np.ndarray,  # int32: Tanner edge ids (positions in var_det)
    edge_var: np.ndarray,  # int32: variable of each Tanner edge
    marg: np.ndarray,  # float64 [V]: current marginals (prior + all check messages)
    msg: np.ndarray,  # float64 [E]: check-to-variable messages, updated in place
    min_sum: bool,
    alpha: float,
    buf: np.ndarray,  # float64 [2 * max degree]
) -> None:
    """Check-to-variable messages from the extrinsic inputs ``marg[v] - msg[e]``."""
    for c in range(chk_ptr.shape[0] - 1):
        lo = chk_ptr[c]
        deg = chk_ptr[c + 1] - lo
        if deg == 0:
            continue
        sign = -1.0 if syndrome[c] else 1.0
        if min_sum:
            min1 = np.inf
            min2 = np.inf
            arg = -1
            for k in range(deg):
                e = chk_edge[lo + k]
                x = marg[edge_var[e]] - msg[e]
                buf[k] = x
                if x < 0:
                    sign = -sign
                a = abs(x)
                if a < min1:
                    min2 = min1
                    min1 = a
                    arg = k
                elif a < min2:
                    min2 = a
            for k in range(deg):
                e = chk_edge[lo + k]
                s = -sign if buf[k] < 0 else sign
                msg[e] = _clip(alpha * s * (min2 if k == arg else min1))
        else:
            for k in range(deg):
                e = chk_edge[lo + k]
                buf[k] = np.tanh(0.5 * _clip(marg[edge_var[e]] - msg[e]))
            prod = 1.0
            for k in range(deg):  # prefix products
                buf[deg + k] = prod
                prod *= buf[k]
            prod = 1.0
            for k in range(deg - 1, -1, -1):  # suffix products
                e = chk_edge[lo + k]
                t = buf[deg + k] * prod * sign
                prod *= buf[k]
                t = min(max(t, -_ATANH_EDGE), _ATANH_EDGE)
                msg[e] = _clip(2.0 * np.arctanh(t))


# ------------------------------------------------------------------------------------------------
# Mixture factors
# ------------------------------------------------------------------------------------------------


@njit(cache=True)
def mixture_update_rows(
    fac_row_ptr: np.ndarray,  # int32 [F + 1]: rows of factor f
    fac_cls_ptr: np.ndarray,  # int32 [F + 1]: class slots of factor f (the first is null)
    member: np.ndarray,  # uint8: slot s, local row i at mem_ptr[s] + i
    mem_ptr: np.ndarray,  # int32 [S + 1]
    cls_lp: np.ndarray,  # float64 [S]: log prior of every slot (-inf: impossible)
    row_in: np.ndarray,  # float64 [R]: incoming row LLRs
    row_out: np.ndarray,  # float64 [R]: factor-to-row LLRs (output)
    cls_post: np.ndarray,  # float64 [S]: unnormalized log class posteriors (output)
) -> None:
    """Exact sum-product messages of the mixture factors (see the module docstring)."""
    for f in range(fac_row_ptr.shape[0] - 1):
        r0 = fac_row_ptr[f]
        nrow = fac_row_ptr[f + 1] - r0
        s0 = fac_cls_ptr[f]
        s1 = fac_cls_ptr[f + 1]
        for s in range(s0, s1):
            log_t = cls_lp[s]
            for i in range(nrow):
                if member[mem_ptr[s] + i]:
                    log_t += LOG_HALF
                else:
                    log_t += log_sigmoid(row_in[r0 + i])
            cls_post[s] = log_t
        for i in range(nrow):
            lt0 = log_sigmoid(row_in[r0 + i])
            a_in = -np.inf
            a_out = -np.inf
            for s in range(s0, s1):
                val = cls_post[s]
                if val == -np.inf:
                    continue
                if member[mem_ptr[s] + i]:
                    a_in = np.logaddexp(a_in, val)
                else:
                    a_out = np.logaddexp(a_out, val - lt0)
            if a_in == -np.inf:
                out = LLR_CLIP
            elif a_out == -np.inf:
                out = 0.0
            else:
                out = np.logaddexp(0.0, a_out - a_in)
            row_out[r0 + i] = min(out, LLR_CLIP)


@njit(cache=True)
def mixture_update(
    num_pauli: int,
    fac_row_ptr: np.ndarray,  # int32 [F + 1]: rows of factor f are variables num_pauli + r
    fac_cls_ptr: np.ndarray,  # int32 [F + 1]
    member: np.ndarray,  # uint8
    mem_ptr: np.ndarray,  # int32 [S + 1]
    cls_lp: np.ndarray,  # float64 [S]
    msg_sum: np.ndarray,  # float64 [V]: sum of the check messages of every variable
    mix: np.ndarray,  # float64 [V]: factor-to-row LLRs of the row variables (output)
    cls_post: np.ndarray,  # float64 [S] (output)
    max_product: bool,
) -> None:
    """Mixture messages of the separate layout: the input of a row variable is its check sum.
    ``max_product`` replaces the log-sum-exps by maxima."""
    for f in range(fac_row_ptr.shape[0] - 1):
        r0 = fac_row_ptr[f]
        nrow = fac_row_ptr[f + 1] - r0
        s0 = fac_cls_ptr[f]
        s1 = fac_cls_ptr[f + 1]
        for s in range(s0, s1):
            log_t = cls_lp[s]
            for i in range(nrow):
                if member[mem_ptr[s] + i]:
                    log_t += LOG_HALF
                else:
                    log_t += log_sigmoid(msg_sum[num_pauli + r0 + i])
            cls_post[s] = log_t
        for i in range(nrow):
            v = num_pauli + r0 + i
            lt0 = log_sigmoid(msg_sum[v])
            a_in = -np.inf
            a_out = -np.inf
            for s in range(s0, s1):
                val = cls_post[s]
                if val == -np.inf:
                    continue
                if member[mem_ptr[s] + i]:
                    a_in = max(a_in, val) if max_product else np.logaddexp(a_in, val)
                else:
                    val -= lt0
                    a_out = max(a_out, val) if max_product else np.logaddexp(a_out, val)
            if a_in == -np.inf:
                out = LLR_CLIP
            elif a_out == -np.inf:
                out = 0.0
            elif max_product:
                out = max(0.0, a_out - a_in)
            else:
                out = np.logaddexp(0.0, a_out - a_in)
            mix[v] = min(out, LLR_CLIP)


@njit(cache=True)
def _factor_slots(
    meas: np.ndarray,  # int32 [F]: measurement of every factor
    n_flag: int,  # factors < n_flag use (cls_lp, null_lp), the others (cls_lp_u, null_lp_u)
    meas_row_ptr: np.ndarray,
    meas_rows: np.ndarray,
    meas_class_ptr: np.ndarray,
    class_row_ptr: np.ndarray,
    class_rows: np.ndarray,
    cls_lp: np.ndarray,
    null_lp: np.ndarray,
    cls_lp_u: np.ndarray,
    null_lp_u: np.ndarray,
):
    """Class slots of the factors: (fac_row_ptr, fac_cls_ptr, cls_global, member, mem_ptr,
    slot_lp). Slot ``fac_cls_ptr[f]`` is the null class (global id -1)."""
    num_fac = meas.shape[0]
    nrows = 0
    nslots = 0
    nmem = 0
    for f in range(num_fac):
        m = meas[f]
        nr = meas_row_ptr[m + 1] - meas_row_ptr[m]
        nc = meas_class_ptr[m + 1] - meas_class_ptr[m] + 1
        nrows += nr
        nslots += nc
        nmem += nr * nc
    fac_row_ptr = np.zeros(num_fac + 1, np.int32)
    fac_cls_ptr = np.zeros(num_fac + 1, np.int32)
    cls_global = np.full(nslots, -1, np.int32)
    member = np.zeros(nmem, np.uint8)
    mem_ptr = np.zeros(nslots + 1, np.int32)
    slot_lp = np.empty(nslots, np.float64)
    r = 0
    slot = 0
    moff = 0
    for f in range(num_fac):
        m = meas[f]
        r0 = meas_row_ptr[m]
        nr = meas_row_ptr[m + 1] - r0
        flagged = f < n_flag
        mem_ptr[slot] = moff
        slot_lp[slot] = null_lp[m] if flagged else null_lp_u[m]
        moff += nr
        slot += 1
        for c in range(meas_class_ptr[m], meas_class_ptr[m + 1]):
            cls_global[slot] = c
            mem_ptr[slot] = moff
            slot_lp[slot] = cls_lp[c] if flagged else cls_lp_u[c]
            for k in range(class_row_ptr[c], class_row_ptr[c + 1]):
                g = class_rows[k]
                for i in range(nr):
                    if meas_rows[r0 + i] == g:
                        member[moff + i] = 1
                        break
            moff += nr
            slot += 1
        r += nr
        fac_row_ptr[f + 1] = r
        fac_cls_ptr[f + 1] = slot
    mem_ptr[nslots] = moff
    return fac_row_ptr, fac_cls_ptr, cls_global, member, mem_ptr, slot_lp


# ------------------------------------------------------------------------------------------------
# Merged layout
# ------------------------------------------------------------------------------------------------


@njit(cache=True)
def build_attachments(
    meas: np.ndarray,  # int32 [F]: heralded measurements, then the unheralded ones (if any)
    n_flag: int,
    num_var: int,
    env_var: np.ndarray,  # int32 [G]: mechanism variable of every envelope row
    meas_row_ptr: np.ndarray,  # int32 [M + 1]
    meas_rows: np.ndarray,  # int32: union of the class rows of m (ascending)
    meas_class_ptr: np.ndarray,  # int32 [M + 1]
    class_row_ptr: np.ndarray,  # int32 [C + 1]
    class_rows: np.ndarray,  # int32
    cls_lp: np.ndarray,  # float64 [C]: class log priors given a herald
    null_lp: np.ndarray,  # float64 [M]
    cls_lp_u: np.ndarray,  # float64 [C]: given no herald (unheralded factors)
    null_lp_u: np.ndarray,  # float64 [M]
):
    """Mixture factors of one shot attached to the static mechanism variables.

    Returns (fac_row_ptr, row_var, fac_cls_ptr, cls_global, member, mem_ptr, slot_lp, att_ptr,
    att_row): ``row_var`` is the variable of every factor row, ``att_ptr`` / ``att_row`` the
    factor rows attached to every variable (CSR).
    """
    fac_row_ptr, fac_cls_ptr, cls_global, member, mem_ptr, slot_lp = _factor_slots(
        meas,
        n_flag,
        meas_row_ptr,
        meas_rows,
        meas_class_ptr,
        class_row_ptr,
        class_rows,
        cls_lp,
        null_lp,
        cls_lp_u,
        null_lp_u,
    )
    nrows = fac_row_ptr[meas.shape[0]]
    row_var = np.empty(nrows, np.int32)
    for f in range(meas.shape[0]):
        m = meas[f]
        r0 = meas_row_ptr[m]
        for i in range(fac_row_ptr[f + 1] - fac_row_ptr[f]):
            row_var[fac_row_ptr[f] + i] = env_var[meas_rows[r0 + i]]
    att_ptr = np.zeros(num_var + 1, np.int32)
    for i in range(nrows):
        att_ptr[row_var[i] + 1] += 1
    for v in range(num_var):
        att_ptr[v + 1] += att_ptr[v]
    fill = att_ptr[:-1].copy()
    att_row = np.empty(nrows, np.int32)
    for i in range(nrows):
        v = row_var[i]
        att_row[fill[v]] = i
        fill[v] += 1
    return (
        fac_row_ptr,
        row_var,
        fac_cls_ptr,
        cls_global,
        member,
        mem_ptr,
        slot_lp,
        att_ptr,
        att_row,
    )


@njit(cache=True)
def _row_inputs(
    prior_llr: np.ndarray,
    lchk: np.ndarray,
    row_var: np.ndarray,
    att_ptr: np.ndarray,
    att_row: np.ndarray,
    row_out: np.ndarray,
    row_in: np.ndarray,
) -> None:
    """Input of every factor row: boxplus(prior, check sum, the other rows on its variable)."""
    for i in range(row_var.shape[0]):
        v = row_var[i]
        x = boxplus(prior_llr[v], lchk[v])
        for k in range(att_ptr[v], att_ptr[v + 1]):
            j = att_row[k]
            if j != i:
                x = boxplus(x, row_out[j])
        row_in[i] = _clip(x)


@njit(cache=True)
def run_bp_merged_avg(
    var_ptr: np.ndarray,  # int32 [V + 1]: Tanner edges of variable v are var_ptr[v]:var_ptr[v+1]
    prior_llr: np.ndarray,  # float64 [V]
    syndrome: np.ndarray,  # uint8 [D]
    chk_ptr: np.ndarray,  # int32 [D + 1]
    chk_edge: np.ndarray,  # int32 [E]
    edge_var: np.ndarray,  # int32 [E]
    fac_row_ptr: np.ndarray,
    row_var: np.ndarray,
    fac_cls_ptr: np.ndarray,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_lp: np.ndarray,
    att_ptr: np.ndarray,
    att_row: np.ndarray,
    msg: np.ndarray,  # float64 [E]: check-to-variable messages (in/out)
    marg: np.ndarray,  # float64 [V]: posterior LLRs (output)
    row_out: np.ndarray,  # float64 [R]: factor-to-row messages (in/out)
    cls_post: np.ndarray,  # float64 [S]: log class posteriors (output)
    hard: np.ndarray,  # uint8 [V]: hard decision of marg (output)
    gamma: np.ndarray,  # float64 [V]: memory strengths
    memory: np.ndarray,  # float64 [V]: marginals of the previous iteration (in/out)
    max_iter: int,
    min_sum: bool,
    alpha: float,
    damping: float,
    stop_on_converge: bool,
    average_from: int,  # > 0: also average the marginals of iterations >= average_from (1-based)
    average: np.ndarray,  # float64 [V]: the averaged marginals (output, if average_from > 0)
) -> int:
    """``run_bp_merged`` that can also average the marginals over the late iterations:
    ``average_from = k > 0``: ``average`` is the mean of the marginals of iterations k, k + 1,
    ... (1-based) up to the last one run, or the marginals of the last iteration when fewer than
    k iterations ran or the run stopped early on a converged iteration (whose marginals then
    satisfy every check)."""
    num_var = marg.shape[0]
    nrows = row_var.shape[0]
    max_deg = 0
    for c in range(chk_ptr.shape[0] - 1):
        max_deg = max(max_deg, chk_ptr[c + 1] - chk_ptr[c])
    buf = np.empty(2 * max_deg + 2, np.float64)
    lchk = np.empty(num_var, np.float64)
    intrinsic = np.empty(num_var, np.float64)
    row_in = np.empty(nrows, np.float64)
    old_out = np.empty(nrows, np.float64)
    converged_at = -1
    n_avg = 0
    if average_from > 0:
        average[:] = 0.0
    for it in range(max_iter):
        for v in range(num_var):
            acc = 0.0
            for e in range(var_ptr[v], var_ptr[v + 1]):
                acc += msg[e]
            lchk[v] = acc
        _row_inputs(prior_llr, lchk, row_var, att_ptr, att_row, row_out, row_in)
        old_out[:] = row_out
        mixture_update_rows(
            fac_row_ptr, fac_cls_ptr, member, mem_ptr, slot_lp, row_in, row_out, cls_post
        )
        if damping > 0.0:
            for i in range(nrows):
                row_out[i] = (1.0 - damping) * row_out[i] + damping * old_out[i]
        for v in range(num_var):
            x = prior_llr[v]
            for k in range(att_ptr[v], att_ptr[v + 1]):
                x = boxplus(x, row_out[att_row[k]])
            intrinsic[v] = x
            marg[v] = (1.0 - gamma[v]) * x + gamma[v] * memory[v] + lchk[v]
        check_update(syndrome, chk_ptr, chk_edge, edge_var, marg, msg, min_sum, alpha, buf)
        for v in range(num_var):
            acc = 0.0
            for e in range(var_ptr[v], var_ptr[v + 1]):
                acc += msg[e]
            marg[v] = (1.0 - gamma[v]) * intrinsic[v] + gamma[v] * memory[v] + acc
            memory[v] = marg[v]
            hard[v] = 1 if marg[v] < 0 else 0
        if average_from > 0 and it + 1 >= average_from:
            for v in range(num_var):
                average[v] += marg[v]
            n_avg += 1
        ok = True
        for c in range(chk_ptr.shape[0] - 1):
            parity = 0
            for k in range(chk_ptr[c], chk_ptr[c + 1]):
                parity ^= hard[edge_var[chk_edge[k]]]
            if parity != syndrome[c]:
                ok = False
                break
        if ok:
            if converged_at < 0:
                converged_at = it
            if stop_on_converge:
                n_avg = 0  # stopped on a converged iteration: keep its marginals
                break
    if average_from > 0:
        if n_avg == 0:
            average[:] = marg
        else:
            for v in range(num_var):
                average[v] /= n_avg
    # class posteriors consistent with the final messages
    for v in range(num_var):
        acc = 0.0
        for e in range(var_ptr[v], var_ptr[v + 1]):
            acc += msg[e]
        lchk[v] = acc
    _row_inputs(prior_llr, lchk, row_var, att_ptr, att_row, row_out, row_in)
    mixture_update_rows(
        fac_row_ptr, fac_cls_ptr, member, mem_ptr, slot_lp, row_in, old_out, cls_post
    )
    return converged_at


@njit(cache=True)
def run_bp_merged(
    var_ptr: np.ndarray,
    prior_llr: np.ndarray,
    syndrome: np.ndarray,
    chk_ptr: np.ndarray,
    chk_edge: np.ndarray,
    edge_var: np.ndarray,
    fac_row_ptr: np.ndarray,
    row_var: np.ndarray,
    fac_cls_ptr: np.ndarray,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_lp: np.ndarray,
    att_ptr: np.ndarray,
    att_row: np.ndarray,
    msg: np.ndarray,
    marg: np.ndarray,
    row_out: np.ndarray,
    cls_post: np.ndarray,
    hard: np.ndarray,
    gamma: np.ndarray,
    memory: np.ndarray,
    max_iter: int,
    min_sum: bool,
    alpha: float,
    damping: float,
    stop_on_converge: bool,
) -> int:
    """Merged-layout (memory) BP in place; returns the first iteration whose hard decision
    satisfies every check, or -1. ``msg`` and ``row_out`` carry over between calls (arguments as
    ``run_bp_merged_avg``, without the average)."""
    return run_bp_merged_avg(
        var_ptr,
        prior_llr,
        syndrome,
        chk_ptr,
        chk_edge,
        edge_var,
        fac_row_ptr,
        row_var,
        fac_cls_ptr,
        member,
        mem_ptr,
        slot_lp,
        att_ptr,
        att_row,
        msg,
        marg,
        row_out,
        cls_post,
        hard,
        gamma,
        memory,
        max_iter,
        min_sum,
        alpha,
        damping,
        stop_on_converge,
        0,
        np.empty(0, np.float64),
    )


# ------------------------------------------------------------------------------------------------
# Separate layout
# ------------------------------------------------------------------------------------------------


@njit(cache=True)
def build_shot_graph(
    meas: np.ndarray,  # int32 [F]: heralded measurements
    num_detectors: int,
    pauli_ptr: np.ndarray,  # int32 [P + 1]
    pauli_det: np.ndarray,  # int32
    env_ptr: np.ndarray,  # int32 [G + 1]
    env_det: np.ndarray,  # int32
    meas_row_ptr: np.ndarray,
    meas_rows: np.ndarray,
    meas_class_ptr: np.ndarray,
    class_row_ptr: np.ndarray,
    class_rows: np.ndarray,
    cls_lp: np.ndarray,
    null_lp: np.ndarray,
):
    """Tanner graph of one shot with one variable per mechanism, then per factor row.

    Returns (var_ptr, var_det, fac_row_ptr, fac_cls_ptr, cls_global, member, mem_ptr, slot_lp,
    chk_ptr, chk_edge, edge_var).
    """
    fac_row_ptr, fac_cls_ptr, cls_global, member, mem_ptr, slot_lp = _factor_slots(
        meas,
        meas.shape[0],
        meas_row_ptr,
        meas_rows,
        meas_class_ptr,
        class_row_ptr,
        class_rows,
        cls_lp,
        null_lp,
        cls_lp,
        null_lp,
    )
    num_pauli = pauli_ptr.shape[0] - 1
    num_rows = fac_row_ptr[meas.shape[0]]
    nnz_p = pauli_ptr[num_pauli]
    nnz = nnz_p
    for f in range(meas.shape[0]):
        m = meas[f]
        for k in range(meas_row_ptr[m], meas_row_ptr[m + 1]):
            g = meas_rows[k]
            nnz += env_ptr[g + 1] - env_ptr[g]
    num_var = num_pauli + num_rows
    var_ptr = np.empty(num_var + 1, np.int32)
    var_det = np.empty(nnz, np.int32)
    var_ptr[: num_pauli + 1] = pauli_ptr
    var_det[:nnz_p] = pauli_det[:nnz_p]
    v = num_pauli
    pos = nnz_p
    for f in range(meas.shape[0]):
        m = meas[f]
        for k in range(meas_row_ptr[m], meas_row_ptr[m + 1]):
            g = meas_rows[k]
            for q in range(env_ptr[g], env_ptr[g + 1]):
                var_det[pos] = env_det[q]
                pos += 1
            v += 1
            var_ptr[v] = pos
    chk_ptr = np.zeros(num_detectors + 1, np.int32)
    for e in range(nnz):
        chk_ptr[var_det[e] + 1] += 1
    for c in range(num_detectors):
        chk_ptr[c + 1] += chk_ptr[c]
    fill = chk_ptr[:-1].copy()
    chk_edge = np.empty(nnz, np.int32)
    for e in range(nnz):
        c = var_det[e]
        chk_edge[fill[c]] = e
        fill[c] += 1
    edge_var = np.empty(nnz, np.int32)
    for w in range(num_var):
        for e in range(var_ptr[w], var_ptr[w + 1]):
            edge_var[e] = w
    return (
        var_ptr,
        var_det,
        fac_row_ptr,
        fac_cls_ptr,
        cls_global,
        member,
        mem_ptr,
        slot_lp,
        chk_ptr,
        chk_edge,
        edge_var,
    )


@njit(cache=True)
def _feasible(
    num_pauli: int,
    marg: np.ndarray,
    syndrome: np.ndarray,
    chk_ptr: np.ndarray,
    chk_edge: np.ndarray,
    edge_var: np.ndarray,
    fac_row_ptr: np.ndarray,
    fac_cls_ptr: np.ndarray,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_lp: np.ndarray,
    hard: np.ndarray,
) -> bool:
    """Hard decision of ``marg`` (into ``hard``): does it satisfy every check, and does every
    factor have a possible class that contains all its flipped rows?"""
    for v in range(marg.shape[0]):
        hard[v] = 1 if marg[v] < 0 else 0
    for c in range(chk_ptr.shape[0] - 1):
        parity = 0
        for k in range(chk_ptr[c], chk_ptr[c + 1]):
            parity ^= hard[edge_var[chk_edge[k]]]
        if parity != syndrome[c]:
            return False
    for f in range(fac_row_ptr.shape[0] - 1):
        r0 = fac_row_ptr[f]
        nrow = fac_row_ptr[f + 1] - r0
        ok = False
        for s in range(fac_cls_ptr[f], fac_cls_ptr[f + 1]):
            if slot_lp[s] == -np.inf:
                continue
            good = True
            for i in range(nrow):
                if hard[num_pauli + r0 + i] and not member[mem_ptr[s] + i]:
                    good = False
                    break
            if good:
                ok = True
                break
        if not ok:
            return False
    return True


@njit(cache=True)
def run_bp(
    num_pauli: int,
    var_ptr: np.ndarray,  # int32 [V + 1]
    pauli_llr: np.ndarray,  # float64 [V]: prior LLRs of the mechanisms (rows: unused)
    syndrome: np.ndarray,  # uint8 [D]
    chk_ptr: np.ndarray,
    chk_edge: np.ndarray,
    edge_var: np.ndarray,
    fac_row_ptr: np.ndarray,
    fac_cls_ptr: np.ndarray,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_lp: np.ndarray,
    msg: np.ndarray,  # float64 [E] (in/out)
    marg: np.ndarray,  # float64 [V] (output)
    mix: np.ndarray,  # float64 [V]: factor-to-row messages (output)
    cls_post: np.ndarray,  # float64 [S] (output)
    hard: np.ndarray,  # uint8 [V] (output)
    gamma: np.ndarray,  # float64 [V]
    memory: np.ndarray,  # float64 [V] (in/out)
    max_iter: int,
    min_sum: bool,
    alpha: float,
    stop_on_converge: bool,
) -> int:
    """Separate-layout (memory) BP in place; returns the first feasible iteration or -1.
    ``min_sum`` makes the check nodes normalized min-sum and the mixtures max-product."""
    num_var = marg.shape[0]
    max_deg = 0
    for c in range(chk_ptr.shape[0] - 1):
        max_deg = max(max_deg, chk_ptr[c + 1] - chk_ptr[c])
    buf = np.empty(2 * max_deg + 2, np.float64)
    msg_sum = np.empty(num_var, np.float64)
    base = np.empty(num_var, np.float64)
    converged_at = -1
    for it in range(max_iter):
        for v in range(num_var):
            acc = 0.0
            for e in range(var_ptr[v], var_ptr[v + 1]):
                acc += msg[e]
            msg_sum[v] = acc
        mixture_update(
            num_pauli,
            fac_row_ptr,
            fac_cls_ptr,
            member,
            mem_ptr,
            slot_lp,
            msg_sum,
            mix,
            cls_post,
            min_sum,
        )
        for v in range(num_var):
            base[v] = pauli_llr[v] if v < num_pauli else mix[v]
            marg[v] = (1.0 - gamma[v]) * base[v] + gamma[v] * memory[v] + msg_sum[v]
        check_update(syndrome, chk_ptr, chk_edge, edge_var, marg, msg, min_sum, alpha, buf)
        for v in range(num_var):
            acc = 0.0
            for e in range(var_ptr[v], var_ptr[v + 1]):
                acc += msg[e]
            marg[v] = (1.0 - gamma[v]) * base[v] + gamma[v] * memory[v] + acc
            memory[v] = marg[v]
        if _feasible(
            num_pauli,
            marg,
            syndrome,
            chk_ptr,
            chk_edge,
            edge_var,
            fac_row_ptr,
            fac_cls_ptr,
            member,
            mem_ptr,
            slot_lp,
            hard,
        ):
            if converged_at < 0:
                converged_at = it
            if stop_on_converge:
                break
    for v in range(num_var):
        acc = 0.0
        for e in range(var_ptr[v], var_ptr[v + 1]):
            acc += msg[e]
        msg_sum[v] = acc
    mixture_update(
        num_pauli,
        fac_row_ptr,
        fac_cls_ptr,
        member,
        mem_ptr,
        slot_lp,
        msg_sum,
        mix,
        cls_post,
        min_sum,
    )
    return converged_at


# ------------------------------------------------------------------------------------------------
# Compilation
# ------------------------------------------------------------------------------------------------

_WARM = False


def warm_up() -> None:
    """Compile (or load from the on-disk cache) every kernel with the production dtypes, once per
    process. Called by ``prepare`` in the parent, so forked workers inherit the machine code."""
    global _WARM
    if _WARM:
        return
    i32, f64, u8 = np.int32, np.float64, np.uint8
    # Two detectors, mechanisms {0}, {0, 1}, {1}; one measurement with one class of row 0 = {0}.
    pauli_ptr = np.array([0, 1, 3, 4], i32)
    pauli_det = np.array([0, 0, 1, 1], i32)
    env_ptr = np.array([0, 1], i32)
    env_det = np.array([0], i32)
    meas = np.array([0], i32)
    meas_row_ptr = np.array([0, 1], i32)
    meas_rows = np.array([0], i32)
    meas_class_ptr = np.array([0, 1], i32)
    class_row_ptr = np.array([0, 1], i32)
    class_rows = np.array([0], i32)
    cls_lp = np.log(np.array([0.9], f64))
    null_lp = np.log(np.array([0.1], f64))
    syndrome = np.array([1, 0], u8)
    prior = np.full(3, 3.0, f64)
    var_ptr = pauli_ptr.copy()
    edge_var = np.array([0, 1, 1, 2], i32)
    chk_ptr = np.array([0, 2, 4], i32)
    chk_edge = np.array([0, 1, 2, 3], i32)
    env_var = np.array([0], i32)
    att = build_attachments(
        meas,
        1,
        3,
        env_var,
        meas_row_ptr,
        meas_rows,
        meas_class_ptr,
        class_row_ptr,
        class_rows,
        cls_lp,
        null_lp,
        cls_lp,
        null_lp,
    )
    fac_row_ptr, row_var, fac_cls_ptr, _, member, mem_ptr, slot_lp, att_ptr, att_row = att
    for min_sum in (False, True):
        run_bp_merged(
            var_ptr,
            prior,
            syndrome,
            chk_ptr,
            chk_edge,
            edge_var,
            fac_row_ptr,
            row_var,
            fac_cls_ptr,
            member,
            mem_ptr,
            slot_lp,
            att_ptr,
            att_row,
            np.zeros(4, f64),
            np.zeros(3, f64),
            np.zeros(len(row_var), f64),
            np.zeros(len(slot_lp), f64),
            np.zeros(3, u8),
            np.zeros(3, f64),
            prior.copy(),
            3,
            min_sum,
            1.0,
            0.0,
            True,
        )
        run_bp_merged_avg(
            var_ptr,
            prior,
            syndrome,
            chk_ptr,
            chk_edge,
            edge_var,
            fac_row_ptr,
            row_var,
            fac_cls_ptr,
            member,
            mem_ptr,
            slot_lp,
            att_ptr,
            att_row,
            np.zeros(4, f64),
            np.zeros(3, f64),
            np.zeros(len(row_var), f64),
            np.zeros(len(slot_lp), f64),
            np.zeros(3, u8),
            np.zeros(3, f64),
            prior.copy(),
            3,
            min_sum,
            1.0,
            0.0,
            True,
            2,
            np.zeros(3, f64),
        )
    graph = build_shot_graph(
        meas,
        2,
        pauli_ptr,
        pauli_det,
        env_ptr,
        env_det,
        meas_row_ptr,
        meas_rows,
        meas_class_ptr,
        class_row_ptr,
        class_rows,
        cls_lp,
        null_lp,
    )
    var_ptr2, var_det2, frp, fcp, _, mem2, mptr2, lp2, cptr2, cedge2, evar2 = graph
    num_var = len(var_ptr2) - 1
    llr = np.zeros(num_var, f64)
    llr[:3] = prior
    for min_sum in (False, True):
        run_bp(
            3,
            var_ptr2,
            llr,
            syndrome,
            cptr2,
            cedge2,
            evar2,
            frp,
            fcp,
            mem2,
            mptr2,
            lp2,
            np.zeros(len(var_det2), f64),
            np.zeros(num_var, f64),
            np.zeros(num_var, f64),
            np.zeros(len(lp2), f64),
            np.zeros(num_var, u8),
            np.zeros(num_var, f64),
            llr.copy(),
            3,
            min_sum,
            1.0,
            True,
        )
    boxplus(0.5, -1.5)
    _WARM = True
