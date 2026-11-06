"""Fast merged-layout Envelope-BP kernel (``kernel = "fast"``).

The factor graph is that of ``bp.run_bp_merged`` (merged variables, one exactly-one mixture factor
per heralded measurement, the XOR of a variable and its attached rows resolved with the box-plus)
and so is the flooding schedule: per iteration, the mixture factors from the previous check
messages, then every check from the new intrinsics, then the early-stop test on the hard decision
of the marginals. What differs is the arithmetic and the bookkeeping:

**Check-major messages.** ``msg[e]`` is contiguous per check with ``cvar[e]`` its variable, so a
check reads its inputs with one gather and the check sums are accumulated by a scatter in the same
pass (the reference sums the var-major messages twice per iteration and reaches them through a
double indirection). The scatter visits the edges of a variable in ascending detector order, the
order of the reference's sums.

**Sum-product checks in the ratio domain.** Every message and marginal is stored as
``r = exp(-LLR) = P(1) / P(0)``: a variable node multiplies, an extrinsic input is ``r_v / r_e``,
and a check node needs no exp, log, tanh or arctanh. With ``u_i = min(r_i, 1 / r_i) =
exp(-|x_i|)`` and ``tanh(|x_i| / 2) = (1 - u_i) / (1 + u_i)``, the box-plus magnitude of a set of
inputs is ``2 atanh(prod t_i) = log(S / D)`` with ``S = P + N``, ``D = P - N``, ``P = prod (1 +
u_i)``, ``N = prod (1 - u_i)``. Adding an input is ``(S, D) <- (S + u D, D + u S)`` and two sets
combine as ``(S1 S2 + D1 D2, S1 D2 + D1 S2)`` (the factors 1/2 cancel in ``S / D``). Every term is
non-negative, so ``S / D`` has a relative error of a few ulps for any inputs; the reference's
``1 - prod tanh`` cancels near saturation, where its messages carry absolute errors up to about
1e-3 (|LLR| near the clip of 30). The output ratio of a check edge is ``D / S`` (positive LLR) or
``S / D``, clipped to ``exp(±30)`` as the reference clips its inputs and outputs to ±30.

**Min-sum checks in the LLR domain**: normalized and offset min-sum,
``alpha * max(min |x| - offset, 0)``, clipped to ±30 (``offset = 0``: the reference's min-sum).

**Factor stage, transcendental-free.** Row inputs ``boxplus(prior, check sum, other rows)`` and
intrinsics ``boxplus(prior, rows)`` use the same ``(S, D)`` recursion; the mixture messages are
computed in the linear domain. Sum-product (the reference's): with ``n_g = P(f_g = 0) = 1 / (1 +
r_g)``, ``T_c = pi_c prod_g (1/2 if g in c else n_g)``, ``a_in = sum_{c contains g} T_c`` and
``a_out`` the rest, the factor-to-row ratio is ``n_g a_in / (n_g a_in + a_out)``. Max-product
(``max_product``): the factor ``max_c pi_c prod_g phi_cg(f_g)`` (the class maximized instead of
summed out); with max-normalized incoming messages (``max(n_g(0), n_g(1)) = 1``, so ``n_g(0) =
min(1, 1 / r_g)``) a member row contributes ``1/2`` and a non-member row ``n_g(0)``, ``A_in`` /
``A_out`` are the maxima of ``S_c = pi_c prod_g (...)`` over the classes with / without ``g``, and
the max-marginal LLR is ``max(0, ln(A_out max(1, r_g) / A_in))``, i.e. the ratio
``min(1, A_in / (A_out max(1, r_g)))``. A factor whose class weights all underflow (more than
about 20 strongly flipped rows) falls back to the log domain. The class posteriors are not
computed (``belief_matching`` does not use them).

**Options.** ``layered``: serial schedule over the checks (each check reads the latest marginals
and updates them at once); the mixture factors still run once per iteration before the check
sweep. ``check_damping``: ``msg <- (1 - d) new + d old`` on the check-to-variable LLRs (in the
ratio domain ``new^(1 - d) old^d``, which costs an exp and two logs per edge). ``damping``: the
same on the factor-to-row messages (as in the reference). ``average_from = k`` (1-based): the
output marginals are the mean of the posterior LLRs of iterations ``k`` to the last one run, or
the marginals of the last iteration when fewer than ``k`` ran or BP stopped on a converged
iteration (whose marginals satisfy every check); the rule of the reference kernel's
``average_from`` (``merged.MergedGraph.run``). The early-stop test is incremental: a variable
whose hard decision flips toggles the parity of its checks (flips are found 8 variables per
64-bit word), and BP stops once no check differs from the syndrome (the reference's rule, without
a pass over all Tanner edges).

**Threads.** ``FastOptions.threads > 1`` (API only, for per-shot latency; not in the config,
and not for forked workers, as the OpenMP pool is not fork-safe once started) runs the flooding
check pass over blocks of checks on numba threads and then gathers every variable's messages in
var-major order, the order of the serial scatter, so the marginals are bit-identical.

**Workspace.** ``FastBP`` (one per session) allocates every array once, sized for the worst
shot (every measurement heralded), and fills the factors of a shot into it
(``_attach``, the layout of ``bp.build_attachments``); a shot is one numba call. The returned
marginals are a view of the workspace, valid until the next ``run``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from numba import njit, prange, set_num_threads
from numba.core import config as numba_config

from atomloss.decoders.envelope_bp.bp import LLR_CLIP
from atomloss.decoders.envelope_bp.merged import MergedGraph

if TYPE_CHECKING:
    from atomloss.config.decoders import EnvelopeBPConfig

__all__ = [
    "R_MAX",
    "R_MIN",
    "ClassTables",
    "FastBP",
    "FastOptions",
    "FastResult",
    "factor_messages",
    "factor_messages_log",
    "warm_up",
]

# A float64 scalar inside a kernel (pyright sees numpy indexing results as arrays).
type Real = Any

R_MIN = math.exp(-LLR_CLIP)  # ratio of LLR +30
R_MAX = math.exp(LLR_CLIP)  # ratio of LLR -30
_TINY = 1e-250  # a factor whose largest class weight is below this runs in the log domain
_JIT: dict[str, Any] = {"cache": True, "error_model": "numpy"}


# ------------------------------------------------------------------------------------------------
# Factors of one shot
# ------------------------------------------------------------------------------------------------


@njit(**_JIT)
def _attach(
    meas: np.ndarray,  # int32 [F]: heralded measurements, then the unheralded ones
    n_flag: int,  # factors < n_flag use (cls_p, null_p), the others (cls_p_u, null_p_u)
    env_var: np.ndarray,  # int32 [G]
    meas_row_ptr: np.ndarray,
    meas_rows: np.ndarray,
    meas_class_ptr: np.ndarray,
    class_row_ptr: np.ndarray,
    class_rows: np.ndarray,
    cls_p: np.ndarray,  # float64 [C]: class priors given a herald (linear)
    null_p: np.ndarray,  # float64 [M]
    cls_p_u: np.ndarray,
    null_p_u: np.ndarray,
    fac_row_ptr: np.ndarray,  # int32 [F + 1] (out)
    fac_cls_ptr: np.ndarray,  # int32 [F + 1] (out)
    member: np.ndarray,  # uint8 (out)
    mem_ptr: np.ndarray,  # int32 [S + 1] (out)
    slot_p: np.ndarray,  # float64 [S] (out)
    row_var: np.ndarray,  # int32 [R] (out)
    att_vars: np.ndarray,  # int32: variables with attached rows, in order of first row (out)
    att_ptr: np.ndarray,  # int32 [A + 1]: rows of attached variable a (out)
    att_row: np.ndarray,  # int32 [R]: rows of every attached variable, ascending (out)
    loc: np.ndarray,  # int32 [V]: -1 on entry and on exit (scratch)
) -> tuple[int, int]:
    """Fill the factors of measurements ``meas`` into the workspace; returns (rows, attached
    variables). Slot ``fac_cls_ptr[f]`` is the null class (``bp.build_attachments`` layout)."""
    r = 0
    slot = 0
    moff = 0
    fac_row_ptr[0] = 0
    fac_cls_ptr[0] = 0
    for f in range(meas.shape[0]):
        m = meas[f]
        r0 = meas_row_ptr[m]
        nr = meas_row_ptr[m + 1] - r0
        flagged = f < n_flag
        mem_ptr[slot] = moff
        slot_p[slot] = null_p[m] if flagged else null_p_u[m]
        for i in range(nr):
            member[moff + i] = 0
        moff += nr
        slot += 1
        for c in range(meas_class_ptr[m], meas_class_ptr[m + 1]):
            mem_ptr[slot] = moff
            slot_p[slot] = cls_p[c] if flagged else cls_p_u[c]
            for i in range(nr):
                member[moff + i] = 0
            for k in range(class_row_ptr[c], class_row_ptr[c + 1]):
                g = class_rows[k]
                for i in range(nr):
                    if meas_rows[r0 + i] == g:
                        member[moff + i] = 1
                        break
            moff += nr
            slot += 1
        for i in range(nr):
            row_var[r + i] = env_var[meas_rows[r0 + i]]
        r += nr
        fac_row_ptr[f + 1] = r
        fac_cls_ptr[f + 1] = slot
    mem_ptr[slot] = moff
    n_att = 0
    for i in range(r):  # attached variables and their row counts (in att_ptr[a + 1])
        v = row_var[i]
        if loc[v] < 0:
            loc[v] = n_att
            att_vars[n_att] = v
            att_ptr[n_att + 1] = 0
            n_att += 1
        att_ptr[loc[v] + 1] += 1
    att_ptr[0] = 0
    for a in range(n_att):
        att_ptr[a + 1] += att_ptr[a]
    for a in range(n_att):  # fill pointers, restored below
        loc[att_vars[a]] = att_ptr[a]
    for i in range(r):
        v = row_var[i]
        att_row[loc[v]] = i
        loc[v] += 1
    for a in range(n_att):
        loc[att_vars[a]] = -1
    return int(r), n_att


# ------------------------------------------------------------------------------------------------
# Factor stage
# ------------------------------------------------------------------------------------------------


@njit(**_JIT)
def _factor_log(
    r0: int,
    nrow: int,
    s0: int,
    s1: int,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_p: np.ndarray,
    r_in: np.ndarray,
    out: np.ndarray,  # float64 [R]: factor-to-row ratios (written for rows r0..r0+nrow)
    max_product: bool,
    lt: np.ndarray,  # float64 [S] (scratch)
) -> None:
    """One mixture factor in the log domain (the reference's arithmetic; the max-product rule of
    the module docstring): used when the linear class weights underflow."""
    for s in range(s0, s1):
        val = np.log(slot_p[s])
        for i in range(nrow):
            r = r_in[r0 + i]
            if member[mem_ptr[s] + i]:
                val += math.log(0.5)
            elif max_product:
                val += min(0.0, -np.log(r))
            else:
                val -= np.log1p(r)
        lt[s] = val
    for i in range(nrow):
        r = r_in[r0 + i]
        a_in = -np.inf
        a_out = -np.inf
        for s in range(s0, s1):
            val = lt[s]
            if val == -np.inf:
                continue
            if member[mem_ptr[s] + i]:
                a_in = max(a_in, val) if max_product else np.logaddexp(a_in, val)
            else:
                a_out = max(a_out, val) if max_product else np.logaddexp(a_out, val)
        if a_in == -np.inf:
            llr = LLR_CLIP
        elif a_out == -np.inf:
            llr = 0.0
        elif max_product:  # ln(A_out max(1, r) / A_in)
            llr = max(0.0, a_out - a_in + max(0.0, np.log(r)))
        else:  # log1p(a_out / (n a_in)), ln n = -log1p(r)
            llr = np.logaddexp(0.0, a_out - a_in + np.log1p(r))
        out[r0 + i] = max(math.exp(-min(llr, LLR_CLIP)), R_MIN)


@njit(**_JIT)
def _factor_rows(
    n_fac: int,
    fac_row_ptr: np.ndarray,
    fac_cls_ptr: np.ndarray,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_p: np.ndarray,
    r_in: np.ndarray,  # float64 [R]: incoming row ratios exp(-mu)
    u_row: np.ndarray,  # float64 [R]: factor-to-row ratios (in: previous, out: new)
    max_product: bool,
    damping: float,
    n0: np.ndarray,  # float64 [R] (scratch)
    tw: np.ndarray,  # float64 [S] (scratch)
) -> None:
    """Factor-to-row messages of every mixture factor (ratios in [R_MIN, 1]: LLRs >= 0)."""
    for f in range(n_fac):
        r0 = fac_row_ptr[f]
        nrow = fac_row_ptr[f + 1] - r0
        s0 = fac_cls_ptr[f]
        s1 = fac_cls_ptr[f + 1]
        for i in range(nrow):
            r = r_in[r0 + i]
            n0[r0 + i] = min(1.0, 1.0 / r) if max_product else 1.0 / (1.0 + r)
        top = 0.0
        for s in range(s0, s1):
            w = slot_p[s]
            mp = mem_ptr[s]
            for i in range(nrow):
                w *= 0.5 if member[mp + i] else n0[r0 + i]
            tw[s] = w
            top = max(top, w)
        if damping > 0.0:
            for i in range(nrow):
                n0[r0 + i] = u_row[r0 + i]  # n0 is free once the weights are in tw
        if top < _TINY:
            _factor_log(r0, nrow, s0, s1, member, mem_ptr, slot_p, r_in, u_row, max_product, tw)
        else:
            for i in range(nrow):
                a_in = 0.0
                a_out = 0.0
                for s in range(s0, s1):
                    w = tw[s]
                    if member[mem_ptr[s] + i]:
                        a_in = max(a_in, w) if max_product else a_in + w
                    else:
                        a_out = max(a_out, w) if max_product else a_out + w
                if a_in == 0.0:
                    out = R_MIN
                elif max_product:
                    out = min(1.0, a_in / (a_out * max(1.0, r_in[r0 + i])))
                else:
                    x = a_in / (1.0 + r_in[r0 + i])
                    out = x / (x + a_out)
                u_row[r0 + i] = max(out, R_MIN)
        if damping > 0.0:  # LLR (1 - d) new + d old
            for i in range(nrow):
                llr = (1.0 - damping) * -np.log(u_row[r0 + i]) + damping * -np.log(n0[r0 + i])
                u_row[r0 + i] = np.exp(-llr)


@njit(**_JIT)
def _factor_stage(
    n_fac: int,
    fac_row_ptr: np.ndarray,
    fac_cls_ptr: np.ndarray,
    member: np.ndarray,
    mem_ptr: np.ndarray,
    slot_p: np.ndarray,
    n_att: int,
    att_vars: np.ndarray,
    att_ptr: np.ndarray,
    att_row: np.ndarray,
    u_prior: np.ndarray,  # float64 [V]: exp(-|prior|)
    prior_neg: np.ndarray,  # bool [V]: prior < 0
    chk_u: np.ndarray,  # float64 [A]: exp(-|check sum|) of every attached variable
    chk_neg: np.ndarray,  # bool [A]: check sum < 0
    u_row: np.ndarray,  # float64 [R]: factor-to-row ratios (in/out)
    r_in: np.ndarray,  # float64 [R] (scratch: row input ratios)
    n0: np.ndarray,  # float64 [R] (scratch)
    tw: np.ndarray,  # float64 [S] (scratch)
    max_product: bool,
    damping: float,
    intr_s: np.ndarray,  # float64 [A]: intrinsic (S, D) of every attached variable (out)
    intr_d: np.ndarray,
) -> None:
    """Row inputs, mixture messages and intrinsics (box-plus of the prior and the rows)."""
    for a in range(n_att):
        v = att_vars[a]
        up = u_prior[v]
        cu = chk_u[a]
        s_base = 1.0 + up * cu  # (1, 0) + u_prior + u_check
        d_base = up + cu
        neg = prior_neg[v] != chk_neg[a]
        for k in range(att_ptr[a], att_ptr[a + 1]):
            i = att_row[k]
            s = s_base
            d = d_base
            for k2 in range(att_ptr[a], att_ptr[a + 1]):
                j = att_row[k2]
                if j != i:
                    u = u_row[j]
                    s, d = s + u * d, d + u * s
            r = s / d if neg else d / s
            r_in[i] = min(max(r, R_MIN), R_MAX)
    _factor_rows(
        n_fac,
        fac_row_ptr,
        fac_cls_ptr,
        member,
        mem_ptr,
        slot_p,
        r_in,
        u_row,
        max_product,
        damping,
        n0,
        tw,
    )
    for a in range(n_att):
        s = 1.0
        d = u_prior[att_vars[a]]
        for k in range(att_ptr[a], att_ptr[a + 1]):
            u = u_row[att_row[k]]
            s, d = s + u * d, d + u * s
        intr_s[a] = s
        intr_d[a] = d


# ------------------------------------------------------------------------------------------------
# Early stop
# ------------------------------------------------------------------------------------------------


@njit(**_JIT, inline="always")
def _flip(
    v: int,
    var_ptr: np.ndarray,
    var_det: np.ndarray,
    syndrome: np.ndarray,
    shat: np.ndarray,  # uint8 [D]: parity of the hard decision on every check
    unsat: int,
) -> int:
    """Toggle the checks of variable ``v`` (its hard decision flipped); returns the new count of
    checks whose parity differs from the syndrome."""
    for k in range(var_ptr[v], var_ptr[v + 1]):
        c = var_det[k]
        unsat += 1 if shat[c] == syndrome[c] else -1
        shat[c] ^= 1
    return unsat


@njit(**_JIT)
def _scan_flips(
    hnew: np.ndarray,  # uint8 [8 W]: new hard decisions (the padding stays 0)
    hard: np.ndarray,  # uint8 [8 W]: previous hard decisions (in/out)
    var_ptr: np.ndarray,
    var_det: np.ndarray,
    syndrome: np.ndarray,
    shat: np.ndarray,
    unsat: int,
) -> int:
    """Apply the flips ``hnew != hard``, comparing 8 variables per 64-bit word (the marginal pass
    that fills ``hnew`` then vectorizes); returns the new count of unsatisfied checks."""
    w_new = hnew.view(np.uint64)
    w_old = hard.view(np.uint64)
    for w in range(w_new.shape[0]):
        if w_new[w] != w_old[w]:
            for v in range(8 * w, 8 * w + 8):
                if hnew[v] != hard[v]:
                    hard[v] = hnew[v]
                    unsat = _flip(v, var_ptr, var_det, syndrome, shat, unsat)
    return unsat


# ------------------------------------------------------------------------------------------------
# Check passes
# ------------------------------------------------------------------------------------------------

_SCATTER, _LAYERED, _STORE = 0, 1, 2  # what a check update does with its new messages


@njit(**_JIT, inline="always")
def _sp_check(
    lo: int,
    deg: int,
    neg: bool,  # syndrome bit of the check
    cvar: np.ndarray,
    rin: np.ndarray,  # float64 [V]: marginal ratios
    msg: np.ndarray,  # float64 [E]: check-to-variable ratios (in/out)
    acc: np.ndarray,  # float64 [V]: products of the new messages (_SCATTER)
    buf: np.ndarray,  # float64 [>= 4 deg]
    check_damping: float,
    mode: int,
) -> None:
    """Sum-product update of one check in the ratio domain (module docstring)."""
    s = 1.0
    d = 0.0
    for k in range(deg):  # signed inputs u (sign: LLR < 0), exclusive prefix (S, D)
        e = lo + k
        r = rin[cvar[e]] / msg[e]
        buf[3 * deg + k] = r
        if r > 1.0:
            neg = not neg
            u = max(1.0 / r, R_MIN)
            buf[k] = -u
        else:
            u = max(r, R_MIN)
            buf[k] = u
        buf[deg + k] = s
        buf[2 * deg + k] = d
        s, d = s + u * d, d + u * s
    s = 1.0
    d = 0.0
    for k in range(deg - 1, -1, -1):
        e = lo + k
        su = buf[k]
        u = abs(su)
        sp = buf[deg + k]
        dp = buf[2 * deg + k]
        s_out = sp * s + dp * d
        d_out = sp * d + dp * s
        m = s_out / d_out if neg != (su < 0.0) else d_out / s_out
        m = min(max(m, R_MIN), R_MAX)
        if check_damping > 0.0:
            m = np.exp((1.0 - check_damping) * np.log(m) + check_damping * np.log(msg[e]))
        s, d = s + u * d, d + u * s
        if mode == _LAYERED:
            rin[cvar[e]] = buf[3 * deg + k] * m
        elif mode == _SCATTER:
            acc[cvar[e]] *= m
        msg[e] = m


@njit(**_JIT, inline="always")
def _ms_check(
    lo: int,
    deg: int,
    neg: bool,
    cvar: np.ndarray,
    vin: np.ndarray,  # float64 [V]: marginal LLRs
    msg: np.ndarray,  # float64 [E]: check-to-variable LLRs (in/out)
    acc: np.ndarray,  # float64 [V]: sums of the new messages (_SCATTER)
    buf: np.ndarray,  # float64 [>= deg]
    alpha: float,
    offset: float,
    check_damping: float,
    mode: int,
) -> None:
    """Normalized / offset min-sum update of one check in the LLR domain."""
    min1 = np.inf
    min2 = np.inf
    for k in range(deg):
        e = lo + k
        x = vin[cvar[e]] - msg[e]
        buf[k] = x
        neg = neg != (x < 0.0)
        a = abs(x)
        min2 = min(min2, max(min1, a))
        min1 = min(min1, a)
    out1 = min(alpha * max(min1 - offset, 0.0), LLR_CLIP)
    out2 = min(alpha * max(min2 - offset, 0.0), LLR_CLIP)
    for k in range(deg):
        e = lo + k
        x = buf[k]
        m = out2 if abs(x) == min1 else out1
        if neg != (x < 0.0):
            m = -m
        if check_damping > 0.0:
            m = (1.0 - check_damping) * m + check_damping * msg[e]
        if mode == _LAYERED:
            vin[cvar[e]] = x + m
        elif mode == _SCATTER:
            acc[cvar[e]] += m
        msg[e] = m


@njit(**_JIT)
def _checks(
    min_sum: bool,
    layered: bool,
    chk_ptr: np.ndarray,
    cvar: np.ndarray,
    syndrome: np.ndarray,
    xin: np.ndarray,  # marginal ratios (sum-product) / LLRs (min-sum)
    msg: np.ndarray,
    acc: np.ndarray,
    buf: np.ndarray,
    alpha: float,
    offset: float,
    check_damping: float,
) -> None:
    """Serial check pass: flooding accumulates the new messages per variable into ``acc``
    (reset here), layered updates the marginals ``xin`` check by check."""
    mode = _LAYERED if layered else _SCATTER
    if not layered:
        unit = 0.0 if min_sum else 1.0
        for v in range(acc.shape[0]):
            acc[v] = unit
    for c in range(chk_ptr.shape[0] - 1):
        lo = chk_ptr[c]
        deg = chk_ptr[c + 1] - lo
        if deg == 0:
            continue
        neg = syndrome[c] != 0
        if min_sum:
            _ms_check(lo, deg, neg, cvar, xin, msg, acc, buf, alpha, offset, check_damping, mode)
        else:
            _sp_check(lo, deg, neg, cvar, xin, msg, acc, buf, check_damping, mode)


@njit(**_JIT, parallel=True)
def _checks_parallel(
    min_sum: bool,
    chk_ptr: np.ndarray,
    cvar: np.ndarray,
    syndrome: np.ndarray,
    xin: np.ndarray,
    msg: np.ndarray,
    acc: np.ndarray,
    bufs: np.ndarray,  # float64 [B, L]: one scratch row per block of checks
    cblock: np.ndarray,  # int32 [B + 1]: checks of block b
    var_ptr: np.ndarray,
    vedge: np.ndarray,  # int32 [E]: check-major edge of every var-major Tanner edge
    alpha: float,
    offset: float,
    check_damping: float,
    chk: np.ndarray,  # float64 [V]: check products / sums (out)
    xintr: np.ndarray,  # float64 [V]: intrinsics
    hnew: np.ndarray,  # uint8: hard decisions of the new marginals (out)
) -> None:
    """Flooding check pass over blocks of checks in parallel, then per variable (in parallel)
    the product / sum of its new messages in var-major order (the order in which ``_checks``
    accumulates, so the result is bit-identical to it), the new marginal and its hard
    decision."""
    for b in prange(cblock.shape[0] - 1):
        buf = bufs[b]
        for c in range(cblock[b], cblock[b + 1]):
            lo = chk_ptr[c]
            deg = chk_ptr[c + 1] - lo
            if deg == 0:
                continue
            neg = syndrome[c] != 0
            if min_sum:
                _ms_check(
                    lo, deg, neg, cvar, xin, msg, acc, buf, alpha, offset, check_damping, _STORE
                )
            else:
                _sp_check(lo, deg, neg, cvar, xin, msg, acc, buf, check_damping, _STORE)
    for v in prange(acc.shape[0]):
        if min_sum:
            x = 0.0
            for k in range(var_ptr[v], var_ptr[v + 1]):
                x += msg[vedge[k]]
            chk[v] = x
            xin[v] = xintr[v] + x
            hnew[v] = xin[v] < 0.0
        else:
            x = 1.0
            for k in range(var_ptr[v], var_ptr[v + 1]):
                x *= msg[vedge[k]]
            chk[v] = x
            xin[v] = xintr[v] * x
            hnew[v] = xin[v] > 1.0


# ------------------------------------------------------------------------------------------------
# Kernels
# ------------------------------------------------------------------------------------------------


@njit(**_JIT)
def _run(
    min_sum: bool,
    graph: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    prior: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    syndrome: np.ndarray,
    fac: tuple[np.ndarray, ...],
    n_fac: int,
    n_att: int,
    max_iter: int,
    layered: bool,
    max_product: bool,
    damping: float,
    check_damping: float,
    average_from: int,
    stop: bool,
    alpha: float,
    offset: float,
    work: tuple[np.ndarray, ...],
    par: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[int, int]:
    """BP of one shot; writes the posterior LLRs into ``work[0]``. Sum-product checks keep every
    message and marginal as a ratio ``exp(-LLR)`` (``xin``: marginals, ``chk``: check products,
    ``xintr``: intrinsics), min-sum checks as LLRs (sums). ``par`` = (check blocks, var-major
    edge map, per-block scratch): with more than one block the flooding check pass runs in
    parallel (``_checks_parallel``). Returns (first converged iteration or -1, iterations run)."""
    chk_ptr, cvar, var_ptr, var_det = graph
    prior_llr, r_prior, u_prior, prior_neg = prior
    fac_row_ptr, fac_cls_ptr, member, mem_ptr, slot_p, att_vars, att_ptr, att_row = fac
    marg, msg, chk, acc, xintr, xin, avg, hard, shat, chk_u, chk_neg, intr_s, intr_d = work[:13]
    u_row, r_in, n0, tw, buf, hnew = work[13:]
    cblock, vedge, bufs = par
    parallel = cblock.shape[0] > 2 and not layered
    num_var = prior_llr.shape[0]
    num_chk = chk_ptr.shape[0] - 1
    unit = 0.0 if min_sum else 1.0  # a message without information
    for e in range(msg.shape[0]):
        msg[e] = unit
    for v in range(hard.shape[0]):
        hard[v] = 0
        hnew[v] = 0
    for v in range(num_var):
        x0 = prior_llr[v] if min_sum else r_prior[v]
        xintr[v] = x0
        xin[v] = x0
        chk[v] = unit
    unsat = 0
    for c in range(num_chk):
        shat[c] = 0
        unsat += syndrome[c]
    for i in range(fac_row_ptr[n_fac]):
        u_row[i] = 1.0
    if average_from > 0:
        for v in range(num_var):
            avg[v] = 0.0
    n_avg = 0
    converged = -1
    it_run = 0
    for it in range(max_iter):
        it_run = it + 1
        if n_fac > 0:
            for a in range(n_att):  # check part of every attached variable
                v = att_vars[a]
                if min_sum:
                    x = xin[v] - xintr[v] if layered else chk[v]
                    chk_neg[a] = x < 0.0
                    chk_u[a] = np.exp(-abs(x))
                else:
                    x = xin[v] / xintr[v] if layered else chk[v]
                    chk_neg[a] = x > 1.0
                    chk_u[a] = 1.0 / x if x > 1.0 else x
                chk[v] = x
            _factor_stage(
                n_fac,
                fac_row_ptr,
                fac_cls_ptr,
                member,
                mem_ptr,
                slot_p,
                n_att,
                att_vars,
                att_ptr,
                att_row,
                u_prior,
                prior_neg,
                chk_u,
                chk_neg,
                u_row,
                r_in,
                n0,
                tw,
                max_product,
                damping,
                intr_s,
                intr_d,
            )
            for a in range(n_att):  # new intrinsics: box-plus of the prior and the rows
                v = att_vars[a]
                if min_sum:
                    x = np.log(intr_s[a] / intr_d[a])
                    x = -x if prior_neg[v] else x
                    xin[v] = x + chk[v]
                else:
                    x = intr_s[a] / intr_d[a] if prior_neg[v] else intr_d[a] / intr_s[a]
                    xin[v] = x * chk[v]
                xintr[v] = x
        if parallel:
            _checks_parallel(
                min_sum,
                chk_ptr,
                cvar,
                syndrome,
                xin,
                msg,
                acc,
                bufs,
                cblock,
                var_ptr,
                vedge,
                alpha,
                offset,
                check_damping,
                chk,
                xintr,
                hnew,
            )
        else:
            _checks(
                min_sum,
                layered,
                chk_ptr,
                cvar,
                syndrome,
                xin,
                msg,
                acc,
                buf,
                alpha,
                offset,
                check_damping,
            )
        if parallel:
            pass  # marginals and hard decisions are set by _checks_parallel
        elif min_sum:
            for v in range(num_var):
                if not layered:
                    chk[v] = acc[v]
                    xin[v] = xintr[v] + acc[v]
                hnew[v] = xin[v] < 0.0
        else:
            for v in range(num_var):
                if not layered:
                    chk[v] = acc[v]
                    xin[v] = xintr[v] * acc[v]
                hnew[v] = xin[v] > 1.0
        unsat = _scan_flips(hnew, hard, var_ptr, var_det, syndrome, shat, unsat)
        if 0 < average_from <= it + 1:
            for v in range(num_var):
                avg[v] += xin[v] if min_sum else -np.log(xin[v])
            n_avg += 1
        if unsat == 0:
            if converged < 0:
                converged = it
            if stop:
                n_avg = 0  # stopped on a converged iteration: keep its marginals
                break
    if n_avg > 0:
        for v in range(num_var):
            marg[v] = avg[v] / n_avg
    else:
        for v in range(num_var):
            marg[v] = xin[v] if min_sum else -np.log(xin[v])
    return converged, it_run


# ------------------------------------------------------------------------------------------------
# Python API
# ------------------------------------------------------------------------------------------------


class ClassTables(Protocol):
    """The class tables of an ``EnvelopeInstance`` that the factors are built from."""

    @property
    def meas_row_ptr(self) -> np.ndarray: ...  # int32 [M + 1]
    @property
    def meas_rows(self) -> np.ndarray: ...  # int32: union of the class rows of m (ascending)
    @property
    def meas_class_ptr(self) -> np.ndarray: ...  # int32 [M + 1]
    @property
    def class_row_ptr(self) -> np.ndarray: ...  # int32 [C + 1]
    @property
    def class_rows(self) -> np.ndarray: ...  # int32


@dataclass(frozen=True, slots=True)
class _Tables:
    meas_row_ptr: np.ndarray
    meas_rows: np.ndarray
    meas_class_ptr: np.ndarray
    class_row_ptr: np.ndarray
    class_rows: np.ndarray


@dataclass(frozen=True, slots=True)
class FastOptions:
    """Settings of the fast kernel (``FastOptions.from_config`` maps an ``EnvelopeBPConfig``)."""

    iterations: int = 10  # maximum iterations
    layered: bool = False  # serial schedule over the checks (else flooding)
    min_sum: bool = False  # min-sum checks (LLR domain), else sum-product (ratio domain)
    alpha: float = 1.0  # min-sum normalization
    offset: float = 0.0  # min-sum offset: alpha * max(min |x| - offset, 0)
    max_product: bool = False  # max-product mixture factors, else sum-product
    damping: float = 0.0  # factor-to-row messages
    check_damping: float = 0.0  # check-to-variable messages
    average_from: int = 0  # 1-based first averaged iteration (not on convergence); 0 = last only
    stop_on_converge: bool = True  # stop once the hard decision satisfies the syndrome
    threads: int = 1  # > 1: the flooding check pass in parallel (numba threads; same result)

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        if self.offset < 0.0:
            raise ValueError(f"offset must be >= 0, got {self.offset}")
        if (self.alpha != 1.0 or self.offset != 0.0) and not self.min_sum:
            raise ValueError("alpha and offset need min_sum")
        for name in ("damping", "check_damping"):
            if not 0.0 <= getattr(self, name) < 1.0:
                raise ValueError(f"{name} must be in [0, 1), got {getattr(self, name)}")
        if not 0 <= self.average_from <= self.iterations:
            raise ValueError(
                f"average_from must be in [0, iterations = {self.iterations}], "
                f"got {self.average_from}"
            )
        if self.threads < 1 or (self.threads > 1 and self.layered):
            raise ValueError(f"threads must be 1, or > 1 with flooding, got {self.threads}")

    @classmethod
    def from_config(cls, cfg: EnvelopeBPConfig) -> FastOptions:
        return cls(
            iterations=cfg.iterations,
            layered=cfg.schedule == "layered",
            min_sum=cfg.min_sum,
            alpha=cfg.min_sum_alpha,
            offset=cfg.min_sum_offset,
            max_product=cfg.factor_rule == "max_product",
            damping=cfg.damping,
            check_damping=cfg.check_damping,
            average_from=cfg.average_from,
        )


@dataclass(frozen=True, slots=True, eq=False)
class FastResult:
    marg: np.ndarray  # float64 [V]: posterior LLRs (a view of the workspace)
    converged: int  # first iteration whose hard decision satisfies every check, or -1
    iterations: int  # iterations run


def _parallel_layout(
    graph: MergedGraph, threads: int, width: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(int32 check blocks, int32 var-major -> check-major edge map, float64 scratch per
    block) of the parallel check pass: 4 blocks per thread with about equal Tanner edges. One
    thread: a single block (the serial pass)."""
    num_chk = graph.num_detectors
    if threads <= 1:
        return (
            np.array([0, num_chk], np.int32),
            np.zeros(0, np.int32),
            np.zeros((1, 1), np.float64),
        )
    nblock = min(4 * threads, max(num_chk, 1))
    edges = graph.chk_ptr.astype(np.int64)
    cuts = np.searchsorted(edges, np.linspace(0, edges[-1], nblock + 1), side="left")
    cblock = np.unique(np.concatenate([[0], np.clip(cuts, 0, num_chk), [num_chk]]))
    vedge = np.empty(len(graph.chk_edge), np.int32)
    vedge[graph.chk_edge] = np.arange(len(graph.chk_edge), dtype=np.int32)
    return cblock.astype(np.int32), vedge, np.zeros((len(cblock) - 1, width), np.float64)


def _prior_arrays(prior_llr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    llr = np.ascontiguousarray(prior_llr, dtype=np.float64)
    return llr, np.exp(-llr), np.exp(-np.abs(llr)), llr < 0.0


class FastBP:
    """The fast kernel on one merged graph, with a preallocated workspace (one per session)."""

    def __init__(
        self,
        graph: MergedGraph,
        inst: ClassTables,
        options: FastOptions,
        cls_lp: np.ndarray,
        null_lp: np.ndarray,
        *,
        cls_lp_u: np.ndarray | None = None,
        null_lp_u: np.ndarray | None = None,
    ) -> None:
        self.graph = graph
        self.inst = inst
        self.options = options
        i32, f64 = np.int32, np.float64
        self._graph = (
            np.ascontiguousarray(graph.chk_ptr, dtype=i32),
            np.ascontiguousarray(graph.edge_var[graph.chk_edge], dtype=i32),
            np.ascontiguousarray(graph.var_ptr, dtype=i32),
            np.ascontiguousarray(graph.var_det, dtype=i32),
        )
        self._prior = _prior_arrays(graph.prior_llr)
        self._inst = (
            np.ascontiguousarray(graph.env_var, dtype=i32),
            np.ascontiguousarray(inst.meas_row_ptr, dtype=i32),
            np.ascontiguousarray(inst.meas_rows, dtype=i32),
            np.ascontiguousarray(inst.meas_class_ptr, dtype=i32),
            np.ascontiguousarray(inst.class_row_ptr, dtype=i32),
            np.ascontiguousarray(inst.class_rows, dtype=i32),
        )
        self._cls_p = np.exp(np.asarray(cls_lp, dtype=f64))
        self._null_p = np.exp(np.asarray(null_lp, dtype=f64))
        self._cls_p_u = self._cls_p if cls_lp_u is None else np.exp(np.asarray(cls_lp_u, f64))
        self._null_p_u = self._null_p if null_lp_u is None else np.exp(np.asarray(null_lp_u, f64))
        # worst-case factor sizes: every measurement once
        nr = np.diff(inst.meas_row_ptr).astype(np.int64)
        ns = np.diff(inst.meas_class_ptr).astype(np.int64) + 1
        num_meas = len(nr)
        rows, slots, mem = int(nr.sum()), int(ns.sum()), int((nr * ns).sum())
        num_var, num_edges = graph.num_var, len(graph.var_det)
        max_deg = int(np.diff(graph.chk_ptr).max(initial=0))
        self._fac = (
            np.zeros(num_meas + 1, i32),  # fac_row_ptr
            np.zeros(num_meas + 1, i32),  # fac_cls_ptr
            np.zeros(max(mem, 1), np.uint8),  # member
            np.zeros(slots + 1, i32),  # mem_ptr
            np.zeros(max(slots, 1), f64),  # slot_p
            np.zeros(max(rows, 1), i32),  # att_vars
            np.zeros(rows + 1, i32),  # att_ptr
            np.zeros(max(rows, 1), i32),  # att_row
        )
        self._row_var = np.zeros(max(rows, 1), i32)
        self._loc = np.full(num_var, -1, i32)
        self._work = (
            np.zeros(num_var, f64),  # marg (output)
            np.zeros(num_edges, f64),  # msg
            np.zeros(num_var, f64),  # chk: check product / sum
            np.zeros(num_var, f64),  # acc: flooding accumulator
            np.zeros(num_var, f64),  # intrinsic ratio / LLR
            np.zeros(num_var, f64),  # marginal ratio / LLR
            np.zeros(num_var, f64),  # avg
            np.zeros(-(-num_var // 8) * 8, np.uint8),  # hard (padded to 64-bit words)
            np.zeros(graph.num_detectors, np.uint8),  # shat
            np.zeros(max(rows, 1), f64),  # chk_u
            np.zeros(max(rows, 1), np.bool_),  # chk_neg
            np.zeros(max(rows, 1), f64),  # intr_s
            np.zeros(max(rows, 1), f64),  # intr_d
            np.zeros(max(rows, 1), f64),  # u_row
            np.zeros(max(rows, 1), f64),  # r_in
            np.zeros(max(rows, 1), f64),  # n0
            np.zeros(max(slots, 1), f64),  # tw
            np.zeros(4 * max_deg + 4, f64),  # buf
            np.zeros(-(-num_var // 8) * 8, np.uint8),  # hnew (padded to 64-bit words)
        )
        self._par = _parallel_layout(graph, options.threads, 4 * max_deg + 4)

    @property
    def marg(self) -> np.ndarray:
        """The workspace array that ``run`` writes the posterior LLRs into."""
        return self._work[0]

    def attach(
        self, flags: np.ndarray, unflagged: np.ndarray | None = None
    ) -> tuple[int, int, int]:
        """Fill the factors of heralded measurements ``flags`` (then the unheralded ``unflagged``)
        into the workspace; returns (factors, rows, attached variables)."""
        meas = np.asarray(flags, dtype=np.int32)
        n_flag = len(meas)
        if unflagged is not None and len(unflagged):
            meas = np.concatenate([meas, np.asarray(unflagged, dtype=np.int32)])
        rows, n_att = _attach(
            meas,
            n_flag,
            *self._inst,
            self._cls_p,
            self._null_p,
            self._cls_p_u,
            self._null_p_u,
            *self._fac[:5],
            self._row_var,
            *self._fac[5:],
            self._loc,
        )
        return len(meas), int(rows), int(n_att)

    def run(
        self,
        flags: np.ndarray,
        syndrome: np.ndarray,
        *,
        unflagged: np.ndarray | None = None,
        prior_llr: np.ndarray | None = None,
    ) -> FastResult:
        """Posterior LLRs of one shot: int32 heralded measurements ``flags``, uint8 [D]
        ``syndrome``; ``unflagged`` measurements get factors with the priors given no herald;
        ``prior_llr`` replaces the graph's priors (the OR relaxation)."""
        n_fac, _, n_att = self.attach(flags, unflagged)
        return self._run(n_fac, n_att, syndrome, prior_llr)

    def _run(
        self, n_fac: int, n_att: int, syndrome: np.ndarray, prior_llr: np.ndarray | None
    ) -> FastResult:
        opt = self.options
        prior = self._prior if prior_llr is None else _prior_arrays(prior_llr)
        syn = np.ascontiguousarray(syndrome, dtype=np.uint8)
        if opt.threads > 1:
            pool = int(numba_config.NUMBA_NUM_THREADS)  # pyright: ignore[reportAttributeAccessIssue]
            set_num_threads(min(opt.threads, pool))
        converged, iters = _run(
            opt.min_sum,
            self._graph,
            prior,
            syn,
            self._fac,
            n_fac,
            n_att,
            opt.iterations,
            opt.layered,
            opt.max_product,
            opt.damping,
            opt.check_damping,
            opt.average_from,
            opt.stop_on_converge,
            opt.alpha,
            opt.offset,
            self._work,
            self._par,
        )
        return FastResult(self._work[0], int(converged), int(iters))


# ------------------------------------------------------------------------------------------------
# Single factors (tests, documentation)
# ------------------------------------------------------------------------------------------------


def factor_messages(
    priors: np.ndarray, member: np.ndarray, row_llr: np.ndarray, *, max_product: bool = False
) -> np.ndarray:
    """Factor-to-row LLRs of one mixture factor as the fast kernel computes them: ``priors``
    [classes] (slot 0 the null class), ``member`` [classes, rows] 0/1, ``row_llr`` [rows]
    incoming LLRs (clipped to ±30 as in the kernel)."""
    ncls, nrow = member.shape
    r_in = np.exp(-np.clip(np.asarray(row_llr, dtype=np.float64), -LLR_CLIP, LLR_CLIP))
    u_row = np.ones(nrow)
    _factor_rows(
        1,
        np.array([0, nrow], np.int32),
        np.array([0, ncls], np.int32),
        np.ascontiguousarray(member, dtype=np.uint8).reshape(-1),
        (np.arange(ncls + 1) * nrow).astype(np.int32),
        np.asarray(priors, dtype=np.float64),
        r_in,
        u_row,
        max_product,
        0.0,
        np.zeros(nrow),
        np.zeros(ncls),
    )
    return -np.log(u_row)


def factor_messages_log(
    priors: np.ndarray, member: np.ndarray, row_llr: np.ndarray, *, max_product: bool = False
) -> np.ndarray:
    """``factor_messages`` through the log-domain fallback (``_factor_log``)."""
    ncls, nrow = member.shape
    r_in = np.exp(-np.clip(np.asarray(row_llr, dtype=np.float64), -LLR_CLIP, LLR_CLIP))
    out = np.ones(nrow)
    _factor_log(
        0,
        nrow,
        0,
        ncls,
        np.ascontiguousarray(member, dtype=np.uint8).reshape(-1),
        (np.arange(ncls + 1) * nrow).astype(np.int32),
        np.asarray(priors, dtype=np.float64),
        r_in,
        out,
        max_product,
        np.zeros(ncls),
    )
    return -np.log(out)


# ------------------------------------------------------------------------------------------------
# Compilation
# ------------------------------------------------------------------------------------------------

_WARM = False


def warm_up() -> None:
    """Compile (or load from the on-disk cache) both kernels once per process (``prepare`` calls
    it in the parent, so forked workers inherit the machine code)."""
    global _WARM
    if _WARM:
        return
    # the reference's warm-up toy: detectors {0, 1}, mechanisms {0}, {0, 1}, {1}; one heralded
    # measurement whose single class is row 0 = mechanism 0
    i32 = np.int32
    graph = MergedGraph(
        num_detectors=2,
        var_ptr=np.array([0, 1, 3, 4], i32),
        var_det=np.array([0, 0, 1, 1], i32),
        obs=np.zeros(3, np.uint8),
        p=np.full(3, 0.05),
        prior_llr=np.full(3, math.log(19.0)),
        env_var=np.array([0], i32),
        num_added=0,
        chk_ptr=np.array([0, 2, 4], i32),
        chk_edge=np.array([0, 1, 2, 3], i32),
        edge_var=np.array([0, 1, 1, 2], i32),
    )
    inst = _Tables(*(np.array(x, i32) for x in ([0, 1], [0], [0, 1], [0, 1], [0])))
    syndrome = np.array([1, 0], np.uint8)
    flags = np.array([0], i32)
    for min_sum in (False, True):
        for layered in (False, True):
            opt = FastOptions(iterations=3, layered=layered, min_sum=min_sum, average_from=1)
            FastBP(graph, inst, opt, np.log([0.9]), np.log([0.1])).run(flags, syndrome)
    _WARM = True
