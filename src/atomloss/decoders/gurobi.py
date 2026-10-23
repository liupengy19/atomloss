"""Gurobi backend of the MILP decoders (the only module that touches gurobipy).

Generic parity MILP (the shared form of Envelope-MLE and Average-MLE)::

    minimize  c·x + w·y
    s.t.      A_x x + A_y y - 2 k = s     one row per detector; s = syndrome
              B y = 1                      one one-hot group of y columns per heralded measurement
              x, y binary, k integer in [0, deg // 2] (deg = nonzeros of the detector's row)
    prediction = (o_x·x + o_y·y) mod 2

``ParityMilp`` holds one instance (``A_x``/``A_y`` scipy sparse, any format), ``solve_parity_milp``
builds it with the matrix API (``addMVar`` / ``addMConstr``) in a fresh model of the persistent
per-process Env and maps the outcome to a ``Status``:

    OPTIMAL -> OK;  TIME_LIMIT (and other solver limits) -> TIMEOUT_INCUMBENT / TIMEOUT_NO_INCUMBENT
    WORK_LIMIT -> WORK_LIMIT (incumbent used if any);  terminated by the deadline -> HARD_TIMEOUT
    INFEASIBLE / INF_OR_UNBD / UNBOUNDED / NUMERIC -> MilpInfeasibleError (never a silent 0)

The reported objective is ``c·x + w·y`` of the rounded incumbent (Gurobi's ObjVal sums the
near-integral solution values and can be off by ~1e-6). ``SolverParams.hard_timeout`` > 0 installs
a callback that calls ``model.terminate()`` once that many wall seconds have passed since the solve
started. A user interrupt (Gurobi catches SIGINT) raises KeyboardInterrupt and leaves the Env
usable. ``SolverParams`` rejects unknown Gurobi parameter names when it is built (in the parent,
without an Env), not at the first solve of every worker.

``get_env()`` creates the Env lazily in the calling process (OutputFlag 0, Threads 1) and reuses
it; a forked child never uses an Env inherited from its parent. Never call it in a process that
later forks workers. ``MilpSession`` is the shot loop the MILP decoders share: a subclass only
implements ``build(inputs, k) -> ParityMilp``.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import gurobipy as gp
import numpy as np
import scipy.sparse as sp
from gurobipy import GRB

from atomloss.decoders.base import (
    DecodeResult,
    Fallback,
    ProblemView,
    Selection,
    ShotInputs,
    Status,
    shot_inputs,
)

if TYPE_CHECKING:
    from atomloss.config.decoders import MilpParams
    from atomloss.loss.batch import ShotBatch

__all__ = [
    "MilpInfeasibleError",
    "MilpSession",
    "MilpSolution",
    "ParityMilp",
    "SolverParams",
    "Sparse",
    "close_env",
    "get_env",
    "solve_parity_milp",
]

Sparse = sp.csc_array | sp.csr_array | sp.coo_array | sp.csc_matrix | sp.csr_matrix


class _EnvSlot:
    """The process's Env and the pid that created it (a forked child must not reuse it)."""

    env: gp.Env | None = None
    pid: int | None = None


_ENV = _EnvSlot()

# Gurobi statuses that stop at a solver limit (counted as solver timeouts).
_LIMITS = frozenset(
    {
        GRB.TIME_LIMIT,
        GRB.ITERATION_LIMIT,
        GRB.NODE_LIMIT,
        GRB.SOLUTION_LIMIT,
        GRB.USER_OBJ_LIMIT,
        GRB.MEM_LIMIT,
        GRB.SUBOPTIMAL,
    }
)
_INFEASIBLE = frozenset({GRB.INFEASIBLE, GRB.INF_OR_UNBD, GRB.UNBOUNDED, GRB.NUMERIC})
_FALLBACK = frozenset({Status.TIMEOUT_NO_INCUMBENT, Status.HARD_TIMEOUT})


class MilpInfeasibleError(RuntimeError):
    """The parity MILP of a shot has no solution (impossible for inputs the model can produce)."""


def get_env() -> gp.Env:
    """The persistent Gurobi Env of this process (created on first use)."""
    pid = os.getpid()
    if _ENV.env is None or pid != _ENV.pid:
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.setParam("LogToConsole", 0)
        env.setParam("LogFile", "")
        env.setParam("Threads", 1)
        env.start()
        _ENV.env, _ENV.pid = env, pid
    return _ENV.env


def close_env() -> None:
    """Dispose of this process's Env (a new one is created on the next ``get_env``)."""
    if _ENV.env is not None and os.getpid() == _ENV.pid:
        _ENV.env.dispose()
    _ENV.env, _ENV.pid = None, None


# Gurobi parameter names (case-insensitive), for checks that need no Env.
_PARAM_NAMES = frozenset(n.lower() for n in dir(GRB.Param) if not n.startswith("_"))


@dataclass(frozen=True, slots=True)
class SolverParams:
    time_limit: float = 60.0  # Gurobi TimeLimit [s]
    mip_gap: float = 0.01  # Gurobi MIPGap
    work_limit: float = 0.0  # Gurobi WorkLimit; 0 = off
    hard_timeout: float = 0.0  # in-process wall deadline [s] -> terminate(); 0 = off
    gurobi_params: tuple[tuple[str, int | float | str], ...] = ()  # applied last

    def __post_init__(self) -> None:
        # a misspelt name would otherwise fail the first solve of every worker
        unknown = [name for name, _ in self.gurobi_params if name.lower() not in _PARAM_NAMES]
        if unknown:
            raise ValueError(f"unknown Gurobi parameter(s) {', '.join(map(repr, unknown))}")

    @classmethod
    def from_config(cls, cfg: MilpParams) -> SolverParams:
        """Settings of a MILP decoder config (deadline = ``cfg.effective_hard_timeout``)."""
        return cls(
            time_limit=cfg.time_limit,
            mip_gap=cfg.mip_gap,
            work_limit=cfg.work_limit,
            hard_timeout=cfg.effective_hard_timeout,
            gurobi_params=tuple(cfg.gurobi_params.items()),
        )

    def with_params(self, **params: int | float | str) -> SolverParams:
        """Copy with extra Gurobi parameters."""
        merged = dict(self.gurobi_params) | params
        return SolverParams(
            self.time_limit, self.mip_gap, self.work_limit, self.hard_timeout, tuple(merged.items())
        )

    def apply(self, model: gp.Model) -> None:
        model.setParam("TimeLimit", self.time_limit)
        model.setParam("MIPGap", self.mip_gap)
        if self.work_limit > 0:
            model.setParam("WorkLimit", self.work_limit)
        for name, value in self.gurobi_params:
            model.setParam(name, value)


@dataclass(frozen=True, slots=True, eq=False)
class ParityMilp:
    """One parity MILP (see the module docstring); y and its groups are optional."""

    syndrome: np.ndarray  # bool [D]
    a_x: Sparse  # [D, n_x] 0/1
    c: np.ndarray  # f64 [n_x]
    o_x: np.ndarray  # bool [n_x]
    a_y: Sparse | None = None  # [D, n_y] 0/1
    w: np.ndarray | None = None  # f64 [n_y]
    o_y: np.ndarray | None = None  # bool [n_y]
    group_ptr: np.ndarray | None = None  # int64 [G + 1]: group g = y[group_ptr[g]:group_ptr[g+1]]

    @property
    def num_detectors(self) -> int:
        return len(self.syndrome)

    @property
    def num_x(self) -> int:
        return int(self.a_x.shape[1])

    @property
    def num_y(self) -> int:
        return 0 if self.a_y is None else int(self.a_y.shape[1])

    @property
    def num_groups(self) -> int:
        return 0 if self.group_ptr is None else len(self.group_ptr) - 1

    def validate(self) -> None:
        d, n_x, n_y = self.num_detectors, self.num_x, self.num_y
        if self.a_x.shape[0] != d or self.c.shape != (n_x,) or self.o_x.shape != (n_x,):
            raise ValueError("a_x, c and o_x do not match the syndrome")
        if self.a_y is None:
            if self.w is not None or self.o_y is not None or self.group_ptr is not None:
                raise ValueError("w, o_y and group_ptr need a_y")
            return
        if self.a_y.shape[0] != d or self.w is None or self.o_y is None:
            raise ValueError("a_y needs w and o_y of matching shape")
        if self.w.shape != (n_y,) or self.o_y.shape != (n_y,) or self.group_ptr is None:
            raise ValueError("w and o_y must have one entry per y column, and groups are needed")
        ptr = self.group_ptr
        if ptr[0] != 0 or ptr[-1] != n_y or bool(np.any(np.diff(ptr) <= 0)):
            raise ValueError("groups must be non-empty and cover the y columns in order")


@dataclass(frozen=True, slots=True, eq=False)
class MilpSolution:
    status: Status
    gurobi_status: int
    prediction: bool | None  # None without an incumbent
    objective: float  # c.x + w.y of the (rounded) incumbent; nan without one
    bound: float  # best bound (nan if unavailable)
    solcount: int
    runtime: float  # Gurobi Runtime [s]
    work: float  # Gurobi Work units
    x: np.ndarray | None  # bool [n_x] incumbent
    y: np.ndarray | None  # bool [n_y] incumbent

    @property
    def use_fallback(self) -> bool:
        """The decoder must use the fallback prediction (no incumbent, or a hard timeout)."""
        return self.prediction is None or self.status in _FALLBACK


def _constraints(milp: ParityMilp) -> tuple[sp.csr_array, np.ndarray]:
    """[A_x | A_y | -2 I] as int8 CSR and the row degrees of [A_x | A_y]."""
    blocks: list[Any] = [sp.csc_array(milp.a_x, dtype=np.int8)]
    if milp.a_y is not None:
        blocks.append(sp.csc_array(milp.a_y, dtype=np.int8))
    left = sp.hstack(blocks, format="csr", dtype=np.int8)
    deg = np.diff(left.indptr)
    eye = sp.eye_array(milp.num_detectors, dtype=np.int8, format="csr")
    full = sp.hstack([left, eye * np.int8(-2)], format="csr", dtype=np.int8)
    return sp.csr_array(full), deg.astype(np.int64)


def solve_parity_milp(
    milp: ParityMilp, params: SolverParams, *, env: gp.Env | None = None
) -> MilpSolution:
    """Solve one parity MILP (see the module docstring for the status contract)."""
    milp.validate()
    d, n_x, n_y = milp.num_detectors, milp.num_x, milp.num_y
    n_b = n_x + n_y
    a, deg = _constraints(milp)
    obj = np.zeros(n_b + d, dtype=np.float64)
    obj[:n_x] = milp.c
    if milp.w is not None:
        obj[n_x:n_b] = milp.w
    ub = np.ones(n_b + d, dtype=np.float64)
    ub[n_b:] = deg // 2
    vtype = np.full(n_b + d, GRB.BINARY)
    vtype[n_b:] = GRB.INTEGER
    with gp.Model(env=env if env is not None else get_env()) as model:
        params.apply(model)
        v = model.addMVar(n_b + d, lb=0.0, ub=ub, obj=obj, vtype=vtype)
        model.addMConstr(a, v, "=", milp.syndrome.astype(np.float64))  # pyright: ignore[reportArgumentType, reportCallIssue]
        if milp.group_ptr is not None and milp.num_groups:
            sizes = np.diff(milp.group_ptr)
            rows = np.repeat(np.arange(milp.num_groups), sizes)
            b = sp.csr_array(
                (np.ones(n_y, dtype=np.int8), (rows, n_x + np.arange(n_y))),
                shape=(milp.num_groups, n_b + d),
            )
            model.addMConstr(b, v, "=", np.ones(milp.num_groups))  # pyright: ignore[reportArgumentType, reportCallIssue]
        fired = False
        if params.hard_timeout > 0:
            deadline = time.monotonic() + params.hard_timeout

            def callback(m: gp.Model, where: int) -> None:
                nonlocal fired
                del where
                if time.monotonic() > deadline:
                    fired = True
                    m.terminate()

            model.optimize(callback)
        else:
            model.optimize()
        gstatus = int(model.Status)
        solcount = int(model.SolCount)
        status = _status(gstatus, solcount, fired, milp)
        values = np.asarray(v.X) if solcount else None
        bound = _attr(model, "ObjBound")
        runtime, work = float(model.Runtime), _attr(model, "Work")
    if values is None:
        return MilpSolution(status, gstatus, None, math.nan, bound, 0, runtime, work, None, None)
    x = values[:n_x] > 0.5
    y = values[n_x:n_b] > 0.5
    flips = int(np.count_nonzero(milp.o_x & x))
    terms = milp.c[x].tolist()
    if milp.o_y is not None and milp.w is not None:
        flips += int(np.count_nonzero(milp.o_y & y))
        terms += milp.w[y].tolist()
    # exact c.x + w.y of the rounded incumbent (ObjVal sums the near-integral values)
    objective = math.fsum(terms)
    return MilpSolution(
        status, gstatus, bool(flips & 1), objective, bound, solcount, runtime, work, x, y
    )


def _attr(model: gp.Model, name: str) -> float:
    try:
        return float(getattr(model, name))
    except (gp.GurobiError, AttributeError):
        return math.nan


def _status(gstatus: int, solcount: int, fired: bool, milp: ParityMilp) -> Status:
    if gstatus == GRB.OPTIMAL:
        return Status.OK
    if gstatus == GRB.WORK_LIMIT:
        return Status.WORK_LIMIT
    if gstatus in _LIMITS:
        return Status.TIMEOUT_INCUMBENT if solcount else Status.TIMEOUT_NO_INCUMBENT
    if gstatus == GRB.INTERRUPTED:
        if fired:
            return Status.HARD_TIMEOUT
        raise KeyboardInterrupt("Gurobi optimisation interrupted")
    detail = (
        f"syndrome weight {int(np.count_nonzero(milp.syndrome))} of {milp.num_detectors} "
        f"detectors, {milp.num_groups} heralded measurement group(s), {milp.num_x} + "
        f"{milp.num_y} binary columns"
    )
    if gstatus in _INFEASIBLE:
        raise MilpInfeasibleError(f"parity MILP has Gurobi status {gstatus} ({detail})")
    raise RuntimeError(f"unexpected Gurobi status {gstatus} ({detail})")


class MilpSession:
    """Shot loop shared by the MILP decoders (``DecoderSession``).

    Per selected shot: engine hard timeouts get the fallback and HARD_TIMEOUT without a solve;
    trivial shots predict 0 (objective 0); every other shot calls ``on_shot(k)``, solves
    ``build(inputs, k)`` and records the status (FLAG_NO_CANDIDATE when the solve was OK but a
    heralded measurement had no candidate event). Fallback predictions are computed in one batch;
    shots that use them have objective nan.
    """

    def __init__(self, view: ProblemView, params: SolverParams, fallback: Fallback) -> None:
        self.view = view
        self.params = params
        self.fallback = fallback
        get_env()  # start the Env (and check the license) when the session opens

    @property
    def env(self) -> gp.Env:
        """This process's Env (``get_env``: a session inherited by a forked child never uses
        its parent's Env)."""
        return get_env()

    def build(self, inputs: ShotInputs, k: int) -> ParityMilp:
        """The MILP of the k-th selected shot (heralds: ``inputs.heralds(k, ...)``)."""
        raise NotImplementedError

    def decode(
        self,
        batch: ShotBatch,
        shots: Selection = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> DecodeResult:
        start = time.perf_counter()
        env = self.env
        inputs = shot_inputs(self.view, batch, shots, hard_timeout=hard_timeout)
        n = len(inputs)
        pred = np.zeros(n, dtype=np.bool_)
        status = np.zeros(n, dtype=np.uint8)
        objective = np.full(n, math.nan)
        fallback = inputs.hard_timeout.copy()
        status[fallback] = Status.HARD_TIMEOUT
        for k in range(n):
            if inputs.hard_timeout[k]:
                continue
            if inputs.trivial[k]:
                objective[k] = 0.0
                continue
            if on_shot is not None:
                on_shot(k)
            milp = self.build(inputs, k)
            try:
                sol = solve_parity_milp(milp, self.params, env=env)
            except MilpInfeasibleError as exc:
                heralds = inputs.heralds(k).tolist()
                raise MilpInfeasibleError(
                    f"{exc}; batch shot {int(inputs.shots[k])}, heralded measurements {heralds}"
                ) from None
            if sol.use_fallback:  # no objective: an incumbent's would not match the prediction
                fallback[k] = True
            else:
                pred[k] = bool(sol.prediction)
                objective[k] = sol.objective
            code = sol.status
            if code == Status.OK and inputs.no_candidate[k]:
                code = Status.FLAG_NO_CANDIDATE
            status[k] = code
        if fallback.any():
            pred[fallback] = self.fallback.predict(inputs.det[fallback])
        return DecodeResult(pred, status, time.perf_counter() - start, objective)

    def close(self) -> None:
        """The Env is per process and kept for later sessions."""
