"""Marginal-Matching and the reweighted-matching engine it shares with Envelope-Matching.

**Reweighted matching.** The base graph is the matching graph of the problem's loss-free
decomposed DEM (``LossProblem.matching_dem``): one edge per distinct (detectors, observable),
probabilities XOR-combined in DEM order, weights ``ln((1 - p) / p)``, laid out as a check matrix
with columns sorted by (detectors, observable) (``BaseGraph``). Every measurement owns a list of
edge contributions (``EdgeTable``), each with a factor ``f = 1 - 2 q = tanh(w / 2)`` (for a weight
``w``; raised to its multiplicity). A shot's heralded measurements merge their contributions into
the graph with the independent rule, which multiplies the factors (pymatching
``merge_strategy="independent"``: the weight boxplus of adding the edges one by one); the graph is
rebuilt with ``Matching.from_check_matrix`` and the shot decoded. Factors are handled as
``log f`` (``log_factor_of_probability``, ``log_factor_of_weight``): ``1 - 2 q`` has no
significant digit left for ``q`` near 0, while the logarithms keep the merged weights within
rounding of pymatching's weight-space merges for every ``q`` in (0, 1/2]. As in pymatching, a
contribution to a base pair keeps the base edge's observable, and a pair outside the base graph
takes the observable of its first contribution (heralds in ascending order). Shots with the same
contributing heralds share one graph (``decode_batch``); shots with none use the base graph; shots
with an all-zero syndrome predict 0.

**Marginal edges** (Gu et al., "Optimizing quantum error correction protocols with erasure
qubits"). For measurement ``m`` with loss events ``L_m`` (ascending = temporal order) the
conditional marginal of event ``j`` is ``c_j = sum_{k <= j} p_k / sum_{k in L_m} p_k``. Walking
the Pauli-free loss circuit, the atom of event ``j`` carries ``c_j`` from the loss on (later
events overwrite it) and gets ``X_ERROR(q)`` + ``Z_ERROR(q)``, ``q = (1 - sqrt(1 - c)) / 2``,
after every one-qubit gate and every two-qubit gate other than a shuttling swap, and before its
measurement, which ends it. The walker follows the sampler semantics (``LossModel``): only
``SWAP[SHUTTLING_SWAP]`` moves the atom, ``R[REFILL]`` ends it and is dropped, plain resets and
plain swaps neither end nor move it (the circuits of ``atomloss.circuits`` have shuttling swaps
only, no refill and no reset of an atom that may be lost). The edges of ``m`` are the components
of the decomposed DEM of these insertions (``decompose_errors=True``), XOR-merged per (detectors,
observable) and applied with their own weights ``ln((1 - q) / q)`` (scale 1, not relative to the
base graph).

All measurements are computed in ONE tagged DEM pass (insertions tagged ``M{m}``; stim never
merges differently-tagged errors). stim decomposes a hyperedge using the graphlike errors present
in the model, so the decomposition depends on the other insertions: measurements with a
decomposed error are recomputed from a circuit holding only their own insertions (a
per-measurement DEM), one ``map_fn`` task each (rare: e.g. errors spread over two patches).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pymatching
import scipy.sparse as sp
import stim

from atomloss.decoders.base import DecodeResult, ProblemView, Selection, Status, shot_inputs
from atomloss.decoders.dem import SparseDEM, csc_from_columns, parse_errors
from atomloss.decoders.naive_matching import NaiveFallback, decode_or_zero, warn_unmatched
from atomloss.loss.model import (
    ANNOTATIONS,
    GATES_1Q,
    GATES_2Q,
    LOSS_TAG,
    MEASUREMENTS,
    NOOP_NOISE,
    PAULI_NOISE,
    REFILL_TAG,
    RESETS,
    SHUTTLING_SWAP_TAG,
    flat_instructions,
)

if TYPE_CHECKING:
    from atomloss.config.decoders import MarginalMatchingConfig
    from atomloss.decoders.base import MapFn
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem
    from atomloss.loss.batch import ShotBatch
    from atomloss.loss.model import LossModel

__all__ = [
    "BaseGraph",
    "EdgeTable",
    "MarginalEdge",
    "PreparedMarginalMatching",
    "ReweightedMatchingSession",
    "conditional_marginals",
    "log_factor_of_probability",
    "log_factor_of_weight",
    "marginal_edges",
    "prepare",
    "weight_of_log_factor",
]

_MAX_SHARDS = 64  # map_fn tasks of the per-measurement recomputation

Dets = tuple[int, ...]
MarginalEdge = tuple[Dets, bool, float]  # (detectors, observable, merged probability q)
Components = tuple[list[list[int]], list[bool], list[float]]


# --------------------------------------------------------------------------------------------
# Reweighted matching
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class BaseGraph:
    """Detector pairs of the loss-free matching graph, in check-matrix column order
    (``SparseDEM.sorted``).

    Pair ``j`` is a set of one (boundary) or two detectors; parallel edges (same detectors,
    different observable) are reduced as ``from_check_matrix`` does by default (the smallest
    weight wins, the first one on ties).
    """

    H: sp.csc_array  # uint8 [D, B]
    weight: np.ndarray  # float64 [B]: ln((1 - p) / p) of the kept edge
    fault: np.ndarray  # bool [B]: the kept edge flips the observable
    avg_weight: float  # mean weight of all edges, parallel ones included

    @classmethod
    def from_problem(cls, problem: LossProblem) -> BaseGraph:
        """The base graph of ``problem`` (memoised on it)."""
        return problem.memo("matching_base_graph", lambda: cls.build(problem))

    @classmethod
    def build(cls, problem: LossProblem) -> BaseGraph:
        dem = SparseDEM.from_stim(
            problem.matching_dem(),
            problem.obs_index,
            decompose=True,
            num_detectors=problem.num_detectors,
        )
        edges = dem.merged().sorted()
        weights = edges.weights()
        keys = edges.column_keys()
        kept: dict[Dets, int] = {}  # detectors -> edge index kept for the pair
        for j, (dets, _) in enumerate(keys):
            if not 1 <= len(dets) <= 2:
                raise AssertionError(f"decomposed DEM component {dets} is not graphlike")
            i = kept.setdefault(dets, j)
            if weights[j] < weights[i]:
                kept[dets] = j
        cols = np.fromiter(kept.values(), dtype=np.int64, count=len(kept))
        avg = math.fsum(weights.tolist()) / len(weights) if len(weights) else 1.0
        return cls(
            H=csc_from_columns(list(kept), problem.num_detectors),
            weight=weights[cols],
            fault=edges.obs[cols],
            avg_weight=avg,
        )

    @property
    def num_pairs(self) -> int:
        return int(self.H.shape[1])

    @property
    def num_detectors(self) -> int:
        return int(self.H.shape[0])

    def index(self) -> dict[Dets, int]:
        """Pair id of every detector set of the graph."""
        ptr, ind = self.H.indptr.tolist(), self.H.indices.tolist()
        return {tuple(ind[ptr[j] : ptr[j + 1]]): j for j in range(self.num_pairs)}

    def faults(self) -> dict[Dets, bool]:
        """Observable flip of every detector set of the graph."""
        flips = self.fault.tolist()
        return {dets: flips[j] for dets, j in self.index().items()}


@dataclass(frozen=True, slots=True, eq=False)
class EdgeTable:
    """Edge contributions of every measurement, as pair ids of a base graph.

    Contribution ``k`` adds detector set ``pair[k]`` (a base pair if ``< base.num_pairs``, else
    column ``pair[k] - base.num_pairs`` of ``extra``) with observable ``obs[k]``; the
    contributions of measurement ``m`` are ``meas_ptr[m]:meas_ptr[m + 1]``, in merge order.
    """

    base: BaseGraph
    extra: sp.csc_array  # uint8 [D, X]: detector sets outside the base graph
    meas_ptr: np.ndarray  # int64 [M + 1]
    pair: np.ndarray  # int64 [K]
    obs: np.ndarray  # bool [K]

    @classmethod
    def build(cls, base: BaseGraph, edges: Sequence[Iterable[tuple[Dets, bool]]]) -> EdgeTable:
        """Table of ``edges[m]``: the (detectors, observable) contributions of measurement m."""
        index = base.index()
        extra: dict[Dets, int] = {}
        ptr = [0]
        pair: list[int] = []
        obs: list[bool] = []
        for contributions in edges:
            for dets, flip in contributions:
                if not 1 <= len(dets) <= 2:
                    raise ValueError(f"matching edges need one or two detectors, got {dets}")
                j = index.get(dets)
                if j is None:
                    j = extra.setdefault(dets, base.num_pairs + len(extra))
                pair.append(j)
                obs.append(flip)
            ptr.append(len(pair))
        return cls(
            base=base,
            extra=csc_from_columns(list(extra), base.num_detectors),
            meas_ptr=np.asarray(ptr, dtype=np.int64),
            pair=np.asarray(pair, dtype=np.int64),
            obs=np.asarray(obs, dtype=np.bool_),
        )

    @property
    def num_measurements(self) -> int:
        return len(self.meas_ptr) - 1

    @property
    def num_contributions(self) -> int:
        return len(self.pair)

    def detector_sets(self) -> list[Dets]:
        """Detector set of every pair id (base pairs, then extra ones)."""
        out: list[Dets] = []
        for h in (self.base.H, self.extra):
            ptr, ind = h.indptr.tolist(), h.indices.tolist()
            out.extend(tuple(ind[ptr[j] : ptr[j + 1]]) for j in range(h.shape[1]))
        return out

    def measurement_edges(self, m: int) -> list[tuple[Dets, bool]]:
        """(detectors, observable) of the contributions of measurement ``m``, in order."""
        sets = self.detector_sets()
        lo, hi = int(self.meas_ptr[m]), int(self.meas_ptr[m + 1])
        return [(sets[j], bool(o)) for j, o in zip(self.pair[lo:hi], self.obs[lo:hi], strict=True)]


def log_factor_of_probability(q: np.ndarray) -> np.ndarray:
    """float64 ``log(1 - 2 q)`` of probabilities ``q`` in [0, 1/2] (-inf at 1/2)."""
    with np.errstate(divide="ignore"):
        return np.log1p(-2.0 * np.asarray(q, dtype=np.float64))


def log_factor_of_weight(w: np.ndarray) -> np.ndarray:
    """float64 ``log|tanh(w / 2)|`` (-inf at 0), accurate for small and large ``|w|``."""
    a = np.abs(np.asarray(w, dtype=np.float64))
    small = a < 1.0
    e = np.exp(-np.where(small, 1.0, a))
    with np.errstate(divide="ignore"):
        return np.where(small, np.log(np.tanh(0.5 * a)), np.log1p(-e) - np.log1p(e))


def weight_of_log_factor(s: np.ndarray) -> np.ndarray:
    """float64 ``2 atanh(exp(s))`` for ``s <= 0``: the weight of factor ``exp(s)`` (0 at -inf)."""
    s = np.asarray(s, dtype=np.float64)
    with np.errstate(divide="ignore"):
        return np.log1p(2.0 * np.exp(s) / np.abs(np.expm1(s)))


def _ranges(ptr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Concatenated ``arange(ptr[r], ptr[r + 1])`` of ``rows``, in the given order."""
    start = ptr[rows]
    lengths = ptr[rows + 1] - start
    offsets = np.arange(int(lengths.sum()), dtype=np.int64)
    offsets -= np.repeat(np.cumsum(lengths) - lengths, lengths)
    return np.repeat(start, lengths) + offsets


class ReweightedMatchingSession:
    """``DecoderSession`` of the reweighted matching decoders (see the module docstring).

    ``log_factor[k]`` is ``log(1 - 2 q)`` of contribution ``k`` of ``table`` (<= 0; -inf for
    q = 1/2, i.e. weight 0). Statuses are OK, and HARD_TIMEOUT (naive-matching prediction) for the
    positions the engine passes in ``hard_timeout``. A syndrome that the graph cannot match at all
    (a connected component without a boundary has odd parity, e.g. without Pauli noise and with a
    missed herald) predicts 0, gets UNMATCHED and is counted in ``unmatched``.
    """

    def __init__(
        self,
        view: ProblemView,
        table: EdgeTable,
        log_factor: np.ndarray,
        fallback: NaiveFallback,
    ) -> None:
        log_factor = np.asarray(log_factor, dtype=np.float64)
        if log_factor.shape != table.pair.shape:
            raise ValueError(
                f"expected {table.num_contributions} log factors, got {log_factor.shape}"
            )
        if not np.all(log_factor <= 0.0):
            raise ValueError("log merge factors log(1 - 2q) must lie in [-inf, 0]")
        if table.base.num_detectors != view.num_detectors:
            raise ValueError("edge table and problem have different detector counts")
        if table.num_measurements != view.num_measurements:
            raise ValueError("edge table and problem have different measurement counts")
        base = table.base
        # log factor 0 (q = 0, an infinite weight) changes nothing: drop those contributions
        useful = log_factor < 0.0
        num_meas = table.num_measurements
        meas_of = np.repeat(np.arange(num_meas, dtype=np.int64), np.diff(table.meas_ptr))
        ptr = np.zeros(num_meas + 1, dtype=np.int64)
        np.cumsum(np.bincount(meas_of[useful], minlength=num_meas), out=ptr[1:])
        self.view = view
        self.fallback = fallback
        self.num_base = base.num_pairs
        self.meas_ptr = ptr
        self.pair = table.pair[useful]
        self.log_factor = log_factor[useful]
        self.obs = table.obs[useful]
        self.base_weight = base.weight
        self.base_log_factor = log_factor_of_weight(base.weight)
        self.base_sign = np.where(base.weight < 0.0, -1.0, 1.0)  # p > 1/2: negative factor
        self.base_fault = base.fault.astype(np.uint8)
        self.useful_meas = np.diff(ptr) > 0
        self.H = sp.csc_matrix(sp.hstack([base.H, table.extra], format="csc"), dtype=np.uint8)
        self.H_base = sp.csc_matrix(base.H, dtype=np.uint8)
        self.F_base = sp.csc_matrix(self.base_fault.reshape(1, -1))
        self.unmatched = 0
        self._base_matching: pymatching.Matching | None = None

    # -- graphs -------------------------------------------------------------------------------

    def base_matching(self) -> pymatching.Matching:
        if self._base_matching is None:
            self._base_matching = self._from_check_matrix(
                self.H_base, self.base_weight, self.F_base
            )
        return self._base_matching

    @staticmethod
    def _from_check_matrix(
        h: sp.csc_matrix, weights: np.ndarray, faults: sp.csc_matrix
    ) -> pymatching.Matching:
        return pymatching.Matching.from_check_matrix(
            h, weights=weights, faults_matrix=faults, use_virtual_boundary_node=True
        )

    def merged_weights(self, heralds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Graph of heralded measurements ``heralds``: (pair ids, weights, observable faults).

        All base pairs come first (in order), then the touched extra pairs.
        """
        idx = _ranges(self.meas_ptr, np.asarray(heralds, dtype=np.int64))
        weights = self.base_weight.copy()
        if not len(idx):
            return np.arange(self.num_base), weights, self.base_fault
        pid = self.pair[idx]
        touched, first, inv = np.unique(pid, return_index=True, return_inverse=True)
        in_base = touched < self.num_base
        base_pairs = touched[in_base]
        s = np.bincount(inv, weights=self.log_factor[idx], minlength=len(touched))
        s[in_base] += self.base_log_factor[base_pairs]
        merged = weight_of_log_factor(s)
        weights[base_pairs] = self.base_sign[base_pairs] * merged[in_base]
        if in_base.all():
            return np.arange(self.num_base), weights, self.base_fault
        new = ~in_base
        pairs = np.concatenate([np.arange(self.num_base), touched[new]])
        faults = np.concatenate([self.base_fault, self.obs[idx[first[new]]].astype(np.uint8)])
        return pairs, np.concatenate([weights, merged[new]]), faults

    def matching(self, heralds: np.ndarray) -> pymatching.Matching:
        """The reweighted matching graph of a shot with heralded measurements ``heralds``."""
        heralds = np.asarray(heralds, dtype=np.int64)
        heralds = heralds[self.useful_meas[heralds]]
        if not len(heralds):
            return self.base_matching()
        pairs, weights, faults = self.merged_weights(heralds)
        if len(pairs) == self.num_base:
            return self._from_check_matrix(self.H_base, weights, self.F_base)
        f = sp.csc_matrix(faults.reshape(1, -1))
        return self._from_check_matrix(self.H[:, pairs], weights, f)

    # -- decoding -----------------------------------------------------------------------------

    def decode(
        self,
        batch: ShotBatch,
        shots: Selection = None,
        *,
        hard_timeout: Sequence[int] = (),
        on_shot: Callable[[int], None] | None = None,
    ) -> DecodeResult:
        del on_shot  # no per-shot solve to report
        start = time.perf_counter()
        inputs = shot_inputs(self.view, batch, shots, hard_timeout=hard_timeout)
        n = len(inputs)
        pred = np.zeros(n, dtype=np.bool_)
        status = np.zeros(n, dtype=np.uint8)
        killed = inputs.hard_timeout
        if killed.any():
            pred[killed] = self.fallback.predict(inputs.det[killed])
            status[killed] = Status.HARD_TIMEOUT
        todo = np.flatnonzero(~killed & inputs.det.any(axis=1))  # a quiet syndrome predicts 0
        useful = self.useful_meas[inputs.herald_ids]
        groups: dict[bytes, list[int]] = {}
        ptr, ids = inputs.herald_ptr.tolist(), inputs.herald_ids
        for k in todo.tolist():
            lo, hi = ptr[k], ptr[k + 1]
            key = ids[lo:hi][useful[lo:hi]].tobytes()
            groups.setdefault(key, []).append(k)
        for key, members in groups.items():
            heralds = np.frombuffer(key, dtype=np.int32)
            rows = np.asarray(members, dtype=np.int64)
            group_pred, unmatched = self._decode_group(self.matching(heralds), inputs.det[rows])
            pred[rows] = group_pred
            status[rows[unmatched]] = Status.UNMATCHED
        return DecodeResult(pred, status, time.perf_counter() - start)

    def _decode_group(
        self, matching: pymatching.Matching, det: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        pred, unmatched = decode_or_zero(matching, det.astype(np.uint8))
        count = int(np.count_nonzero(unmatched))
        if count:
            if not self.unmatched:
                warn_unmatched(count, len(det))
            self.unmatched += count
        return _first_column(pred), unmatched

    def close(self) -> None:
        self._base_matching = None


def _first_column(result: object) -> np.ndarray:
    """bool [S] first predicted observable of a pymatching [S, O] result (False if O = 0)."""
    pred = np.asarray(result)
    if pred.ndim != 2 or pred.shape[1] == 0:
        return np.zeros(len(pred), dtype=np.bool_)
    return pred[:, 0].astype(np.bool_)


# --------------------------------------------------------------------------------------------
# Marginal edges
# --------------------------------------------------------------------------------------------


def conditional_marginals(model: LossModel) -> np.ndarray:
    """float64 [L]: ``c_j`` of every loss event for its measurement (0 for unmeasured events).

    The sums run in event order; the last ``c`` of a measurement is 1.0 (up to rounding).
    """
    out = np.zeros(model.num_loss, dtype=np.float64)
    probs = model.loss_prob.tolist()
    m2l = model.measurement_to_loss
    ptr, ind = m2l.indptr.tolist(), m2l.indices.tolist()
    for m in range(model.num_measurements):
        events = ind[ptr[m] : ptr[m + 1]]
        total = sum(probs[e] for e in events)
        cum = 0.0
        for e in events:
            cum += probs[e]
            out[e] = cum / total if total > 0 else 0.0
    return out


def marginal_error(c: float) -> float:
    """``q(c) = (1 - sqrt(1 - min(c, 1))) / 2``: X and Z flip probability of marginal ``c``."""
    return 0.5 * (1.0 - math.sqrt(1.0 - min(c, 1.0)))


@dataclass(frozen=True, slots=True)
class _MarginalProgram:
    """Program lines of the tagged marginal circuit; ``owner[i]`` is the measurement whose
    insertion line ``i`` is, -1 for the lines of the circuit itself."""

    lines: list[str]
    owner: np.ndarray  # int64 [len(lines)]

    def text(self, only: int | None = None) -> str:
        """All lines, or the circuit lines plus the insertions of measurement ``only``."""
        if only is None:
            return "\n".join(self.lines)
        keep = np.flatnonzero((self.owner < 0) | (self.owner == only)).tolist()
        return "\n".join([self.lines[i] for i in keep])


def _marginal_program(problem: LossProblem) -> _MarginalProgram:
    model = problem.model
    l2m = model.loss_to_measurement
    owner_of = np.full(model.num_loss, -1, dtype=np.int64)
    measured = np.flatnonzero(l2m.lengths() > 0)
    owner_of[measured] = l2m.indices[l2m.indptr[measured]]
    marg = conditional_marginals(model)
    lines: list[str] = []
    owner: list[int] = []
    atom: dict[int, tuple[int, str]] = {}  # qubit -> (measurement, repr of q) of its atom
    event = 0

    def emit(line: str) -> None:
        lines.append(line)
        owner.append(-1)

    def errors(q: int) -> None:
        state = atom.get(q)
        if state is not None:
            m, arg = state
            lines.append(f"X_ERROR[M{m}]({arg}) {q}\nZ_ERROR[M{m}]({arg}) {q}")
            owner.append(m)

    for op in flat_instructions(problem.pauli_free_circuit):
        name, tag = op.name, op.tag
        if tag == LOSS_TAG:
            for q in _qubits(op):
                m, c = int(owner_of[event]), float(marg[event])
                event += 1
                if m < 0:
                    continue  # never measured (refilled): no marginal
                if c > 0:
                    atom[q] = (m, repr(marginal_error(c)))
                else:
                    atom.pop(q, None)
        elif name in GATES_2Q:
            qubits = _qubits(op)
            for a, b in zip(qubits[::2], qubits[1::2], strict=True):
                emit(f"{name} {a} {b}")
                if tag == SHUTTLING_SWAP_TAG:
                    carried_a, carried_b = atom.pop(a, None), atom.pop(b, None)
                    if carried_b is not None:
                        atom[a] = carried_b
                    if carried_a is not None:
                        atom[b] = carried_a
                else:
                    errors(a)
                    errors(b)
        elif name in GATES_1Q:
            for q in _qubits(op):
                emit(f"{name} {q}")
                errors(q)
        elif name in RESETS:
            if tag == REFILL_TAG:
                for q in _qubits(op):
                    atom.pop(q, None)
            else:
                emit(f"{name} {' '.join(map(str, _qubits(op)))}")
        elif name in MEASUREMENTS:
            qubits = _qubits(op)
            for q in qubits:
                errors(q)
            emit(_measurement_line(op))
            for q in qubits:
                atom.pop(q, None)
        elif name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            head = name if name == "DETECTOR" else f"{name}({int(op.gate_args_copy()[0])})"
            emit(" ".join([head, *(f"rec[{t.value}]" for t in _records(op))]))
        elif name in ANNOTATIONS or name in NOOP_NOISE:
            continue
        elif name in PAULI_NOISE:
            raise ValueError(f"marginal edges need a Pauli-free circuit, got {op}")
        else:
            raise ValueError(f"marginal edges do not support {op}")
    if event != model.num_loss:
        raise AssertionError(f"walker found {event} loss events, the model {model.num_loss}")
    return _MarginalProgram(lines, np.asarray(owner, dtype=np.int64))


def _qubits(op: stim.CircuitInstruction) -> list[int]:
    targets = op.targets_copy()
    if not all(t.is_qubit_target for t in targets):
        raise ValueError(f"only qubit targets are supported in {op}")
    return [t.value for t in targets]


def _measurement_line(op: stim.CircuitInstruction) -> str:
    """A measurement without arguments or tag (inverted results kept)."""
    targets = (
        f"!{t.value}" if t.is_inverted_result_target else str(t.value) for t in op.targets_copy()
    )
    return " ".join([op.name, *targets])


def _records(op: stim.CircuitInstruction) -> list[stim.GateTarget]:
    targets = op.targets_copy()
    if not all(t.is_measurement_record_target for t in targets):
        raise ValueError(f"only measurement-record targets are supported in {op}")
    return targets


def marginal_dem_task(task: tuple[list[str], np.ndarray, list[int], int]) -> list[Components]:
    """Worker task (module level, so it pickles): for each listed measurement, the decomposed
    components of the marginal circuit holding only its own insertions.

    ``task`` = (program lines, their owners, measurements, observable index); returns one
    (detectors, observable, p) triple of lists per measurement.
    """
    lines, owner, measurements, obs_index = task
    program = _MarginalProgram(lines, owner)
    out: list[Components] = []
    for m in measurements:
        dem = stim.Circuit(program.text(m)).detector_error_model(decompose_errors=True)
        parsed = parse_errors(dem, obs_index=obs_index, decompose=True)
        out.append((parsed.dets, parsed.obs, parsed.p))
    return out


def marginal_edges(problem: LossProblem, *, map_fn: MapFn = map) -> list[list[MarginalEdge]]:
    """Marginal edges of every measurement: [(detectors, observable, q)] in first-appearance
    order, ``q`` XOR-combined over the measurement's DEM components (see the module docstring).
    """
    program = _marginal_program(problem)
    dem = stim.Circuit(program.text()).detector_error_model(decompose_errors=True)
    recompute = sorted(
        {
            int(inst.tag[1:])
            for inst in dem.flattened()
            if isinstance(inst, stim.DemInstruction)
            and inst.type == "error"
            and len(inst.target_groups()) > 1
        }
    )
    parsed = parse_errors(dem, obs_index=problem.obs_index, decompose=True)
    components: list[list[tuple[Dets, bool, float]]] = [[] for _ in range(problem.num_measurements)]
    skip = set(recompute)
    for dets, flip, p, tag in zip(parsed.dets, parsed.obs, parsed.p, parsed.tags, strict=True):
        m = int(tag[1:])
        if m not in skip:
            components[m].append((tuple(dets), flip, p))
    size = max(1, -(-len(recompute) // _MAX_SHARDS))
    shards = [recompute[i : i + size] for i in range(0, len(recompute), size)]
    tasks = [(program.lines, program.owner, ms, problem.obs_index) for ms in shards]
    results = [r for part in map_fn(marginal_dem_task, tasks) for r in part]
    for m, (dets_list, flips, probs) in zip(recompute, results, strict=True):
        components[m] = [(tuple(d), f, p) for d, f, p in zip(dets_list, flips, probs, strict=True)]
    out: list[list[MarginalEdge]] = []
    for parts in components:
        merged: dict[tuple[Dets, bool], float] = {}
        for dets, flip, p in parts:
            if len(dets) > 2:
                raise AssertionError(f"decomposed marginal component {dets} is not graphlike")
            key = (dets, flip)
            q = merged.get(key)
            merged[key] = p if q is None else q * (1.0 - p) + p * (1.0 - q)
        out.append([(dets, flip, q) for (dets, flip), q in merged.items()])
    return out


# --------------------------------------------------------------------------------------------
# Decoder
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class PreparedMarginalMatching:
    view: ProblemView
    table: EdgeTable
    log_factor: np.ndarray  # float64 [K]: log(1 - 2q) of every marginal edge
    fallback: NaiveFallback

    @property
    def kind(self) -> Literal["matching"]:
        return "matching"

    def open(self) -> ReweightedMatchingSession:
        return ReweightedMatchingSession(self.view, self.table, self.log_factor, self.fallback)


def prepare(
    problem: LossProblem,
    cfg: MarginalMatchingConfig,
    *,
    map_fn: MapFn = map,
    cache: PrepCache | None = None,
) -> PreparedMarginalMatching:
    del cfg, cache  # no options; the precomputation takes seconds at d = 9 (no disk cache)
    edges = marginal_edges(problem, map_fn=map_fn)
    table = EdgeTable.build(
        BaseGraph.from_problem(problem), [[(d, o) for d, o, _ in m] for m in edges]
    )
    q = np.fromiter((q for m in edges for _, _, q in m), dtype=np.float64, count=len(table.pair))
    return PreparedMarginalMatching(
        view=problem.view,
        table=table,
        log_factor=log_factor_of_probability(q),
        fallback=NaiveFallback.from_problem(problem),
    )
