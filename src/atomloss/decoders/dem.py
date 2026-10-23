"""Sparse detector error models (``SparseDEM``) and the DEM helpers shared by the decoders.

A ``SparseDEM`` is a column table of error mechanisms: ``H`` (scipy CSC, detectors x errors, uint8
ones, detector ids ascending within a column), ``obs`` (does the mechanism flip the decoder's
observable) and ``p`` (float64 probability). Only the observable ``obs_index`` of the problem is
kept; filtered circuits keep their observable indices, so a DEM may mention other (unused) ones.

- ``SparseDEM.from_stim(dem, obs_index)``: one column per ``error`` instruction in DEM order,
  symptoms XOR-combined over ``^`` separators (MILP use). ``decompose=True`` instead gives one
  column per ``^`` component with the instruction's full probability and drops components without
  detectors, as a matching graph needs (matching use, with ``merged``).
- ``merged()``: one column per distinct (detectors, observable) in first-appearance order,
  probabilities combined in order with the independent rule ``p1 (1 - p2) + p2 (1 - p1)``.
- ``sorted()``: columns ordered by (detector tuple, observable), the check-matrix column order of
  the reweighted-matching base graph (``atomloss.decoders.marginal_matching``).
- ``logit_weights(p) = ln((1 - p) / p)`` (computed as ``-log(p / (1 - p))``).
- ``observables_as_detectors(circuit)``: the gauge-tolerant DEM construction (see
  ``atomloss.loss.regen.gauge_tolerant_dem``) as a circuit transform, so that callers building
  many DEMs of one circuit convert once; ``parse_errors`` reads such a DEM (or any DEM) into
  column lists, keeping instruction tags (stim never merges differently-tagged errors).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import stim

from atomloss.loss.model import flat_instructions

__all__ = [
    "GAUGE_DEM_OPTIONS",
    "OBSERVABLE_TAG",
    "ParsedErrors",
    "SparseDEM",
    "csc_from_columns",
    "csc_from_ptr",
    "logit_weights",
    "observables_as_detectors",
    "parse_errors",
    "xor_probability",
]

OBSERVABLE_TAG = "OBSERVABLE"
# stim options of the gauge-tolerant DEM: observables as detectors may be non-deterministic.
GAUGE_DEM_OPTIONS = {"allow_gauge_detectors": True, "approximate_disjoint_errors": True}

Key = tuple[tuple[int, ...], bool]


def logit_weights(p: np.ndarray) -> np.ndarray:
    """``ln((1 - p) / p)`` per mechanism; probabilities must lie in (0, 1)."""
    p = np.asarray(p, dtype=np.float64)
    if p.size and not (float(p.min()) > 0.0 and float(p.max()) < 1.0):
        raise ValueError("logit weights need probabilities in (0, 1)")
    return -np.log(p / (1.0 - p))


def xor_probability(p1: np.ndarray | float, p2: np.ndarray | float) -> np.ndarray:
    """Probability that exactly one of two independent mechanisms fires."""
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    return a * (1.0 - b) + b * (1.0 - a)


def csc_from_columns(columns: Sequence[np.ndarray | Sequence[int]], num_rows: int) -> sp.csc_array:
    """uint8 CSC [num_rows, len(columns)] with ones at the (distinct) row ids of each column."""
    lengths = np.fromiter((len(c) for c in columns), dtype=np.int64, count=len(columns))
    indptr = np.zeros(len(columns) + 1, dtype=np.int64)
    np.cumsum(lengths, out=indptr[1:])
    if indptr[-1]:
        indices = np.concatenate([np.asarray(c, dtype=np.int64) for c in columns])
    else:
        indices = np.zeros(0, dtype=np.int64)
    return csc_from_ptr(indptr, indices, num_rows)


def csc_from_ptr(indptr: np.ndarray, indices: np.ndarray, num_rows: int) -> sp.csc_array:
    """uint8 CSC [num_rows, len(indptr) - 1] of ones; row ids are sorted within each column."""
    num_cols = len(indptr) - 1
    if len(indices) and (int(indices.min()) < 0 or int(indices.max()) >= num_rows):
        raise ValueError(f"row ids must lie in [0, {num_rows})")
    col = np.repeat(np.arange(num_cols, dtype=np.int64), np.diff(indptr))
    order = np.lexsort((indices, col))
    data = np.ones(len(indices), dtype=np.uint8)
    out = sp.csc_array(
        (data, indices[order].astype(np.int32), indptr.astype(np.int32)),
        shape=(num_rows, num_cols),
    )
    out.has_sorted_indices = True
    return out


@dataclass(frozen=True, slots=True)
class ParsedErrors:
    """Columns read from a DEM by ``parse_errors`` (in DEM order)."""

    dets: list[list[int]]  # detector ids per column, ascending, distinct
    obs: list[bool]  # column flips the observable
    p: list[float]
    tags: list[str]  # instruction tag per column


def parse_errors(
    dem: stim.DetectorErrorModel,
    *,
    obs_index: int | None = None,
    obs_detector: int | None = None,
    decompose: bool = False,
) -> ParsedErrors:
    """Error columns of ``dem`` (zero-probability errors skipped).

    The observable bit is the parity of ``L{obs_index}`` targets or, for DEMs of circuits passed
    through ``observables_as_detectors``, of detector ``obs_detector`` (which is then not listed
    among the detectors). See the module docstring for ``decompose``.
    """
    out = ParsedErrors([], [], [], [])
    for inst in dem.flattened():
        if not isinstance(inst, stim.DemInstruction) or inst.type != "error":
            continue
        (prob,) = inst.args_copy()
        if prob == 0.0:
            continue
        groups = inst.target_groups() if decompose else [inst.targets_copy()]
        for group in groups:
            dets: list[int] = []
            flip = False
            for t in group:
                if not isinstance(t, stim.DemTarget):
                    continue
                if t.is_relative_detector_id():
                    if t.val == obs_detector:
                        flip = not flip
                    else:
                        dets.append(t.val)
                elif t.is_logical_observable_id() and t.val == obs_index:
                    flip = not flip
            if decompose and not dets:
                continue  # a matching graph has no edge for a detector-free component
            if len(dets) > 1:
                dets.sort()
                if len(set(dets)) != len(dets):  # a detector in several components cancels
                    dets = sorted(d for d, k in Counter(dets).items() if k % 2)
            out.dets.append(dets)
            out.obs.append(flip)
            out.p.append(prob)
            out.tags.append(inst.tag)
    return out


def observables_as_detectors(
    circuit: stim.Circuit, *, bare_detectors: bool = False
) -> tuple[stim.Circuit, dict[int, int]]:
    """Every observable as a ``DETECTOR[OBSERVABLE]`` over the parity of its records.

    The detectors are appended after the last instruction in ascending observable order, so the
    circuit's detector ids are kept; returns the circuit and {detector id: observable index}.
    ``bare_detectors`` drops DETECTOR coordinates and tags (the DEM then has no ``detector``
    lines, which is faster to read). Build the DEM with ``**GAUGE_DEM_OPTIONS``.
    """
    converted = stim.Circuit()
    records: dict[int, set[int]] = {}  # observable -> absolute measurement ids (parity)
    num_meas = num_dets = 0
    for op in flat_instructions(circuit):
        if op.name == "OBSERVABLE_INCLUDE":
            parity = records.setdefault(int(op.gate_args_copy()[0]), set())
            for t in op.targets_copy():
                if not t.is_measurement_record_target:
                    raise ValueError(f"only measurement-record targets are supported in {op}")
                parity ^= {num_meas + t.value}
            continue
        if op.name == "DETECTOR":
            num_dets += 1
            if bare_detectors:
                converted.append("DETECTOR", op.targets_copy())
                continue
        converted.append(op)
        num_meas += op.num_measurements
    observable_of: dict[int, int] = {}
    for index in sorted(records):
        observable_of[num_dets + len(observable_of)] = index
        targets = [stim.target_rec(m - num_meas) for m in sorted(records[index])]
        converted.append("DETECTOR", targets, tag="" if bare_detectors else OBSERVABLE_TAG)
    return converted, observable_of


@dataclass(frozen=True, slots=True, eq=False)
class SparseDEM:
    """Error mechanisms as columns (see the module docstring)."""

    H: sp.csc_array  # uint8 [D, E]
    obs: np.ndarray  # bool [E]
    p: np.ndarray  # float64 [E]

    @classmethod
    def from_stim(
        cls,
        dem: stim.DetectorErrorModel,
        obs_index: int,
        *,
        decompose: bool = False,
        num_detectors: int | None = None,
    ) -> SparseDEM:
        parsed = parse_errors(dem, obs_index=obs_index, decompose=decompose)
        num = dem.num_detectors if num_detectors is None else num_detectors
        return cls.from_columns(parsed.dets, parsed.obs, parsed.p, num)

    @classmethod
    def from_columns(
        cls,
        dets: Sequence[np.ndarray | Sequence[int]],
        obs: Iterable[bool] | np.ndarray,
        p: Iterable[float] | np.ndarray,
        num_detectors: int,
    ) -> SparseDEM:
        return cls(
            H=csc_from_columns(dets, num_detectors),
            obs=np.fromiter(obs, dtype=np.bool_) if not isinstance(obs, np.ndarray) else obs,
            p=np.asarray(list(p) if not isinstance(p, np.ndarray) else p, dtype=np.float64),
        )

    def __post_init__(self) -> None:
        e = self.H.shape[1]
        if self.obs.shape != (e,) or self.p.shape != (e,):
            raise ValueError(f"obs and p must have shape ({e},)")
        if self.obs.dtype != np.bool_:
            object.__setattr__(self, "obs", self.obs.astype(np.bool_))

    @property
    def num_detectors(self) -> int:
        return int(self.H.shape[0])

    @property
    def num_errors(self) -> int:
        return int(self.H.shape[1])

    def __len__(self) -> int:
        return self.num_errors

    def column(self, j: int) -> np.ndarray:
        """int32 detector ids of mechanism ``j`` (ascending)."""
        return self.H.indices[self.H.indptr[j] : self.H.indptr[j + 1]]

    def column_lists(self) -> list[list[int]]:
        ptr, ind = self.H.indptr.tolist(), self.H.indices.tolist()
        return [ind[ptr[j] : ptr[j + 1]] for j in range(self.num_errors)]

    def column_keys(self) -> list[Key]:
        """(detector tuple, observable) per mechanism."""
        flips = self.obs.tolist()
        return [(tuple(d), flips[j]) for j, d in enumerate(self.column_lists())]

    def weights(self) -> np.ndarray:
        """``ln((1 - p) / p)`` per mechanism."""
        return logit_weights(self.p)

    def select(self, columns: np.ndarray | slice) -> SparseDEM:
        """The mechanisms ``columns`` (an index array or a slice), in that order."""
        cols = np.arange(self.num_errors)[columns] if isinstance(columns, slice) else columns
        cols = np.asarray(cols, dtype=np.int64)
        sub = self.H[:, cols]
        return SparseDEM(sp.csc_array(sub, dtype=np.uint8), self.obs[cols], self.p[cols])

    def sorted(self) -> SparseDEM:
        """Mechanisms ordered by (detector tuple, observable); stable for equal keys."""
        keys = self.column_keys()
        order = np.asarray(sorted(range(len(keys)), key=keys.__getitem__), dtype=np.int64)
        return self.select(order)

    def merged(self) -> SparseDEM:
        """One mechanism per distinct (detectors, observable), in first-appearance order."""
        keys = self.column_keys()
        first: dict[Key, int] = {}
        group = np.fromiter(
            (first.setdefault(k, len(first)) for k in keys), dtype=np.int64, count=len(keys)
        )
        if len(first) == len(keys):
            return self
        _, heads = np.unique(group, return_index=True)  # first mechanism of each group
        p = self.p[heads].copy()
        # rank of each mechanism among the earlier ones of its group: combine rank by rank, so
        # every group is folded in DEM order.
        order = np.argsort(group, kind="stable")
        starts = np.searchsorted(group[order], np.arange(len(first)))
        rank = np.empty(len(keys), dtype=np.int64)
        rank[order] = np.arange(len(keys)) - np.repeat(starts, np.bincount(group))
        for r in range(1, int(rank.max()) + 1):
            sel = rank == r
            g = group[sel]
            p[g] = xor_probability(p[g], self.p[sel])
        return SparseDEM(self.select(heads).H, self.obs[heads], p)
