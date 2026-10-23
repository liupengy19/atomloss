"""EventRows: the DEM rows that each loss event's envelope adds, for every reachable event.

A loss event is *reachable* when some measurement lists it in ``model.measurement_to_loss`` (the
only events the loss-aware decoders use). Its rows are the error mechanisms (detector set,
observable bit, probability) of its envelope, read from a gauge-tolerant DEM (observable as a
detector, gauge detectors allowed, no decomposition):

- ``Envelope.PAULI``: X_ERROR(0.5) + Z_ERROR(0.5) on the lost atom at the loss, after every
  one-qubit gate on it, before every CX in which its role (control / target) differs from its
  previous CX role, and before its measurement. Only shuttling swaps move the atom; a measurement
  or ``R[REFILL]`` ends it; plain resets do not. All events are computed in ONE DEM pass: every
  insertion is tagged ``L{e}`` and stim never merges errors with different tags, so each tag's
  errors are exactly that event's per-event DEM. Every row has p = 0.5. Plain SWAP and CZ gates
  have no Pauli envelope and raise.
- ``Envelope.REMOVE_GATES``: the DEM of ``circuit_from_loss_events(pauli_free_model, [e])`` (the
  event's gates removed, X_ERROR(0.5) + Z_ERROR(0.5) before its measurement), one DEM per event,
  sharded over ``map_fn`` and cached in a ``PrepCache`` (kind ``event_rows``, keyed on the exact
  text of the Pauli-free circuit without its loss probabilities, ``structure_text``: the rows do
  not depend on them, so every p of a sweep shares one entry). This is also the per-event DEM of
  Average-MLE (rows keep their probabilities; they are 0.5 for Pauli-free circuits).

Rows of an event keep DEM order. Layout: rows of event ``e`` are columns
``event_ptr[e]:event_ptr[e + 1]`` of ``dem`` (a ``SparseDEM``, detectors x rows); unreachable
events have no rows and ``reachable[e]`` False.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import stim

from atomloss.circuits.bundle import exact_text
from atomloss.config.enums import Envelope
from atomloss.decoders.dem import (
    GAUGE_DEM_OPTIONS,
    SparseDEM,
    csc_from_columns,
    csc_from_ptr,
    observables_as_detectors,
    parse_errors,
)
from atomloss.loss.model import (
    ANNOTATIONS,
    GATES_1Q,
    LOSS_TAG,
    MEASUREMENTS,
    NOOP_NOISE,
    PAULI_NOISE,
    REFILL_TAG,
    RESETS,
    SHUTTLING_SWAP_TAG,
    LossModel,
    flat_instructions,
)
from atomloss.loss.regen import circuit_from_loss_events

if TYPE_CHECKING:
    from atomloss.decoders.base import MapFn
    from atomloss.decoders.cache import PrepCache
    from atomloss.decoders.problem import LossProblem

__all__ = ["EVENT_ROWS_VERSION", "EventRows", "structure_text"]

EVENT_ROWS_VERSION = 2  # bump when the rows of an envelope change
CACHE_KIND = "event_rows"
_MAX_SHARDS = 128
_MIN_SHARD = 8


@dataclass(frozen=True, slots=True, eq=False)
class EventRows:
    envelope: Envelope
    event_ptr: np.ndarray  # int64 [L + 1]
    dem: SparseDEM  # rows as columns: H uint8 [D, R], obs bool [R], p float64 [R]
    reachable: np.ndarray  # bool [L]: rows were computed for the event

    @property
    def num_loss(self) -> int:
        return len(self.event_ptr) - 1

    @property
    def num_rows(self) -> int:
        return self.dem.num_errors

    @property
    def num_detectors(self) -> int:
        return self.dem.num_detectors

    def rows(self, e: int) -> slice:
        """Row (column) range of event ``e``."""
        return slice(int(self.event_ptr[e]), int(self.event_ptr[e + 1]))

    def counts(self) -> np.ndarray:
        """int64 [L] rows per event."""
        return np.diff(self.event_ptr)

    def event_keys(self, e: int) -> list[tuple[tuple[int, ...], bool]]:
        """(detector tuple, observable) of the rows of event ``e``, in DEM order."""
        ptr, ind = self.dem.H.indptr, self.dem.H.indices
        return [
            (tuple(ind[ptr[j] : ptr[j + 1]].tolist()), bool(self.dem.obs[j]))
            for j in range(int(self.event_ptr[e]), int(self.event_ptr[e + 1]))
        ]

    def event_dem(self, e: int) -> SparseDEM:
        """The rows of event ``e`` as a SparseDEM."""
        return self.dem.select(self.rows(e))

    def row_bitsets(self) -> list[int]:
        """Each row as a Python int: bit d = detector d, bit D = the observable."""
        flag = 1 << self.num_detectors
        out: list[int] = []
        for dets, obs in zip(self.dem.column_lists(), self.dem.obs.tolist(), strict=True):
            v = flag if obs else 0
            for d in dets:
                v |= 1 << d
            out.append(v)
        return out

    def to_arrays(self) -> dict[str, np.ndarray]:
        h = self.dem.H
        return {
            "envelope": np.asarray(self.envelope.value),
            "event_ptr": self.event_ptr,
            "row_ptr": h.indptr.astype(np.int64),
            "row_dets": h.indices.astype(np.int32),
            "row_obs": self.dem.obs,
            "row_p": self.dem.p,
            "reachable": self.reachable,
            "num_detectors": np.asarray(h.shape[0], dtype=np.int64),
        }

    @classmethod
    def from_arrays(cls, a: dict[str, np.ndarray]) -> EventRows:
        num = int(a["num_detectors"])
        return cls(
            envelope=Envelope(str(a["envelope"])),
            event_ptr=a["event_ptr"].astype(np.int64),
            dem=SparseDEM(
                csc_from_ptr(a["row_ptr"], a["row_dets"].astype(np.int64), num),
                a["row_obs"].astype(np.bool_),
                a["row_p"].astype(np.float64),
            ),
            reachable=a["reachable"].astype(np.bool_),
        )

    @classmethod
    def build(
        cls,
        problem: LossProblem,
        envelope: Envelope,
        *,
        map_fn: MapFn = map,
        cache: PrepCache | None = None,
        events: Sequence[int] | np.ndarray | None = None,
    ) -> EventRows:
        """Rows of ``events`` (default: all reachable events) of ``problem``.

        The full set is memoised on the problem; with a ``cache``, full REMOVE_GATES rows are
        loaded from / stored in it. An explicit ``events`` subset bypasses memo and cache.
        """
        envelope = Envelope(envelope)
        if events is not None:
            subset = np.unique(np.asarray(events, dtype=np.int64))
            return _compute(problem, envelope, subset, map_fn)
        reachable = np.unique(problem.model.measurement_to_loss.indices.astype(np.int64))

        def full() -> EventRows:
            if envelope is not Envelope.REMOVE_GATES or cache is None:
                return _compute(problem, envelope, reachable, map_fn)
            params = {
                "envelope": envelope.value,
                "obs_index": problem.obs_index,
                "version": EVENT_ROWS_VERSION,
            }
            arrays = cache.get_or_build(
                CACHE_KIND,
                params,
                structure_text(problem.pauli_free_circuit),
                lambda: _compute(problem, envelope, reachable, map_fn).to_arrays(),
            )
            return cls.from_arrays(arrays)

        return problem.memo(f"event_rows:{envelope.value}", full)


_LOSS_ARGS = re.compile(rf"^I_ERROR\[{re.escape(LOSS_TAG)}\]\([^)\n]*\)", re.MULTILINE)


def structure_text(circuit: stim.Circuit) -> str:
    """Cache-key text of a Pauli-free loss circuit: its exact text with the ``I_ERROR[loss]``
    probabilities removed. Envelope rows depend on where atoms can be lost, not on how likely
    that is, so a p sweep or another loss / Pauli split of the same circuit shares one entry."""
    return _LOSS_ARGS.sub(f"I_ERROR[{LOSS_TAG}]", exact_text(circuit))


def _assemble(
    envelope: Envelope,
    num_loss: int,
    num_detectors: int,
    events: np.ndarray,
    per_event: Sequence[tuple[list[list[int]], list[bool], list[float]]],
) -> EventRows:
    counts = np.zeros(num_loss, dtype=np.int64)
    counts[events] = [len(obs) for _, obs, _ in per_event]
    event_ptr = np.zeros(num_loss + 1, dtype=np.int64)
    np.cumsum(counts, out=event_ptr[1:])
    order = np.argsort(events, kind="stable")
    dets = [d for i in order for d in per_event[i][0]]
    obs = [o for i in order for o in per_event[i][1]]
    p = [q for i in order for q in per_event[i][2]]
    reachable = np.zeros(num_loss, dtype=np.bool_)
    reachable[events] = True
    dem = SparseDEM(
        csc_from_columns(dets, num_detectors),
        np.asarray(obs, dtype=np.bool_),
        np.asarray(p, dtype=np.float64),
    )
    return EventRows(envelope=envelope, event_ptr=event_ptr, dem=dem, reachable=reachable)


def _compute(
    problem: LossProblem, envelope: Envelope, events: np.ndarray, map_fn: MapFn
) -> EventRows:
    num_loss, num_dets = problem.num_loss, problem.num_detectors
    if len(events) and (int(events[0]) < 0 or int(events[-1]) >= num_loss):
        raise ValueError(f"loss events must lie in [0, {num_loss})")
    if envelope is Envelope.PAULI:
        rows = pauli_envelope_rows(problem.pauli_free_circuit, problem.obs_index, num_loss)
        per_event = [rows[e] for e in events.tolist()]
    else:
        converted, observable_of = observables_as_detectors(
            problem.pauli_free_circuit, bare_detectors=True
        )
        text = exact_text(converted)
        obs_det = _observable_detector(observable_of, problem.obs_index)
        key = hashlib.sha256(text.encode()).hexdigest()
        tasks = [(key, text, obs_det, chunk) for chunk in _shards(events.tolist())]
        per_event = [row for part in map_fn(remove_gates_shard, tasks) for row in part]
    return _assemble(envelope, num_loss, num_dets, events, per_event)


def _shards(events: list[int]) -> Iterator[list[int]]:
    size = max(_MIN_SHARD, math.ceil(len(events) / _MAX_SHARDS))
    for i in range(0, len(events), size):
        yield events[i : i + size]


def _observable_detector(observable_of: dict[int, int], obs_index: int) -> int | None:
    hits = [d for d, k in observable_of.items() if k == obs_index]
    return hits[0] if hits else None


Rows = tuple[list[list[int]], list[bool], list[float]]

# Per-process cache of the remove-gates regeneration model: sha256 of the circuit text -> model.
_REGEN_MODELS: dict[str, LossModel] = {}


def remove_gates_shard(task: tuple[str, str, int | None, list[int]]) -> list[Rows]:
    """Worker task: remove-gates rows of a list of events (module level, so it pickles).

    ``task`` = (sha256 of the text, exact text of the Pauli-free circuit with its observables as
    bare detectors, the problem observable's detector id, events).
    """
    key, text, obs_det, events = task
    model = _REGEN_MODELS.get(key)
    if model is None:
        _REGEN_MODELS.clear()
        model = _REGEN_MODELS[key] = LossModel.from_circuit(stim.Circuit(text))
    out: list[Rows] = []
    for e in events:
        dem = circuit_from_loss_events(model, [e]).detector_error_model(**GAUGE_DEM_OPTIONS)
        parsed = parse_errors(dem, obs_detector=obs_det)
        out.append((parsed.dets, parsed.obs, parsed.p))
    return out


def pauli_envelope_rows(circuit: stim.Circuit, obs_index: int, num_loss: int) -> list[Rows]:
    """Pauli-envelope rows of every loss event of a Pauli-free loss circuit (one tagged DEM)."""
    tagged, num_events, observable_of = _tagged_envelope_circuit(circuit)
    if num_events != num_loss:
        raise AssertionError(f"walker found {num_events} loss events, the model {num_loss}")
    obs_det = _observable_detector(observable_of, obs_index)
    parsed = parse_errors(tagged.detector_error_model(**GAUGE_DEM_OPTIONS), obs_detector=obs_det)
    rows: list[Rows] = [([], [], []) for _ in range(num_loss)]
    for dets, obs, p, tag in zip(parsed.dets, parsed.obs, parsed.p, parsed.tags, strict=True):
        if not tag.startswith("L"):
            raise AssertionError(f"untagged mechanism {dets} in a Pauli-free envelope DEM")
        row = rows[int(tag[1:])]
        row[0].append(dets)
        row[1].append(obs)
        row[2].append(p)
    return rows


def _tagged_envelope_circuit(circuit: stim.Circuit) -> tuple[stim.Circuit, int, dict[int, int]]:
    """The Pauli-free circuit with every event's envelope insertions tagged ``L{e}``.

    Built as text (one parse instead of an ``append`` per insertion); coordinates and TICKs are
    dropped and observables become trailing detectors as in ``observables_as_detectors`` (returned
    map: detector id -> observable), which does not change the DEM. Per atom: [[event, last CX
    role], ...] of the events it carries; role 0 = none yet, 1 = control, 2 = target.
    """
    lines: list[str] = []
    atom: dict[int, list[list[int]]] = {}
    num_events = num_meas = num_dets = 0
    records: dict[int, set[int]] = {}  # observable -> absolute measurement ids (parity)

    def insert(q: int, e: int) -> None:
        lines.append(f"X_ERROR[L{e}](0.5) {q}\nZ_ERROR[L{e}](0.5) {q}")

    for op in flat_instructions(circuit):
        name, tag = op.name, op.tag
        targets = op.targets_copy()
        if tag == LOSS_TAG:
            for t in targets:
                atom.setdefault(t.value, []).append([num_events, 0])
                insert(t.value, num_events)
                num_events += 1
        elif name == "CX":
            for i in range(0, len(targets), 2):
                pair = targets[i].value, targets[i + 1].value
                for q, role in zip(pair, (1, 2), strict=True):
                    for state in atom.get(q, ()):
                        if state[1] != role:
                            insert(q, state[0])
                            state[1] = role
                lines.append(f"CX {pair[0]} {pair[1]}")
        elif name == "SWAP":
            if tag != SHUTTLING_SWAP_TAG:
                raise ValueError(f"the Pauli envelope does not support a plain SWAP: {op}")
            for i in range(0, len(targets), 2):
                a, b = targets[i].value, targets[i + 1].value
                lines.append(f"SWAP {a} {b}")
                carried_a, carried_b = atom.pop(a, None), atom.pop(b, None)
                if carried_b:
                    atom[a] = carried_b
                if carried_a:
                    atom[b] = carried_a
        elif name in GATES_1Q:
            for t in targets:
                lines.append(f"{name} {t.value}")
                for e, _ in atom.get(t.value, ()):
                    insert(t.value, e)
        elif name in RESETS:
            if tag == REFILL_TAG:
                for t in targets:
                    atom.pop(t.value, None)
            else:
                lines.append(_qubit_line(name, targets))
        elif name in MEASUREMENTS:
            for t in targets:
                for e, _ in atom.get(t.value, ()):
                    insert(t.value, e)
            lines.append(_qubit_line(name, targets))
            num_meas += len(targets)
            for t in targets:
                atom.pop(t.value, None)
        elif name == "DETECTOR":
            lines.append("DETECTOR " + " ".join(f"rec[{t.value}]" for t in targets))
            num_dets += 1
        elif name == "OBSERVABLE_INCLUDE":
            parity = records.setdefault(int(op.gate_args_copy()[0]), set())
            for t in targets:
                if not t.is_measurement_record_target:
                    raise ValueError(f"only measurement-record targets are supported in {op}")
                parity ^= {num_meas + t.value}
        elif name in ANNOTATIONS or name in NOOP_NOISE:
            continue
        elif name in PAULI_NOISE:
            raise ValueError(f"the Pauli envelope needs a Pauli-free circuit, got {op}")
        else:
            raise ValueError(f"the Pauli envelope does not support {op}")
    observable_of: dict[int, int] = {}
    for index in sorted(records):
        observable_of[num_dets + len(observable_of)] = index
        targets_text = " ".join(f"rec[{m - num_meas}]" for m in sorted(records[index]))
        lines.append(f"DETECTOR {targets_text}")
    return stim.Circuit("\n".join(lines)), num_events, observable_of


def _qubit_line(name: str, targets: list[stim.GateTarget]) -> str:
    parts: list[Any] = [name]
    for t in targets:
        if not t.is_qubit_target:
            raise ValueError(f"unsupported target {t} in {name}")
        parts.append(f"!{t.value}" if t.is_inverted_result_target else t.value)
    return " ".join(map(str, parts))
