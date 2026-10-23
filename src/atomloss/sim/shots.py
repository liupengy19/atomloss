"""Per-shot data of the parent: block assembly, ledger task records and the optional shot files
(``save_shots``: predictions and statuses, written by the parent once a block is complete;
``save_syndromes``: the sampled detection events and heralds, written by the worker that samples
the block first).

Tasks may split a block into pattern ranges in any way; the parent collects the failure bits and
statuses of every decoder per block and, once a block is complete, adds it to the statistics in one
piece. ``DecoderStats`` and ``PairStats`` are therefore independent of how tasks were sized.

Ledger task record (one per completed task; enough to rebuild the block on resume)::

    {"t": "task", "pt": [d, p_index], "p": p, "loop": k, "block": b, "lo": lo, "hi": hi,
     "worker": slot, "sample_s": s,
     "dec": {label: {"fz": <base64 zlib packed bits>, "st": [[pos, code], ...], "s": seconds}},
     "obs": <base64 packed rows [O, ceil(shots/8)]>}          # only with save_shots

Bits are packed little-endian in selection order (replica-major over the task's patterns). The
failure bits are stored zlib-compressed (``fz``; failures are rare, so this is several times
smaller) or raw (``fail``) when that is shorter; replay reads both. Statuses are a list of the
non-zero ``[pos, code]`` (``st``) or, when that is longer, the zlib-compressed uint8 array (``sz``,
e.g. when most shots are UNMATCHED). Seconds are rounded to microseconds.
"""

from __future__ import annotations

import base64
import itertools
import json
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from atomloss.results import DecoderStats, PairStats, pair_key
from atomloss.sim.tasks import TaskResult
from atomloss.util.atomic import atomic_open

if TYPE_CHECKING:
    from atomloss.loss.batch import ShotBatch

__all__ = [
    "BlockAssembly",
    "LabelData",
    "TaskData",
    "pack_bits",
    "pairs_of",
    "shots_file",
    "syndromes_file",
    "task_data_from_record",
    "task_data_from_result",
    "task_record",
    "unpack_bits",
    "write_block_shots",
    "write_block_syndromes",
]


def pack_bits(bits: np.ndarray) -> bytes:
    """bool [S] (or [R, S]: row by row) -> little-endian packed bytes."""
    return np.packbits(np.asarray(bits, dtype=np.bool_), axis=-1, bitorder="little").tobytes()


def unpack_bits(data: bytes, count: int, rows: int | None = None) -> np.ndarray:
    """Inverse of :func:`pack_bits`: bool [count] or bool [rows, count]."""
    raw = np.frombuffer(data, dtype=np.uint8)
    width = -(-count // 8)
    if rows is None:
        if raw.size != width:
            raise ValueError(f"expected {width} bytes for {count} bits, got {raw.size}")
        return np.unpackbits(raw, count=count, bitorder="little").astype(np.bool_)
    if raw.size != rows * width:
        raise ValueError(f"expected {rows * width} bytes for {rows}x{count} bits, got {raw.size}")
    return np.unpackbits(raw.reshape(rows, width), axis=1, count=count, bitorder="little").astype(
        np.bool_
    )


def pairs_of(labels: Sequence[str]) -> list[tuple[str, str]]:
    """Decoder pairs (a, b) with a before b, in config order."""
    return list(itertools.combinations(labels, 2))


@dataclass(slots=True)
class LabelData:
    fail: np.ndarray  # bool [shots] in selection order
    status: np.ndarray  # uint8 [shots]
    seconds: float


@dataclass(slots=True)
class TaskData:
    """A completed task, decoded (from a worker result or a ledger record)."""

    loop: int
    block: int
    lo: int
    hi: int
    decoders: dict[str, LabelData]
    obs: np.ndarray | None = None  # bool [O, shots]
    sample_seconds: float = 0.0


def task_data_from_result(
    result: TaskResult, loop: int, block: int, lo: int, hi: int, m: int, num_observables: int
) -> TaskData:
    shots = (hi - lo) * m
    decoders = {
        label: LabelData(
            unpack_bits(r.fail, shots), np.asarray(r.status, dtype=np.uint8), float(r.seconds)
        )
        for label, r in result.decoders.items()
    }
    obs = None if result.obs is None else unpack_bits(result.obs, shots, num_observables)
    return TaskData(loop, block, lo, hi, decoders, obs, float(result.sample_seconds))


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _encode_label(d: LabelData) -> dict[str, Any]:
    """``fz``/``fail`` and ``st``/``sz`` of one decoder's task data, whichever is shorter."""
    out: dict[str, Any] = {}
    packed = pack_bits(d.fail)
    squeezed = zlib.compress(packed, 6)
    if len(squeezed) < len(packed):
        out["fz"] = _b64(squeezed)
    else:
        out["fail"] = _b64(packed)
    nz = np.flatnonzero(d.status)
    pairs = [[int(i), int(d.status[i])] for i in nz]
    if len(nz) > 8:
        status = _b64(zlib.compress(np.ascontiguousarray(d.status, dtype=np.uint8).tobytes(), 6))
        if len(status) < len(json.dumps(pairs, separators=(",", ":"))):
            out["sz"] = status
            pairs = []
    if "sz" not in out:
        out["st"] = pairs
    out["s"] = round(d.seconds, 6)
    return out


def _inflate(text: str) -> bytes:
    try:
        return zlib.decompress(base64.b64decode(text, validate=True))
    except zlib.error as exc:
        raise ValueError(f"corrupt compressed data: {exc}") from None


def _decode_label(d: Mapping[str, Any], shots: int) -> LabelData:
    if "fz" in d:
        fail = unpack_bits(_inflate(d["fz"]), shots)
    else:
        fail = unpack_bits(base64.b64decode(d["fail"], validate=True), shots)
    if "sz" in d:
        status = np.frombuffer(_inflate(d["sz"]), dtype=np.uint8).copy()
        if status.shape != (shots,):
            raise ValueError(f"expected {shots} statuses, got {status.size}")
    else:
        status = np.zeros(shots, dtype=np.uint8)
        for pos, code in d["st"]:
            status[int(pos)] = int(code)
    return LabelData(fail, status, float(d["s"]))


def task_record(
    key: tuple[int, int], p: float, data: TaskData, *, worker: int | None = None
) -> dict[str, Any]:
    """Ledger record of a completed task (see the module docstring)."""
    dec = {label: _encode_label(d) for label, d in data.decoders.items()}
    record: dict[str, Any] = {
        "t": "task",
        "pt": [key[0], key[1]],
        "p": p,
        "loop": data.loop,
        "block": data.block,
        "lo": data.lo,
        "hi": data.hi,
        "sample_s": round(data.sample_seconds, 6),
        "dec": dec,
    }
    if worker is not None:
        record["worker"] = worker
    if data.obs is not None:
        record["obs"] = base64.b64encode(pack_bits(data.obs)).decode("ascii")
        record["obs_rows"] = int(data.obs.shape[0])
    return record


def task_data_from_record(record: Mapping[str, Any], m: int) -> TaskData:
    """Inverse of :func:`task_record` (compressed or raw failure bits).
    Raises ``ValueError`` (``KeyError``, ``TypeError``) on malformed records."""
    lo, hi = int(record["lo"]), int(record["hi"])
    if not 0 <= lo < hi:
        raise ValueError(f"invalid pattern range [{lo}, {hi})")
    shots = (hi - lo) * m
    decoders = {str(label): _decode_label(d, shots) for label, d in record["dec"].items()}
    obs = None
    if "obs" in record:
        obs = unpack_bits(base64.b64decode(record["obs"]), shots, int(record["obs_rows"]))
    return TaskData(
        int(record["loop"]),
        int(record["block"]),
        lo,
        hi,
        decoders,
        obs,
        float(record.get("sample_s", 0.0)),
    )


@dataclass(slots=True)
class BlockAssembly:
    """Failure bits and statuses of every decoder active in one block, filled range by range.

    Arrays are ``[m, n]`` (replica, pattern), so ``reshape(-1)`` is the ``ShotBatch`` shot order.
    They are allocated when a decoder's first range arrives (a loop's blocks exist from its start).
    """

    loop: int
    block: int
    start: int  # loop-wide index of the block's first pattern
    n: int
    m: int
    labels: tuple[str, ...]
    keep_obs: bool = False
    fail: dict[str, np.ndarray] = field(init=False)
    status: dict[str, np.ndarray] = field(init=False)
    filled: dict[str, np.ndarray] = field(init=False)
    missing: dict[str, int] = field(init=False)
    seconds: dict[str, float] = field(init=False)
    obs: np.ndarray | None = field(init=False, default=None)  # bool [O, m, n]
    obs_filled: np.ndarray | None = field(init=False, default=None)
    sample_seconds: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self.fail, self.status, self.filled = {}, {}, {}
        self.missing = dict.fromkeys(self.labels, self.n)
        self.seconds = dict.fromkeys(self.labels, 0.0)

    def _filled(self, label: str) -> np.ndarray:
        filled = self.filled.get(label)
        if filled is None:
            shape = (self.m, self.n)
            self.fail[label] = np.zeros(shape, dtype=np.bool_)
            self.status[label] = np.zeros(shape, dtype=np.uint8)
            filled = self.filled[label] = np.zeros(self.n, dtype=np.bool_)
        return filled

    @property
    def complete(self) -> bool:
        return not any(self.missing.values())

    def drop(self, label: str) -> None:
        """Forget a decoder (it failed): the block no longer waits for its ranges."""
        self.labels = tuple(lab for lab in self.labels if lab != label)
        for table in (self.fail, self.status, self.filled, self.missing, self.seconds):
            table.pop(label, None)

    def add(self, data: TaskData) -> list[str]:
        """Store a task's data; returns the labels whose range was new (duplicates are ignored).

        Raises ``ValueError`` for a label not active in this block, a range that partially
        overlaps stored data or arrays of the wrong size.
        """
        lo, hi = data.lo, data.hi
        if not 0 <= lo < hi <= self.n:
            raise ValueError(f"range [{lo}, {hi}) outside block {self.block} of {self.n} patterns")
        width = hi - lo
        added: list[str] = []
        for label, d in data.decoders.items():
            if label not in self.missing:
                raise ValueError(f"decoder {label!r} is not active in loop {self.loop}")
            filled = self._filled(label)
            done = filled[lo:hi]
            if done.all():
                continue
            if done.any():
                raise ValueError(f"range [{lo}, {hi}) of {label!r} overlaps stored data")
            if d.fail.shape != (width * self.m,) or d.status.shape != (width * self.m,):
                raise ValueError(f"{label!r}: expected {width * self.m} shots of data")
            self.fail[label][:, lo:hi] = d.fail.reshape(self.m, width)
            self.status[label][:, lo:hi] = d.status.reshape(self.m, width)
            filled[lo:hi] = True
            self.missing[label] -= width
            self.seconds[label] += d.seconds
            added.append(label)
        if added:
            self.sample_seconds += data.sample_seconds
        if data.obs is not None and self.keep_obs:
            rows = data.obs.shape[0]
            if self.obs is None or self.obs_filled is None:
                self.obs = np.zeros((rows, self.m, self.n), dtype=np.bool_)
                self.obs_filled = np.zeros(self.n, dtype=np.bool_)
            self.obs[:, :, lo:hi] = data.obs.reshape(rows, self.m, width)
            self.obs_filled[lo:hi] = True
        return added

    @property
    def has_obs(self) -> bool:
        return self.obs_filled is not None and bool(self.obs_filled.all())

    def accumulate(self, stats: Mapping[str, DecoderStats], pairs: Mapping[str, PairStats]) -> None:
        """Add the complete block to per-decoder and pair statistics (pairs of active labels)."""
        if not self.complete:
            raise ValueError(f"block {self.block} of loop {self.loop} is incomplete")
        for label in self.labels:
            fail = self.fail[label]
            stats[label].add_chunk(
                fail.sum(axis=0, dtype=np.int64),
                self.status[label].reshape(-1),
                self.seconds[label],
            )
        for a, b in pairs_of(self.labels):
            pairs[pair_key(a, b)].add_chunk(
                self.fail[a].reshape(-1), self.fail[b].reshape(-1), self.m
            )


def shots_file(directory: Path, d: int, p_index: int, loop: int, block: int) -> Path:
    return directory / f"d{d}_p{p_index}_l{loop}_b{block}.npz"


def syndromes_file(directory: Path, d: int, p_index: int, loop: int, block: int) -> Path:
    return directory / f"d{d}_p{p_index}_l{loop}_b{block}.syndromes.npz"


def write_block_syndromes(path: Path, batch: ShotBatch) -> None:
    """Write a sampled block's detection events, heralds and observables (atomic ``.npz``).

    Arrays as in ``ShotBatch`` (packed along shots, little-endian, replica-major): ``det`` uint8
    [D, ceil(S/8)], ``herald`` uint8 [M, ceil(S/8)], ``obs`` uint8 [O, ceil(S/8)], plus ``m`` and
    ``n_patterns``. The block's data depend only on its seed, so any worker may write the file.
    """
    arrays = {
        "det": batch.det,
        "herald": batch.herald,
        "obs": batch.obs,
        "m": np.int64(batch.m),
        "n_patterns": np.int64(batch.n_patterns),
    }
    with atomic_open(path, "wb") as f:
        np.savez(f, **arrays)


def write_block_shots(path: Path, block: BlockAssembly, obs_index: Mapping[str, int]) -> None:
    """Write a complete block's per-shot data (atomic ``.npz``).

    Arrays: ``obs`` uint8 [O, ceil(S/8)] (packed bits), ``pattern`` int64 [S] (loop-wide pattern
    index of each shot), ``m``, ``n_patterns`` and per decoder ``pred_<label>`` (packed bits),
    ``status_<label>`` uint8 [S] and ``obs_index_<label>``. Shots are replica-major.
    """
    if block.obs is None or not block.has_obs:
        raise ValueError("the block's observable bits are incomplete")
    obs = block.obs.reshape(block.obs.shape[0], -1)
    pattern = np.tile(np.arange(block.start, block.start + block.n, dtype=np.int64), block.m)
    arrays: dict[str, Any] = {
        "obs": np.packbits(obs, axis=1, bitorder="little"),
        "pattern": pattern,
        "m": np.int64(block.m),
        "n_patterns": np.int64(block.n),
    }
    for label in block.labels:
        k = obs_index[label]
        pred = block.fail[label].reshape(-1) ^ obs[k]
        arrays[f"pred_{label}"] = np.packbits(pred, bitorder="little")
        arrays[f"status_{label}"] = block.status[label].reshape(-1).copy()
        arrays[f"obs_index_{label}"] = np.int64(k)
    with atomic_open(path, "wb") as f:
        np.savez(f, **arrays)
