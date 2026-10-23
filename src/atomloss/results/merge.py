"""Exact merge of result files of one config (``atomloss merge``).

Sufficient statistics add up (:meth:`DecoderStats.merge`, :meth:`PairStats.merge`), so a merge is
exact, but only for *disjoint* sample streams: merging a stream with itself double counts. Rules:

- Every input must have the same :func:`merge_key` (all hashed config fields except
  ``sampling.seed`` and ``[stopping]``) and the current sample layout (``rng_layout`` equal to
  ``RNG_LAYOUT``): the seed rules below hold only for that layout.
- A point present in one input only is copied: e.g. results of ``atomloss run --points`` subsets
  of one config, which share ``config_hash``.
- A point with data in several inputs needs pairwise different ``sampling.seed``. Block seeds are
  ``SeedSequence(seed, spawn_key=(SALT, d, p, loop, block))``: equal seeds give the same samples
  whatever else differs, different seeds independent streams.

The merged file takes the config of the first input. Its ``config_hash`` / ``physics_hash`` are
the inputs' when they all agree, else hashes of the sorted input hashes (it is then not the result
of any single config). Provenance lists every input under ``merged_from``. Point fields: loops and
seconds add up, ``loop_shots`` concatenate in input order, status and per-decoder status combine
(``running`` > ``failed`` > ``max_time`` > ``max_shots`` > ``done``), ``extra`` keeps the keys all
inputs agree on and every input's ``extra`` under ``merged_from``.
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, Final

from atomloss.results.provenance import collect as collect_provenance
from atomloss.results.schema import DecoderStats, PairStats, PointResult, ResultFile

__all__ = ["MergeError", "merge_key", "merge_results"]

_UNMERGED_SECTIONS: Final = ("meta", "runtime", "stopping")
_PRECEDENCE: Final = ("running", "failed", "max_time", "max_shots", "done")


class MergeError(ValueError):
    """The inputs cannot be merged (different configs or overlapping sample streams)."""


def merge_key(config: Mapping[str, Any]) -> str:
    """Hash of a normalized config dict without ``meta``, ``runtime``, ``stopping`` and
    ``sampling.seed``: results with equal keys measure the same thing."""
    from atomloss.config.hashing import digest

    data = {k: v for k, v in config.items() if k not in _UNMERGED_SECTIONS}
    sampling = dict(data.get("sampling", {}))
    sampling.pop("seed", None)
    data["sampling"] = sampling
    return digest(data)


def _combine(statuses: Sequence[str]) -> str:
    found = set(statuses)
    return next((s for s in _PRECEDENCE if s in found), "done")


def _has_data(pt: PointResult) -> bool:
    return bool(pt.loop_shots) or any(s.shots for s in pt.decoders.values())


def _seed(result: ResultFile) -> int:
    seed = result.config.get("sampling", {}).get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise MergeError("config has no integer sampling.seed")
    return seed


def _check_disjoint(entries: Sequence[tuple[str, ResultFile, PointResult]]) -> None:
    """Raise :class:`MergeError` unless the inputs' samples of one point are disjoint."""
    seen: dict[int, str] = {}
    for name, result, pt in entries:
        seed = _seed(result)
        if seed in seen:
            raise MergeError(
                f"{seen[seed]} and {name} both have point d={pt.d} p_index={pt.p_index} with "
                f"seed {seed}: identical samples (merging would double count)"
            )
        seen[seed] = name


def _merge_extra(extras: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    keys = set().union(*(e.keys() for e in extras))
    out: dict[str, Any] = {}
    for key in sorted(keys):
        values = [e.get(key) for e in extras]
        if key == "decoder_status":
            labels = sorted(set().union(*(v.keys() for v in values if isinstance(v, Mapping))))
            out[key] = {
                label: _combine([v[label] for v in values if isinstance(v, Mapping) and label in v])
                for label in labels
            }
        elif all(key in e for e in extras) and all(v == values[0] for v in values):
            out[key] = copy.deepcopy(values[0])
    out["merged_from"] = [copy.deepcopy(dict(e)) for e in extras]
    return out


def _merge_point(entries: Sequence[tuple[str, ResultFile, PointResult]]) -> PointResult:
    pts = [pt for _, _, pt in entries]
    first = pts[0]
    for name, _, pt in entries[1:]:
        if pt.rounds != first.rounds:
            raise MergeError(f"{name}: point d={pt.d} p_index={pt.p_index} has other rounds")
        if pt.circuit and first.circuit and pt.circuit != first.circuit:
            raise MergeError(f"{name}: point d={pt.d} p_index={pt.p_index} has another circuit")
        if pt.p != first.p:
            raise MergeError(f"{name}: point d={pt.d} p_index={pt.p_index} has another p")
    decoders: dict[str, DecoderStats] = {}
    paired: dict[str, PairStats] = {}
    seconds: dict[str, float] = {}
    for pt in pts:
        for label, stats in pt.decoders.items():
            try:
                old = decoders.get(label)
                decoders[label] = dataclasses.replace(stats) if old is None else old.merge(stats)
            except ValueError as exc:
                raise MergeError(f"point d={pt.d} p_index={pt.p_index}: {exc}") from None
        for key, pair in pt.paired.items():
            old_pair = paired.get(key)
            paired[key] = dataclasses.replace(pair) if old_pair is None else old_pair.merge(pair)
        for key, value in pt.seconds.items():
            seconds[key] = seconds.get(key, 0.0) + value
    return PointResult(
        d=first.d,
        p=first.p,
        p_index=first.p_index,
        rounds=first.rounds,
        status=_combine([pt.status for pt in pts]),
        circuit=dict(next((pt.circuit for pt in pts if pt.circuit), {})),
        loops=sum(pt.loops for pt in pts),
        loop_shots=[n for pt in pts for n in pt.loop_shots],
        seconds=seconds,
        decoders=decoders,
        paired=paired,
        extra=_merge_extra([pt.extra for pt in pts]),
    )


def merge_results(
    inputs: Sequence[tuple[str, ResultFile]], *, command: Sequence[str] | str | None = None
) -> ResultFile:
    """Merge ``(name, result)`` inputs (see the module docstring); raises :class:`MergeError`."""
    if len(inputs) < 2:
        raise MergeError("need at least two result files")
    names = [name for name, _ in inputs]
    results = [result for _, result in inputs]
    first = results[0]
    from atomloss.sim.seeds import RNG_LAYOUT  # numpy: imported only when merging

    for name, result in inputs:
        if result.rng_layout != RNG_LAYOUT:
            raise MergeError(
                f"{name}: rng_layout {result.rng_layout}: only results of the current sample "
                f"layout ({RNG_LAYOUT}) merge"
            )
    key = merge_key(first.config)
    for name, result in inputs[1:]:
        if merge_key(result.config) != key:
            raise MergeError(
                f"{name} and {names[0]} are results of different configs (they may differ only "
                "in meta, runtime, stopping and sampling.seed)"
            )
    order = [(pt.d, pt.p_index) for r in results for pt in r.points]
    order = list(dict.fromkeys(order))
    distances = list(first.config.get("sweep", {}).get("distances", []))
    rank = {d: i for i, d in enumerate(distances)}
    order.sort(key=lambda k: (rank.get(k[0], len(rank)), k[0], k[1]))
    points: list[PointResult] = []
    for pkey in order:
        entries = [
            (name, result, pt) for name, result in inputs if (pt := result.point(*pkey)) is not None
        ]
        with_data = [e for e in entries if _has_data(e[2])]
        if len(with_data) > 1:
            _check_disjoint(with_data)
        points.append(_merge_point(entries) if len(entries) > 1 else copy.deepcopy(entries[0][2]))
    hashes = sorted({r.config_hash for r in results})
    physics = sorted({r.physics_hash for r in results})
    from atomloss.config.hashing import digest

    prov = collect_provenance(command=command)
    if "config_path" in first.provenance:
        prov["config_path"] = copy.deepcopy(first.provenance["config_path"])
    prov["merged_from"] = [
        {
            "path": name,
            "config_hash": r.config_hash,
            "physics_hash": r.physics_hash,
            "seed": r.config.get("sampling", {}).get("seed"),
            "status": r.status,
            "provenance": copy.deepcopy(r.provenance),
        }
        for name, r in inputs
    ]
    merged = ResultFile(
        config=copy.deepcopy(first.config),
        config_hash=hashes[0] if len(hashes) == 1 else digest({"merged": hashes}),
        physics_hash=physics[0] if len(physics) == 1 else digest({"merged": physics}),
        rng_layout=first.rng_layout,
        provenance=prov,
        status=_combine([pt.status for pt in points]) if points else first.status,
        points=points,
    )
    try:
        merged.validate()
    except ValueError as exc:
        raise MergeError(f"merged result is inconsistent: {exc}") from None
    return merged
