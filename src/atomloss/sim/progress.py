"""Progress of a running or interrupted run from its ledger (``atomloss status --ledger``).

The result file holds complete loops only; the ledger also has the tasks of each point's current
loop. :func:`ledger_progress` replays a ledger without locking it (a running engine keeps
appending; a torn last line is ignored) and reports, per point, the loop in progress with the
patterns and errors each decoder has decoded in it, the failures recorded, and whether a run
holds the ledger right now.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from atomloss.results.ledger import LedgerError, ledger_locked, replay
from atomloss.sim.shots import task_data_from_record

__all__ = ["LedgerProgress", "PointProgress", "ledger_progress"]


@dataclass(slots=True)
class PointProgress:
    """A point's current loop as recorded in the ledger."""

    d: int
    p_index: int
    loop: int = 0  # loops completed (= index of the loop in progress)
    tasks: int = 0  # tasks of the current loop
    patterns: dict[str, int] = field(default_factory=dict)  # per decoder, current loop
    errors: dict[str, int] = field(default_factory=dict)
    status: str | None = None  # point_done status
    error: str | None = None  # point_failed (cleared by point_retry)
    decoder_errors: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "d": self.d,
            "p_index": self.p_index,
            "loop": self.loop,
            "tasks": self.tasks,
            "patterns": dict(self.patterns),
            "errors": dict(self.errors),
            "status": self.status,
            "error": self.error,
            "decoder_errors": dict(self.decoder_errors),
        }


@dataclass(slots=True)
class LedgerProgress:
    path: Path
    locked: bool  # a run holds the ledger (is running)
    records: int
    header: dict[str, Any]
    points: dict[tuple[int, int], PointProgress]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "running": self.locked,
            "records": self.records,
            "config_hash": self.header.get("config_hash"),
            "points": [pt.to_dict() for pt in self.points.values()],
        }


def ledger_progress(path: str | os.PathLike[str], m: int) -> LedgerProgress:
    """Replay ``path`` (``m`` = shots per pattern of its config); raises ``LedgerError``."""
    path = Path(path)
    locked = ledger_locked(path)
    records = replay(path)
    if not records or records[0].get("t") != "header":
        raise LedgerError(f"{path}: no ledger header")
    points: dict[tuple[int, int], PointProgress] = {}

    def point(rec: Mapping[str, Any]) -> PointProgress:
        d, p_index = (int(v) for v in rec["pt"])
        pt = points.get((d, p_index))
        if pt is None:
            pt = points[(d, p_index)] = PointProgress(d, p_index)
        return pt

    for i, rec in enumerate(records[1:], start=2):
        t = rec.get("t")
        try:
            if t == "task":
                pt = point(rec)
                if int(rec["loop"]) != pt.loop:
                    continue
                data = task_data_from_record(rec, m)
                pt.tasks += 1
                for label, d in data.decoders.items():
                    pt.patterns[label] = pt.patterns.get(label, 0) + data.hi - data.lo
                    pt.errors[label] = pt.errors.get(label, 0) + int(np.count_nonzero(d.fail))
            elif t == "loop_done":
                pt = point(rec)
                pt.loop, pt.tasks, pt.patterns, pt.errors = pt.loop + 1, 0, {}, {}
            elif t == "point_done":
                point(rec).status = str(rec.get("status"))
            elif t == "point_failed":
                point(rec).error = str(rec.get("error", "failed"))
            elif t == "point_retry":
                point(rec).error = None
            elif t == "point_reset":
                pt = point(rec)
                points[(pt.d, pt.p_index)] = PointProgress(pt.d, pt.p_index)
            elif t == "decoder_failed":
                pt = point(rec)
                label = str(rec["label"])
                pt.decoder_errors[label] = str(rec.get("error", "failed"))
                pt.patterns.pop(label, None)
                pt.errors.pop(label, None)
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerError(f"{path}:{i}: malformed {t} record: {exc}") from None
    return LedgerProgress(path, locked, len(records), records[0], points)
