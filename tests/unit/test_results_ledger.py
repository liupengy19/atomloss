"""atomloss.results.ledger: append, replay with truncated tails, header checks."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest

from atomloss.results import (
    Ledger,
    LedgerError,
    LedgerLocked,
    LedgerMismatch,
    ledger as ledger_module,
    ledger_path,
    replay,
)


class Hashes(TypedDict):
    config_hash: str
    physics_hash: str


HASHES: Hashes = {"config_hash": "sha256:c1", "physics_hash": "sha256:p1"}


def chunk(i: int) -> dict[str, object]:
    return {"t": "chunk", "d": 5, "p": 0.0103, "loop": 0, "blocks": [i, i + 1], "patterns": 256}


def test_ledger_path() -> None:
    assert ledger_path("results/a/p0.5_l0.5.json") == Path("results/a/.p0.5_l0.5.ledger.jsonl")


def test_create_append_replay(tmp_path: Path) -> None:
    path = tmp_path / "sub" / ".r.ledger.jsonl"
    with Ledger.open(path, **HASHES) as led:
        assert led.records == []
        assert led.header == {"v": 1, "t": "header", **HASHES}
        led.append(chunk(0))
        led.append({"t": "loop_done", "d": 5, "p": 0.0103, "loop": 0, "n": np.int64(3)})
    assert led.closed
    recs = replay(path)
    assert recs[0] == {"v": 1, "t": "header", **HASHES}
    assert recs[1] == {"v": 1, **chunk(0)}
    assert recs[2] == {"v": 1, "t": "loop_done", "d": 5, "p": 0.0103, "loop": 0, "n": 3}
    lines = path.read_text().splitlines()
    assert lines[0] == '{"v":1,"t":"header","config_hash":"sha256:c1","physics_hash":"sha256:p1"}'
    with Ledger.open(path, **HASHES) as led:  # resume
        assert led.records == recs[1:]
        led.append({"t": "point_done", "d": 5, "p": 0.0103, "status": "done"})
    assert [r["t"] for r in replay(path)] == ["header", "chunk", "loop_done", "point_done"]


def test_append_fsyncs_each_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (calls.append(fd), real_fsync(fd))[1])
    with Ledger.open(tmp_path / "l.jsonl", **HASHES) as led:
        n0 = len(calls)
        led.append(chunk(0))
        led.append(chunk(1))
        assert len(calls) == n0 + 2


def test_replay_ignores_truncated_last_line(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
        led.append(chunk(1))
    full = path.read_bytes()
    path.write_bytes(full[:-7])  # crash in the middle of the last record
    assert replay(path) == replay_bytes(full)[:-1]
    with Ledger.open(path, **HASHES) as led:  # resume truncates the partial tail
        assert [r["blocks"] for r in led.records] == [[0, 1]]
        led.append(chunk(5))
    assert [r.get("blocks") for r in replay(path)] == [None, [0, 1], [5, 6]]
    assert path.read_bytes().endswith(b"\n")


def replay_bytes(data: bytes) -> list[dict[str, object]]:
    return [json.loads(line) for line in data.splitlines()]


@pytest.mark.parametrize("content", [b"", b'{"v":1,"t":"hea'])
def test_empty_or_partial_header_starts_fresh(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "l.jsonl"
    path.write_bytes(content)
    assert replay(path) == []
    with Ledger.open(path, **HASHES) as led:
        assert led.records == []
    assert replay(path) == [{"v": 1, "t": "header", **HASHES}]


def test_header_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
    old = path.read_bytes()
    with pytest.raises(LedgerMismatch, match="config_hash"):
        Ledger.open(path, config_hash="sha256:other", physics_hash="sha256:p1")
    with pytest.raises(LedgerMismatch, match="physics_hash"):
        Ledger.open(path, config_hash="sha256:c1", physics_hash="sha256:other")
    with pytest.raises(LedgerMismatch, match="rng_layout"):
        Ledger.open(path, **HASHES, rng_layout=2)
    assert path.read_bytes() == old  # untouched
    with Ledger.open(path, config_hash="sha256:new", physics_hash="sha256:p1", force=True) as led:
        assert led.records == []
    assert (tmp_path / "l.jsonl.bak").read_bytes() == old
    assert replay(path) == [
        {"v": 1, "t": "header", "config_hash": "sha256:new", "physics_hash": "sha256:p1"}
    ]


def test_extra_header_fields_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    Ledger.open(path, **HASHES, rng_layout=1).close()
    with Ledger.open(path, **HASHES, rng_layout=1) as led:
        assert led.header["rng_layout"] == 1
    # The comparison is symmetric: a field the ledger has but the run omits is a mismatch too.
    with pytest.raises(LedgerMismatch, match="rng_layout"):
        Ledger.open(path, **HASHES)


def test_corrupt_line_and_bad_header(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
    good = path.read_bytes()
    path.write_bytes(good + b"garbage\n" + good.splitlines(keepends=True)[1])
    with pytest.raises(LedgerError, match=r"l\.jsonl:3: invalid JSON"):
        replay(path)
    with pytest.raises(LedgerError):
        Ledger.open(path, **HASHES)
    Ledger.open(path, **HASHES, force=True).close()
    assert len(replay(path)) == 1
    path.write_bytes(b'{"v":1,"t":"chunk"}\n')
    with pytest.raises(LedgerError, match="not a header"):
        Ledger.open(path, **HASHES)
    path.write_bytes(b"[1, 2]\n")
    with pytest.raises(LedgerError, match="string 't'"):
        replay(path)


def test_resume_false_rotates(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
    old = path.read_bytes()
    with Ledger.open(path, **HASHES, resume=False) as led:
        assert led.records == []
    assert (tmp_path / "l.jsonl.bak").read_bytes() == old
    assert len(replay(path)) == 1


def test_append_validation(tmp_path: Path) -> None:
    led = Ledger.open(tmp_path / "l.jsonl", **HASHES)
    with pytest.raises(ValueError, match="string 't'"):
        led.append({"d": 3})
    with pytest.raises(ValueError, match="other than 'header'"):
        led.append({"t": "header"})
    with pytest.raises(ValueError):
        led.append({"t": "chunk", "x": float("nan")})
    led.close()
    with pytest.raises(ValueError, match="closed"):
        led.append(chunk(0))
    assert len(replay(tmp_path / "l.jsonl")) == 1


# ---------------------------------------------------------------------------------------------
# Concurrency and torn writes


def test_second_writer_is_locked_out(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
        for kwargs in ({}, {"force": True}, {"resume": False}):  # force never steals a live ledger
            with pytest.raises(LedgerLocked, match="in use"):
                Ledger.open(path, **HASHES, **kwargs)
        assert replay(path)[1:] == [{"v": 1, **chunk(0)}]  # readers need no lock
    with Ledger.open(path, **HASHES) as led:  # released on close
        assert len(led.records) == 1


def test_lock_is_held_across_processes(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    code = (
        "import sys\n"
        "from atomloss.results.ledger import Ledger, LedgerLocked\n"
        "try:\n"
        "    Ledger.open(sys.argv[1], config_hash='sha256:c1', physics_hash='sha256:p1')\n"
        "except LedgerLocked:\n"
        "    sys.exit(7)\n"
    )
    with Ledger.open(path, **HASHES):
        proc = subprocess.run([sys.executable, "-c", code, str(path)], check=False)
        assert proc.returncode == 7
    assert subprocess.run([sys.executable, "-c", code, str(path)], check=False).returncode == 0


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_drops_its_copy_and_keeps_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        pid = os.fork()
        if pid == 0:  # child: the inherited ledger is closed, the parent still holds the lock
            code = 0
            try:
                led.append(chunk(9))
                code = 1
            except ValueError:
                pass
            try:
                Ledger.open(path, **HASHES)
                code = 2
            except LedgerLocked:
                pass
            os._exit(code)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        led.append(chunk(1))  # the parent's descriptor is unaffected
        with pytest.raises(LedgerLocked):
            Ledger.open(path, **HASHES)
    assert [r.get("blocks") for r in replay(path)] == [None, [1, 2]]


def test_appends_go_to_the_end_of_the_file(tmp_path: Path) -> None:
    """O_APPEND: bytes added behind the ledger's back are never overwritten."""
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
        with path.open("ab") as other:
            other.write(b'{"v":1,"t":"note"}\n')
        led.append(chunk(1))
    assert [r["t"] for r in replay(path)] == ["header", "chunk", "note", "chunk"]


def test_failed_append_is_rolled_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "l.jsonl"
    real_write = os.write

    def torn_write(fd: int, data: bytes | memoryview) -> int:
        real_write(fd, bytes(data[: len(data) // 2]))
        raise OSError(28, "No space left on device")

    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
        good = path.read_bytes()
        monkeypatch.setattr(ledger_module.os, "write", torn_write)
        with pytest.raises(OSError, match="No space"):
            led.append(chunk(1))
        monkeypatch.setattr(ledger_module.os, "write", real_write)
        assert path.read_bytes() == good  # no partial line left behind
        led.append(chunk(2))
    assert [r.get("blocks") for r in replay(path)] == [None, [0, 1], [2, 3]]


def test_replay_rejects_non_standard_json(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    Ledger.open(path, **HASHES).close()
    with path.open("ab") as f:
        f.write(b'{"v":1,"t":"chunk","x":NaN}\n')
    with pytest.raises(LedgerError, match="NaN"):
        replay(path)


def test_rotation_keeps_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    with Ledger.open(path, **HASHES) as led:
        led.append(chunk(0))
    with Ledger.open(path, **HASHES, resume=False):
        with pytest.raises(LedgerLocked):
            Ledger.open(path, **HASHES)
        assert len(replay(path.with_name("l.jsonl.bak"))) == 2


def test_unsupported_locking_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_flock(fd: int, op: int) -> None:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(ledger_module.fcntl, "flock", no_flock)
    with (
        pytest.warns(ledger_module.LedgerWarning, match="locking is not supported"),
        Ledger.open(tmp_path / "l.jsonl", **HASHES) as led,
    ):
        led.append(chunk(0))
    assert len(replay(tmp_path / "l.jsonl")) == 2


def test_append_many_is_one_durable_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / ".r.ledger.jsonl"
    syncs: list[int] = []
    real_fsync = os.fsync
    with Ledger.open(path, **HASHES) as led:
        monkeypatch.setattr(
            ledger_module.os, "fsync", lambda fd: (syncs.append(fd), real_fsync(fd))
        )
        led.append_many([chunk(0), chunk(2), {"t": "loop_done", "loop": 0}])
        led.append_many([])
        assert len(syncs) == 1
        with pytest.raises(ValueError):
            led.append_many([chunk(4), {"t": "header"}])  # validated before anything is written
        monkeypatch.undo()
    recs = replay(path)
    assert [r["t"] for r in recs] == ["header", "chunk", "chunk", "loop_done"]
    assert recs[2] == {"v": 1, **chunk(2)}
