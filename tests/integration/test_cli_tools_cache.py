"""``atomloss cache`` and the PrepCache maintenance helpers (scan, gc, clear)."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import os
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from atomloss.cli import cache as cache_cli, main
from atomloss.decoders.cache import CACHE_ENV, TEMP_GRACE, PrepCache

DAY = 86400.0


def key(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def age(path: Path, seconds: float) -> None:
    t = time.time() - seconds
    os.utime(path, (t, t), follow_symlinks=False)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PrepCache:
    monkeypatch.setenv(CACHE_ENV, str(tmp_path / "cache"))
    return PrepCache()


def put(cache: PrepCache, kind: str, name: str, days: float, *, lock: bool = True) -> Path:
    path = cache.save(kind, key(name), {"a": np.arange(100)})
    age(path, days * DAY)
    if lock:
        lock_path = path.with_suffix(".lock")
        lock_path.touch()
        age(lock_path, days * DAY)
    return path


@pytest.fixture
def filled(cache: PrepCache) -> dict[str, Path]:
    return {
        "old": put(cache, "event_rows", "old", 40),
        "new": put(cache, "event_rows", "new", 1),
        "other_kind": put(cache, "other_dem", "x", 40, lock=False),
    }


def cli(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    code = main(["cache", *argv])
    out, err = capsys.readouterr()
    return code, out + err


@contextlib.contextmanager
def held(lock_path: Path) -> Iterator[None]:
    """Hold the builder lock of an entry (another open file description, as another process)."""
    with open(lock_path, "a") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        yield


def test_parse_age() -> None:
    assert cache_cli.parse_age("30d") == 30 * DAY
    assert cache_cli.parse_age("12h") == 12 * 3600
    assert cache_cli.parse_age("90m") == 5400
    assert cache_cli.parse_age("45s") == 45
    assert cache_cli.parse_age("2w") == 14 * DAY
    assert cache_cli.parse_age("1.5") == 1.5 * DAY
    assert cache_cli.parse_age("0") == 0
    for bad in ("", "d", "3y", "-1d", "1 day"):
        with pytest.raises(argparse.ArgumentTypeError):
            cache_cli.parse_age(bad)


def test_ls(capsys: pytest.CaptureFixture[str], cache: PrepCache, filled: dict[str, Path]) -> None:
    code, out = cli(capsys, "ls")
    assert code == 0
    assert str(cache.directory) in out
    lines = {line.split()[0]: line for line in out.splitlines()[2:]}
    assert lines["event_rows"].split()[1] == "2" and "2 lock" in lines["event_rows"]
    assert lines["other_dem"].split()[1] == "1"
    assert lines["total"].split()[1] == "3"
    code, out = cli(capsys, "ls", "--kind", "other_dem", "--long")
    assert code == 0 and "event_rows" not in out and str(filled["other_kind"]) in out
    empty = cache.root.parent / "empty"
    code, out = cli(capsys, "--root", str(empty), "ls")
    assert code == 0 and "(empty)" in out
    assert cli(capsys, "ls", "--kind", "Bad-Kind")[0] == 3


def test_scan_roles(cache: PrepCache, filled: dict[str, Path]) -> None:
    shard = filled["new"].parent
    (shard / f".{key('new')}.npz.abc123.tmp").write_bytes(b"partial")
    (shard / "notes.txt").write_text("keep me")
    scan = cache.scan()
    roles = sorted((f.kind, f.role) for f in scan.files)
    assert roles == [
        ("event_rows", "entry"),
        ("event_rows", "entry"),
        ("event_rows", "lock"),
        ("event_rows", "lock"),
        ("event_rows", "other"),
        ("event_rows", "temp"),
        ("other_dem", "entry"),
    ]
    assert scan.kinds == ("event_rows", "other_dem") and not scan.skipped
    assert (
        cache.entries() == sorted(filled.values()) == sorted(f.path for f in scan.of_role("entry"))
    )
    assert cache.entries("other_dem") == [filled["other_kind"]]


def test_gc_removes_unused_entries(
    capsys: pytest.CaptureFixture[str], cache: PrepCache, filled: dict[str, Path]
) -> None:
    code, out = cli(capsys, "gc", "--dry-run", "-v")
    assert code == 0 and "would remove 2 entries" in out and "1 lock files" in out
    assert all(p.exists() for p in filled.values())
    code, out = cli(capsys, "gc")
    assert code == 0 and "removed 2 entries" in out
    assert not filled["old"].exists() and not filled["old"].with_suffix(".lock").exists()
    assert not filled["other_kind"].exists()
    assert filled["new"].exists() and filled["new"].with_suffix(".lock").exists()
    code, out = cli(capsys, "gc", "--older-than", "12h")
    assert code == 0 and "removed 1 entries" in out and not filled["new"].exists()


def test_gc_kind_and_clear(
    capsys: pytest.CaptureFixture[str], cache: PrepCache, filled: dict[str, Path]
) -> None:
    code, out = cli(capsys, "gc", "--kind", "other_dem", "--older-than", "0")
    assert code == 0 and "removed 1 entries" in out
    assert filled["old"].exists() and not filled["other_kind"].exists()
    code, out = cli(capsys, "clear", "--dry-run")
    assert code == 0 and "would remove 2 entries" in out and filled["old"].exists()
    code, out = cli(capsys, "clear")
    assert code == 0 and "removed 2 entries" in out
    assert cache.entries() == [] and not list(cache.directory.rglob("*.lock"))
    assert cache.clear() == 0


def test_loading_counts_as_use(cache: PrepCache, filled: dict[str, Path]) -> None:
    assert cache.load("event_rows", key("old")) is not None
    report = cache.gc(30 * DAY)
    assert {f.path for f in report.removed} == {filled["other_kind"]}
    assert filled["old"].exists()


def test_busy_entries_are_kept(
    capsys: pytest.CaptureFixture[str], cache: PrepCache, filled: dict[str, Path]
) -> None:
    with held(filled["old"].with_suffix(".lock")):
        code, out = cli(capsys, "clear")
        assert code == 0 and "kept 1 entries in use" in out and "removed 2 entries" in out
        assert filled["old"].exists()
        report = cache.gc(None, dry_run=True)
        assert [f.path for f in report.busy] == [filled["old"]] and not report.removed
    assert cache.clear() == 1 and not filled["old"].exists()


def test_leftovers_of_interrupted_builds(cache: PrepCache, filled: dict[str, Path]) -> None:
    shard = filled["new"].parent
    old_temp = shard / f".{key('new')}.npz.aaaaaa.tmp"
    new_temp = shard / f".{key('new')}.npz.bbbbbb.tmp"
    orphan_shard = cache.directory / "event_rows" / key("gone")[:2]
    orphan_shard.mkdir(parents=True, exist_ok=True)
    old_orphan = orphan_shard / f"{key('gone')}.lock"
    new_orphan = orphan_shard / f"{key('fresh')}.lock"
    other = shard / "README"
    for path in (old_temp, new_temp, old_orphan, new_orphan, other):
        path.write_bytes(b"x")
    for path in (old_temp, old_orphan, other):
        age(path, 2 * TEMP_GRACE)
    report = cache.gc(30 * DAY, "event_rows")
    removed = {f.path for f in report.removed}
    assert removed == {filled["old"], filled["old"].with_suffix(".lock"), old_temp, old_orphan}
    assert new_temp.exists() and new_orphan.exists() and other.exists()
    assert report.count("temp") == 1 and report.count("lock") == 2 and report.count("entry") == 1
    # A temp file whose build is still running (lock held) is kept, however old.
    age(new_temp, 2 * TEMP_GRACE)
    with held(filled["new"].with_suffix(".lock")):
        report = cache.gc(30 * DAY)
        assert [f.path for f in report.busy] == [new_temp] and new_temp.exists()
    assert cache.clear() == 1 and other.exists() and not new_temp.exists()


def test_symlinks_are_never_followed(
    capsys: pytest.CaptureFixture[str], cache: PrepCache, tmp_path: Path
) -> None:
    outside = PrepCache(tmp_path / "outside")
    victims = [put(outside, "event_rows", f"v{i}", 40) for i in range(3)]
    inside = put(cache, "event_rows", "inside", 40)
    shard = inside.parent
    (cache.directory / "linked_kind").symlink_to(victims[0].parent.parent)  # kind dir
    (shard.parent / "zz").symlink_to(victims[1].parent)  # shard dir
    (shard / f"{key('link')}.npz").symlink_to(victims[2])  # entry file
    scan = cache.scan()
    assert [f.path for f in scan.of_role("entry")] == [inside]
    assert len(scan.skipped) == 3
    code, out = cli(capsys, "ls")
    assert code == 0 and "skipped (symlinks or foreign files, never touched): 3" in out
    code, out = cli(capsys, "clear")
    assert code == 0 and "removed 1 entries" in out
    assert not inside.exists()
    assert all(v.exists() and v.with_suffix(".lock").exists() for v in victims)
    assert (shard / f"{key('link')}.npz").is_symlink()


@pytest.mark.parametrize("level", ["shard", "kind"])
def test_swapped_directory_is_not_entered(
    cache: PrepCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    """A directory replaced by a symlink between the scan and the removal is not entered."""
    outside = PrepCache(tmp_path / "outside")
    victim = put(outside, "event_rows", "victim", 40)
    entry = put(cache, "event_rows", "victim", 40)  # same key: same file names in both trees
    scan = cache.scan()
    assert [f.path for f in scan.of_role("entry")] == [entry]
    swapped = entry.parent if level == "shard" else entry.parent.parent
    target = victim.parent if level == "shard" else victim.parent.parent
    for f in entry.parent.iterdir():
        f.unlink()
    entry.parent.rmdir()
    if level == "kind":
        swapped.rmdir()
    swapped.symlink_to(target)
    monkeypatch.setattr(cache, "scan", lambda kind=None: scan)  # the stale scan
    report = cache.gc(None)
    assert not report.removed and len(report.failed) == 1
    assert victim.exists() and victim.with_suffix(".lock").exists()
