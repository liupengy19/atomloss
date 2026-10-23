"""PrepCache: content-addressed on-disk store for expensive decoder precomputations.

Layout: ``<root>/prep/<kind>/<key[:2]>/<key>.npz`` with ``root`` = ``$ATOMLOSS_CACHE_DIR`` or
``$XDG_CACHE_HOME/atomloss`` (default ``~/.cache/atomloss``). ``key`` = sha256 of the canonical JSON
``{"schema", "kind", "params", "circuit_sha256"}``, where ``circuit_sha256`` hashes the full-
precision circuit text (``atomloss.circuits.bundle.exact_text``), so a different error model
always gives a different key. ``params`` must be JSON-safe and hold every setting the product
depends on, including a per-kind version number.

Files are plain ``np.savez`` archives (loaded with ``allow_pickle=False``) carrying their schema,
kind and key; anything unreadable or inconsistent is rebuilt with a warning. Writes go to a
temporary file followed by ``os.replace``; ``get_or_build`` holds an exclusive ``fcntl.flock`` on
``<key>.lock`` while building, so concurrent processes build a product once and never see a
partial file. A cache that cannot be locked or written (read-only, full disk) never fails a build:
the product is returned uncached with a warning.

Maintenance (``atomloss cache``): ``scan`` lists the files under ``prep/`` without following
symlinks (symlinks and special files are reported and never touched), a successful load records
its time as the file's access time, and ``gc`` / ``clear`` remove products under a non-blocking
``flock`` of their lock file, skipping products that a process is building right now. Temporary
files and lock files without a product are removed only when older than ``TEMP_GRACE``.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import hashlib
import json
import os
import re
import stat
import time
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from atomloss.util.atomic import atomic_open

__all__ = [
    "CACHE_ENV",
    "CACHE_SCHEMA",
    "TEMP_GRACE",
    "CacheFile",
    "CacheScan",
    "PrepCache",
    "RemovalReport",
    "cache_root",
]

CACHE_SCHEMA = 1  # layout of the cache files themselves; products version their own params
CACHE_ENV = "ATOMLOSS_CACHE_DIR"
TEMP_GRACE = 3600.0  # [s] temp files and orphan lock files younger than this are never removed
_META = ("__schema__", "__kind__", "__key__")
_KIND = re.compile(r"[a-z0-9_]+")
_KEY = r"[0-9a-f]{64}"
_ENTRY = re.compile(rf"({_KEY})\.npz")
_LOCK = re.compile(rf"({_KEY})\.lock")
_TEMP = re.compile(rf"\.({_KEY})\.npz\..+\.tmp")  # util.atomic.atomic_open's temp names

type FileRole = Literal["entry", "lock", "temp", "other"]


def cache_root() -> Path:
    """``$ATOMLOSS_CACHE_DIR``, else ``$XDG_CACHE_HOME/atomloss``, else ``~/.cache/atomloss``."""
    override = os.environ.get(CACHE_ENV)
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(base).expanduser() / "atomloss"


@dataclass(frozen=True, slots=True)
class CacheFile:
    """A regular file in a shard directory ``prep/<kind>/<shard>/`` (see ``PrepCache.scan``)."""

    kind: str
    shard: str
    name: str
    role: FileRole  # entry <key>.npz, lock <key>.lock, temp .<key>.npz.*.tmp, other: anything else
    key: str  # "" for role "other"
    size: int  # bytes
    mtime: float  # [s since the epoch]
    atime: float
    path: Path

    @property
    def last_used(self) -> float:
        """Products: the later of the last load (recorded as access time) and the write; other
        files: the last modification."""
        return max(self.atime, self.mtime) if self.role == "entry" else self.mtime


@dataclass(frozen=True, slots=True)
class CacheScan:
    """Files under ``directory`` (``<root>/prep``), sorted by kind, shard and name."""

    directory: Path
    files: tuple[CacheFile, ...]
    skipped: tuple[Path, ...]  # symlinks, special files and foreign directories: never touched

    def of_role(self, role: FileRole) -> tuple[CacheFile, ...]:
        return tuple(f for f in self.files if f.role == role)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted({f.kind for f in self.files}))


@dataclass(slots=True)
class RemovalReport:
    """Outcome of ``PrepCache.gc``: files removed (or, with ``dry_run``, that would be), products
    kept because a process holds their lock, and files whose removal failed."""

    dry_run: bool
    removed: list[CacheFile] = field(default_factory=list)
    busy: list[CacheFile] = field(default_factory=list)
    failed: list[tuple[CacheFile, str]] = field(default_factory=list)

    def count(self, role: FileRole) -> int:
        return sum(f.role == role for f in self.removed)

    def size(self, role: FileRole | None = None) -> int:
        return sum(f.size for f in self.removed if role is None or f.role == role)


class PrepCache:
    """Content-addressed npz store (see the module docstring)."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(root).expanduser() if root is not None else cache_root()
        self.directory = self.root / "prep"

    def __repr__(self) -> str:
        return f"PrepCache({str(self.root)!r})"

    @staticmethod
    def key(kind: str, params: Mapping[str, Any], circuit_text: str) -> str:
        """sha256 hex key of a product of ``kind`` with ``params`` for a circuit's exact text."""
        _check_kind(kind)
        payload = {
            "schema": CACHE_SCHEMA,
            "kind": kind,
            "params": dict(params),
            "circuit_sha256": hashlib.sha256(circuit_text.encode()).hexdigest(),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def path(self, kind: str, key: str) -> Path:
        _check_kind(kind)
        return self.directory / kind / key[:2] / f"{key}.npz"

    def load(self, kind: str, key: str) -> dict[str, np.ndarray] | None:
        """The stored arrays, or None when missing or unusable (the latter with a warning)."""
        arrays, problem = self._read(kind, key)
        if problem is not None:
            warnings.warn(problem, RuntimeWarning, stacklevel=2)
        return arrays

    def save(self, kind: str, key: str, arrays: Mapping[str, np.ndarray]) -> Path:
        """Store ``arrays`` atomically (names must not start with ``__``; no object arrays)."""
        payload: dict[str, Any] = {}
        for name, value in arrays.items():
            if name.startswith("__"):
                raise ValueError(f"array name {name!r} is reserved")
            array = np.asarray(value)
            if array.dtype.hasobject:
                raise TypeError(f"array {name!r} has dtype object, which would need pickle")
            payload[name] = array
        path = self.path(kind, key)
        with atomic_open(path, "wb") as f:
            np.savez(
                f,
                __schema__=np.int64(CACHE_SCHEMA),
                __kind__=np.str_(kind),
                __key__=np.str_(key),
                **payload,
            )
        return path

    def get_or_build(
        self,
        kind: str,
        params: Mapping[str, Any],
        circuit_text: str,
        build: Callable[[], Mapping[str, np.ndarray]],
    ) -> dict[str, np.ndarray]:
        """Load the product, or build and store it once (other processes wait for the lock).

        The cache never fails a build: if it cannot be locked or written (read-only or full
        disk), the product is built and returned uncached, with a warning.
        """
        key = self.key(kind, params, circuit_text)
        arrays, _ = self._read(kind, key)
        if arrays is not None:
            return arrays
        path = self.path(kind, key)
        with contextlib.ExitStack() as stack:
            try:
                stack.enter_context(self._locked(path))
            except OSError as exc:
                warnings.warn(f"cannot lock {path} ({exc}); not cached", RuntimeWarning, 2)
                return {name: np.asarray(value) for name, value in build().items()}
            arrays, problem = self._read(kind, key)
            if arrays is not None:
                return arrays
            if problem is not None:
                warnings.warn(f"{problem}; rebuilding", RuntimeWarning, stacklevel=2)
            built = {name: np.asarray(value) for name, value in build().items()}
            try:
                self.save(kind, key, built)
            except OSError as exc:
                warnings.warn(f"cannot write {path} ({exc}); not cached", RuntimeWarning, 2)
        return built

    def entries(self, kind: str | None = None) -> list[Path]:
        """Stored product files (of one kind, or all)."""
        return [f.path for f in self.scan(kind).of_role("entry")]

    def clear(self, kind: str | None = None) -> int:
        """Delete stored products (of one kind, or all) that no process is building; returns the
        number of products removed (see ``gc``)."""
        return self.gc(None, kind).count("entry")

    def scan(self, kind: str | None = None) -> CacheScan:
        """Files of every kind directory (or of ``kind``), without following symlinks."""
        if kind is not None:
            _check_kind(kind)
        files: list[CacheFile] = []
        skipped: list[Path] = []
        for kind_dir in _subdirs(self.directory, skipped):
            if kind is not None and kind_dir.name != kind:
                continue
            if not _KIND.fullmatch(kind_dir.name):
                skipped.append(kind_dir)
                continue
            for shard in _subdirs(kind_dir, skipped):
                for entry in _listing(shard):
                    if not entry.is_file(follow_symlinks=False):
                        skipped.append(Path(entry.path))
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    role, key = _classify(entry.name)
                    files.append(
                        CacheFile(
                            kind=kind_dir.name,
                            shard=shard.name,
                            name=entry.name,
                            role=role,
                            key=key,
                            size=st.st_size,
                            mtime=st.st_mtime,
                            atime=st.st_atime,
                            path=Path(entry.path),
                        )
                    )
        return CacheScan(self.directory, tuple(files), tuple(skipped))

    def gc(
        self,
        older_than: float | None = None,
        kind: str | None = None,
        *,
        dry_run: bool = False,
        now: float | None = None,
    ) -> RemovalReport:
        """Remove products last used more than ``older_than`` seconds ago (None: every product)
        together with their lock files, and temporary files and orphan lock files older than
        ``TEMP_GRACE``.

        A product is removed under a non-blocking ``flock`` of its lock file, so one that is being
        built (or whose builder waits) is kept and reported busy. Directories are opened without
        following symlinks, and only regular files are unlinked. ``dry_run`` changes nothing.
        """
        now = time.time() if now is None else now
        scan = self.scan(kind)
        products = {(f.kind, f.key) for f in scan.of_role("entry")}
        locks = {(f.kind, f.key): f for f in scan.of_role("lock")}
        stale: dict[tuple[str, str], list[CacheFile]] = {}
        for f in scan.files:
            if f.role == "entry":
                old = older_than is None or f.last_used <= now - older_than
            elif f.role == "temp":
                old = f.mtime <= now - TEMP_GRACE
            elif f.role == "lock":
                old = (f.kind, f.key) not in products and f.mtime <= now - TEMP_GRACE
            else:
                old = False
            if old:
                stale.setdefault((f.kind, f.shard), []).append(f)
        report = RemovalReport(dry_run)
        for (kind_name, shard), group in stale.items():
            try:
                fd = _open_shard(self.directory, kind_name, shard)
            except OSError as exc:
                report.failed += [(f, f"cannot open {shard}/: {exc.strerror}") for f in group]
                continue
            try:
                for f in group:
                    lock = locks.get((f.kind, f.key)) if f.role == "entry" else None
                    _remove(fd, f, lock, report)
            finally:
                os.close(fd)
        return report

    def _read(self, kind: str, key: str) -> tuple[dict[str, np.ndarray] | None, str | None]:
        path = self.path(kind, key)
        try:
            # Open the file ourselves: np.load leaks its own handle when the zip is damaged.
            with open(path, "rb") as fh, np.load(fh, allow_pickle=False) as data:
                arrays = {name: data[name] for name in data.files}
        except FileNotFoundError:
            return None, None
        except Exception as exc:  # any damage (numpy also raises e.g. tokenize.TokenError)
            return None, f"unreadable prep cache file {path} ({type(exc).__name__}: {exc})"
        meta = [arrays.pop(name, None) for name in _META]
        expected = (CACHE_SCHEMA, kind, key)
        if (
            any(m is None or m.shape != () for m in meta)
            or tuple(m.item() for m in meta if m is not None) != expected
        ):
            return None, f"prep cache file {path} has an unexpected schema, kind or key"
        with contextlib.suppress(OSError):  # record the use for gc (mounts may be noatime)
            os.utime(path, ns=(time.time_ns(), os.stat(path).st_mtime_ns))
        return arrays, None

    @staticmethod
    @contextlib.contextmanager
    def _locked(path: Path) -> Iterator[None]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path.with_suffix(".lock"), "a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _check_kind(kind: str) -> None:
    if not _KIND.fullmatch(kind):
        raise ValueError(f"cache kind must match [a-z0-9_]+, got {kind!r}")


_ROLES: tuple[tuple[FileRole, re.Pattern[str]], ...] = (
    ("entry", _ENTRY),
    ("lock", _LOCK),
    ("temp", _TEMP),
)


def _classify(name: str) -> tuple[FileRole, str]:
    for role, pattern in _ROLES:
        match = pattern.fullmatch(name)
        if match:
            return role, match.group(1)
    return "other", ""


def _listing(directory: Path) -> list[os.DirEntry[str]]:
    try:
        with os.scandir(directory) as it:
            return sorted(it, key=lambda e: e.name)
    except (FileNotFoundError, NotADirectoryError):
        return []


def _subdirs(directory: Path, skipped: list[Path]) -> Iterator[Path]:
    """Real subdirectories of ``directory``; anything else goes to ``skipped``."""
    for entry in _listing(directory):
        if entry.is_dir(follow_symlinks=False):
            yield Path(entry.path)
        else:
            skipped.append(Path(entry.path))


_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_shard(directory: Path, kind: str, shard: str) -> int:
    """fd of ``directory/kind/shard``, opening ``kind`` and ``shard`` without following symlinks
    (so a directory swapped for a symlink after the scan is never entered)."""
    base = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        kind_fd = os.open(kind, _DIR_FLAGS, dir_fd=base)
    finally:
        os.close(base)
    try:
        return os.open(shard, _DIR_FLAGS, dir_fd=kind_fd)
    finally:
        os.close(kind_fd)


def _is_regular(name: str, dir_fd: int) -> bool:
    try:
        return stat.S_ISREG(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
    except FileNotFoundError:
        return False


@contextlib.contextmanager
def _try_lock(dir_fd: int, key: str, *, create: bool) -> Iterator[tuple[bool, bool]]:
    """Non-blocking exclusive flock of ``<key>.lock``: yields (acquired, created). Without
    ``create`` a missing lock file counts as acquired (nobody is building)."""
    name = f"{key}.lock"
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    created = False
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except FileNotFoundError:
        if not create:
            yield True, False
            return
        fd = os.open(name, flags | os.O_CREAT | os.O_EXCL, 0o666, dir_fd=dir_fd)
        created = True
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                raise
            yield False, created
            return
        try:
            yield True, created
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _remove(dir_fd: int, f: CacheFile, lock: CacheFile | None, report: RemovalReport) -> None:
    """Remove ``f`` (and, for a product, its ``lock`` file) while holding the key's lock."""
    targets: Iterable[CacheFile] = [f] if lock is None else [f, lock]
    try:
        if f.role == "other":
            raise ValueError("refusing to remove an unrecognised file")
        with _try_lock(dir_fd, f.key, create=not report.dry_run) as (acquired, created):
            if not acquired:
                report.busy.append(f)
                return
            if report.dry_run:
                report.removed += targets
                return
            for t in targets:
                if _is_regular(t.name, dir_fd):
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(t.name, dir_fd=dir_fd)
                    report.removed.append(t)
            if created and f.role != "lock" and lock is None:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(f"{f.key}.lock", dir_fd=dir_fd)
    except (OSError, ValueError) as exc:
        reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        report.failed.append((f, reason))
