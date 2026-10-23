"""Append-only JSONL ledger next to a result file, for crash-safe resume.

``.<stem>.ledger.jsonl`` holds one JSON object per line. The first record is the header
``{"v": 1, "t": "header", "config_hash": ..., "physics_hash": ...}``; later records are free-form
objects with a ``"t"`` field (``chunk``, ``loop_done``, ``point_done``, ...).

Crash safety and concurrency:

- Each record is one ``write`` on an ``O_APPEND`` descriptor followed by ``os.fsync``. A crash can
  only leave a partial last line, which :func:`replay` ignores and the next :meth:`Ledger.open`
  truncates. A failed append is rolled back to the last complete line.
- An open ledger holds an exclusive ``flock``: a second writer (e.g. a second ``atomloss run`` of the
  same config, which would double count chunks) gets :class:`LedgerLocked`. Readers
  (:func:`replay`) need no lock.
- Forked children close their inherited copy of the descriptor right after ``fork`` (this keeps the
  parent's lock and makes accidental writes from workers impossible).
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import os
import warnings
import weakref
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import TracebackType
from typing import Any, Final, Self

from atomloss.results.io import json_default, strict_json_loads
from atomloss.util.atomic import fsync_dir

__all__ = [
    "LEDGER_VERSION",
    "Ledger",
    "LedgerError",
    "LedgerLocked",
    "LedgerMismatch",
    "LedgerWarning",
    "ledger_locked",
    "ledger_path",
    "replay",
]

LEDGER_VERSION: Final = 1
_OPEN_ATTEMPTS: Final = 5
_NO_LOCKING: Final = frozenset({errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EINVAL})


class LedgerError(ValueError):
    """The ledger is malformed (a complete line that is not a JSON object with ``"t"``)."""


class LedgerMismatch(LedgerError):  # noqa: N818 (name fixed by the interface)
    """The ledger header belongs to a different config."""


class LedgerLocked(LedgerError):  # noqa: N818
    """Another open :class:`Ledger` (usually another process) is writing this ledger."""


class LedgerWarning(UserWarning):
    """The ledger could not be locked (the filesystem does not support ``flock``)."""


def ledger_path(result: str | os.PathLike[str]) -> Path:
    """Ledger sidecar of a result file: ``<dir>/.<stem>.ledger.jsonl``."""
    result = Path(result)
    return result.with_name(f".{result.stem}.ledger.jsonl")


def ledger_locked(path: str | os.PathLike[str]) -> bool:
    """Whether another :class:`Ledger` (a running run) holds ``path``'s exclusive lock; False
    for a missing file or where locking is not supported."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)  # also releases the shared lock
    return False


def replay(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """All complete records of a ledger (header included); a trailing partial line is ignored."""
    path = Path(path)
    return _parse(path, path.read_bytes())[0]


def _parse(path: Path, data: bytes) -> tuple[list[dict[str, Any]], int]:
    """(records, byte length of the complete lines)."""
    end = data.rfind(b"\n") + 1  # 0 when there is no complete line
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(data[:end].split(b"\n")[:-1], start=1):
        try:
            rec = strict_json_loads(line)
        except ValueError as exc:
            raise LedgerError(f"{path}:{lineno}: invalid JSON ({exc})") from None
        if not isinstance(rec, dict) or not isinstance(rec.get("t"), str):
            raise LedgerError(f"{path}:{lineno}: expected a JSON object with a string 't'")
        records.append(rec)
    return records, end


def _dumps(record: Mapping[str, Any]) -> bytes:
    text = json.dumps(record, separators=(",", ":"), allow_nan=False, default=json_default)
    return text.encode() + b"\n"


def _check_header(path: Path, old: Mapping[str, Any], header: Mapping[str, Any]) -> None:
    if old.get("t") != "header":
        raise LedgerError(f"{path}: first record is not a header")
    diff = sorted(k for k in old.keys() | header.keys() if old.get(k) != header.get(k))
    if diff:
        raise LedgerMismatch(
            f"{path}: header differs in {diff}: ledger has {[old.get(k) for k in diff]}, "
            f"current run {[header.get(k) for k in diff]}"
        )


def _open_locked(path: Path) -> int:
    """An ``O_APPEND`` descriptor of ``path`` holding an exclusive ``flock`` on it.

    Re-checks after locking that ``path`` still names the locked file (another writer may have
    rotated it to ``.bak`` meanwhile).
    """
    flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC
    for _ in range(_OPEN_ATTEMPTS):
        fd = os.open(path, flags, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            raise LedgerLocked(f"{path}: ledger is in use by another writer") from None
        except OSError as exc:
            if exc.errno not in _NO_LOCKING:
                os.close(fd)
                raise
            warnings.warn(
                f"{path}: file locking is not supported here ({exc.strerror}); "
                "make sure no other run writes this ledger",
                LedgerWarning,
                stacklevel=3,
            )
        except BaseException:
            os.close(fd)
            raise
        try:
            same = os.path.samestat(os.fstat(fd), os.stat(path))
        except FileNotFoundError:
            same = False
        if same:
            return fd
        os.close(fd)
    raise LedgerLocked(f"{path}: ledger keeps being replaced by another writer")


def _read_all(fd: int) -> bytes:
    size = os.fstat(fd).st_size
    chunks: list[bytes] = []
    offset = 0
    while offset < size:
        chunk = os.pread(fd, size - offset, offset)
        if not chunk:
            break
        chunks.append(chunk)
        offset += len(chunk)
    return b"".join(chunks)


# Ledgers open in this process; forked children close their copies (see module docstring).
_OPEN: weakref.WeakSet[Ledger] = weakref.WeakSet()


def _close_in_child() -> None:
    for ledger in list(_OPEN):
        ledger._detach()


os.register_at_fork(after_in_child=_close_in_child)


class Ledger:
    """An open ledger; create with :meth:`open`. Single writer, enforced with ``flock``."""

    path: Path
    header: dict[str, Any]
    records: list[dict[str, Any]]  # records after the header present when the ledger was opened

    def __init__(
        self, path: Path, header: dict[str, Any], records: list[dict[str, Any]], fd: int
    ) -> None:
        self.path = path
        self.header = header
        self.records = records
        self._fd: int | None = fd
        self._size = os.fstat(fd).st_size  # length of the complete lines
        _OPEN.add(self)

    @classmethod
    def open(
        cls,
        path: str | os.PathLike[str],
        *,
        config_hash: str,
        physics_hash: str,
        force: bool = False,
        resume: bool = True,
        **header_fields: Any,
    ) -> Ledger:
        """Open (resume) or create the ledger at ``path``.

        An existing ledger whose header differs from ``config_hash``, ``physics_hash`` or the
        ``header_fields`` (in either direction) raises :class:`LedgerMismatch`, a malformed one
        :class:`LedgerError`; with ``force=True`` it is renamed to ``<name>.bak`` (replacing an
        older backup) and a new ledger is started. ``resume=False`` always starts a new ledger,
        keeping a non-empty old one as ``.bak``. Raises :class:`LedgerLocked` if another writer
        has the ledger open.
        """
        path = Path(path)
        header: dict[str, Any] = {
            "v": LEDGER_VERSION,
            "t": "header",
            "config_hash": config_hash,
            "physics_hash": physics_hash,
            **header_fields,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = _open_locked(path)
        try:
            data = _read_all(fd)
            records: list[dict[str, Any]] = []
            end = 0
            rotate = bool(data) and not resume
            if resume and data:
                try:
                    records, end = _parse(path, data)
                    if records:
                        _check_header(path, records[0], header)
                except LedgerError:
                    if not force:
                        raise
                    rotate, records = True, []
            if records:  # resume
                if end < len(data):
                    os.ftruncate(fd, end)  # drop a partial last line
                return cls(path, records[0], records[1:], fd)
            if rotate:
                os.replace(path, path.with_name(path.name + ".bak"))
                new_fd = _open_locked(path)
                os.close(fd)
                fd = new_fd
            else:
                os.ftruncate(fd, 0)  # empty, or only a partial header line
            ledger = cls(path, header, [], fd)
        except BaseException:
            os.close(fd)
            raise
        ledger._write(header)
        fsync_dir(path.parent)
        return ledger

    def append(self, record: Mapping[str, Any]) -> None:
        """Durably append one record (must carry ``"t"``; ``"v"`` is added when missing)."""
        self._write(self._record(record))

    def append_many(self, records: Iterable[Mapping[str, Any]]) -> None:
        """Durably append several records with one ``write`` and one ``fsync``.

        A crash can leave any prefix of the records (plus a partial line that replay ignores).
        """
        lines = [_dumps(self._record(record)) for record in records]
        if lines:
            self._write_bytes(b"".join(lines))

    @staticmethod
    def _record(record: Mapping[str, Any]) -> dict[str, Any]:
        t = record.get("t")
        if not isinstance(t, str) or t == "header":
            raise ValueError(f"record needs a string 't' other than 'header', got {t!r}")
        return {"v": LEDGER_VERSION, **record}

    def _write(self, record: Mapping[str, Any]) -> None:
        self._write_bytes(_dumps(record))  # serialization errors leave the file untouched

    def _write_bytes(self, data: bytes) -> None:
        if self._fd is None:
            raise ValueError(f"ledger {self.path} is closed")
        fd = self._fd
        try:
            view = memoryview(data)
            while view:
                view = view[os.write(fd, view) :]
            os.fsync(fd)
        except BaseException:
            # Roll back a torn record so that later appends start on a fresh line.
            with contextlib.suppress(OSError):
                os.ftruncate(fd, self._size)
            raise
        self._size += len(data)

    def close(self) -> None:
        if self._fd is not None:
            fd, self._fd = self._fd, None
            _OPEN.discard(self)
            os.close(fd)

    def _detach(self) -> None:
        """Close this process's copy of the descriptor without unlocking (forked children)."""
        if self._fd is not None:
            fd, self._fd = self._fd, None
            with contextlib.suppress(OSError):
                os.close(fd)

    @property
    def closed(self) -> bool:
        return self._fd is None

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
