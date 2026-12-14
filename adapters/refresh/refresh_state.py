"""Versioned refresh state and a single writer in private local storage."""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO

STATE_VERSION = 1
MAX_STATE_BYTES = 1024 * 1024
STATE_NAME = "refresh_state.json"


class StateError(RuntimeError):
    """Refresh state is unavailable, invalid, or unsafe to update."""


class StateBusy(StateError):
    """Another refresh process holds the state lock."""


@dataclass(frozen=True)
class PendingJob:
    job_id: str
    fingerprint: str


@dataclass(frozen=True)
class ScopeState:
    root: str
    completed: str | None = None
    indexed_at: str | None = None
    pending: PendingJob | None = None


def _private(st: os.stat_result) -> bool:
    return os.name != "posix" or (st.st_uid == os.geteuid() and st.st_mode & 0o077 == 0)


def _open_file(path: Path, *, writer: bool = False) -> BinaryIO:
    flags = os.O_RDWR | os.O_CREAT if writer else os.O_RDONLY
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    try:
        before = path.lstat()
    except FileNotFoundError:
        if not writer:
            raise
    else:
        if not stat.S_ISREG(before.st_mode):
            raise StateError("Refresh state and lock must be regular files")
    stream = os.fdopen(os.open(path, flags, 0o600), "r+b" if writer else "rb")
    info = os.fstat(stream.fileno())
    if not stat.S_ISREG(info.st_mode) or not _private(info):
        stream.close()
        raise StateError("Refresh state and lock must be owner-only regular files")
    return stream


def _lock(stream: BinaryIO) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise StateBusy("Refresh state lock is held or unavailable") from exc


def _valid_string(value: Any, maximum: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= maximum and "\0" not in value


def _valid_digest(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _decode_entries(data: Any) -> dict[str, ScopeState]:
    if not isinstance(data, dict):
        raise StateError("Invalid refresh state entries")
    entries = {}
    for scope, row in data.items():
        if (not isinstance(scope, str) or not re.fullmatch(r"[0-9a-f]{12}", scope) or not isinstance(row, dict)
                or set(row) != {"root", "completed", "indexed_at", "pending"}):
            raise StateError("Invalid refresh state scope record")
        root, completed, indexed_at, pending = (row[key] for key in ("root", "completed", "indexed_at", "pending"))
        if not _valid_string(root, 8192) or (completed is not None and not _valid_digest(completed)):
            raise StateError("Invalid refresh state root or completed fingerprint")
        if indexed_at is not None and not _valid_string(indexed_at, 128):
            raise StateError("Invalid refresh state index timestamp")
        if pending is not None:
            if (not isinstance(pending, dict) or set(pending) != {"job_id", "fingerprint"}
                    or not _valid_string(pending["job_id"], 128) or not _valid_digest(pending["fingerprint"])):
                raise StateError("Invalid refresh state pending job")
            pending = PendingJob(**pending)
        entries[scope] = ScopeState(root, completed, indexed_at, pending)
    return entries


def _read(path: Path) -> dict[str, ScopeState]:
    try:
        with _open_file(path) as stream:
            raw = stream.read(MAX_STATE_BYTES + 1)
    except FileNotFoundError:
        return {}
    if len(raw) > MAX_STATE_BYTES:
        raise StateError("Refresh state exceeds the size limit")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise StateError("Refresh state is not valid UTF-8 JSON") from exc
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != STATE_VERSION:
        raise StateError("Unsupported refresh state version")
    return _decode_entries(data.get("repos"))


class _LockedState:
    def __init__(self, path: Path):
        self._path = path
        self._open = True
        self.entries = _read(path)

    def save(self) -> None:
        """Persist all records without changing the prior snapshot on pre-replace failure."""
        if not self._open:
            raise StateError("Refresh state is not locked")
        repos = {scope: asdict(entry) for scope, entry in self.entries.items()}
        _decode_entries(repos)
        data = json.dumps({"version": STATE_VERSION, "repos": repos}, sort_keys=True).encode("utf-8") + b"\n"
        if len(data) > MAX_STATE_BYTES:
            raise StateError("Refresh state exceeds the size limit")
        temporary = None
        try:
            with NamedTemporaryFile(dir=self._path.parent, prefix=".refresh-state-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self._path)
            if os.name == "posix":
                fd = os.open(self._path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        except OSError as exc:
            raise StateError("Could not durably save refresh state") from exc
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)


@contextmanager
def locked_state(private_dir: Path | str) -> Iterator[_LockedState]:
    """Load state under a nonblocking, process-scoped lock released on close."""
    directory = Path(private_dir).absolute()
    try:
        info = directory.lstat()
        reparse_point = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if not stat.S_ISDIR(info.st_mode) or reparse_point or not _private(info):
            raise StateError("Refresh state requires a private owner-only directory")
        lock = _open_file(directory / f"{STATE_NAME}.lock", writer=True)
    except OSError as exc:
        raise StateError("Could not open private refresh storage") from exc
    with lock:
        _lock(lock)
        try:
            state = _LockedState(directory / STATE_NAME)
        except OSError as exc:
            raise StateError("Could not read refresh state") from exc
        try:
            yield state
        finally:
            state._open = False
