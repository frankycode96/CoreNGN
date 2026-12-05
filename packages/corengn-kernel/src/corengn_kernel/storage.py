"""SQLite WAL connection pooling, mount guard, vector math, and RRF fusion.

Zero domain imports: this module provides pure storage and retrieval primitives.
"""

from __future__ import annotations

import logging
import os
import platform
import queue
import re
import sqlite3
import struct
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SQL_IDENTIFIER_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_REMOTE_FSTYPES = frozenset({"nfs", "nfs4", "smb", "cifs", "smb3", "cifssmb"})


class RemoteMountError(RuntimeError):
    """Raised when a SQLite WAL database path resolves onto an NFS/SMB/CIFS mount."""


class PoolExhaustedError(TimeoutError):
    """Raised when a pooled SQLite connection cannot be acquired within the timeout."""


def validate_sql_identifier(ident: str) -> str:
    """Validate a SQL identifier (table, column, pragma token) against a strict allowlist."""
    if not isinstance(ident, str) or not _SQL_IDENTIFIER_RE.match(ident):
        raise ValueError(f"Invalid SQL identifier: {ident!r}")
    return ident


def _mount_table() -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    try:
        with open("/proc/mounts", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    point = (
                        parts[1]
                        .replace("\\011", "\t")
                        .replace("\\012", "\n")
                        .replace("\\040", " ")
                        .replace("\\013", " ")
                    )
                    entries.append((point, parts[2]))
    except OSError:
        return []
    return entries


def assert_local_storage(path: str | Path) -> None:
    """Assert that ``path`` does not reside on a network filesystem (NFS/SMB/CIFS)."""
    if str(path) == ":memory:":
        return
    resolved = os.path.realpath(os.path.expanduser(os.fspath(path)))
    for mountpoint, fstype in _mount_table():
        if fstype.lower() not in _REMOTE_FSTYPES:
            continue
        prefix = mountpoint.rstrip("/") + "/"
        if resolved == mountpoint or resolved.startswith(prefix):
            raise RemoteMountError(
                f"Refusing to place SQLite WAL database on network filesystem "
                f"(fstype={fstype!r}, mount={mountpoint!r}): {resolved}"
            )


def pack_f32(vec: Sequence[float] | np.ndarray) -> bytes:
    """Pack a 1-D float vector into a contiguous little-endian float32 BLOB."""
    arr = np.ascontiguousarray(vec, dtype="<f4").ravel()
    return arr.tobytes()


def unpack_f32(blob: bytes | memoryview | None) -> np.ndarray | None:
    """Unpack a little-endian float32 BLOB into a 1-D NumPy float32 array."""
    if blob is None:
        return None
    raw = bytes(blob)
    if len(raw) == 0 or (len(raw) % 4) != 0:
        return None
    return np.frombuffer(raw, dtype="<f4").copy()


def unpack_f32_list(blob: bytes | memoryview | None) -> list[float] | None:
    """Unpack a little-endian float32 BLOB into a Python list of floats."""
    if not blob:
        return None
    raw = bytes(blob)
    count = len(raw) // 4
    if count == 0:
        return None
    return list(struct.unpack(f"<{count}f", raw[: count * 4]))


def sqlite_cosine_similarity(blob_a: bytes | None, blob_b: bytes | None) -> float:
    """Deterministic SQLite scalar UDF computing cosine similarity between two float32 BLOBs."""
    if not blob_a or not blob_b or len(blob_a) != len(blob_b) or (len(blob_a) % 4) != 0:
        return 0.0
    vec_a = np.frombuffer(blob_a, dtype="<f4")
    vec_b = np.frombuffer(blob_b, dtype="<f4")
    norm_a = float(np.linalg.norm(vec_a))
    norm_b = float(np.linalg.norm(vec_b))
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 0.0
    sim = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, sim))


def cosine_matrix_scores(matrix: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Compute vectorized cosine similarity scores via ``matrix @ qvec`` with L2 normalization.

    Parameters
    ----------
    matrix:
        2-D array of shape ``(N, D)`` (or 1-D array of shape ``(D,)`` treated as ``(1, D)``).
    query_vec:
        1-D query vector of shape ``(D,)``.

    Returns
    -------
    np.ndarray
        1-D float32 array of shape ``(N,)`` with cosine scores clipped to ``[-1.0, 1.0]``.
    """
    q = np.asarray(query_vec, dtype=np.float32).ravel()
    if q.size == 0:
        return np.zeros(0, dtype=np.float32)

    mat = np.asarray(matrix, dtype=np.float32)
    if mat.size == 0:
        return np.zeros(0, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if mat.shape[1] != q.shape[0]:
        raise ValueError(
            f"Dimension mismatch in cosine_matrix_scores: matrix has dim {mat.shape[1]}, "
            f"query_vec has dim {q.shape[0]}"
        )

    q_norm = float(np.linalg.norm(q))
    if q_norm <= 1e-12:
        return np.zeros(mat.shape[0], dtype=np.float32)
    q_unit = q / np.float32(q_norm)

    row_norms = np.linalg.norm(mat, axis=1)
    safe_norms = np.where(row_norms > 1e-12, row_norms, np.float32(1.0))
    dots = (mat @ q_unit) / safe_norms
    scores = np.where(row_norms > 1e-12, dots, np.float32(0.0))
    return np.clip(scores, np.float32(-1.0), np.float32(1.0)).astype(np.float32, copy=False)


def rrf_fuse(
    rankings: Sequence[Sequence[Any]],
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[Any, float]]:
    """Reciprocal Rank Fusion (RRF) across one or more ranked candidate lists.

    Each ranking list in ``rankings`` may contain either bare item IDs or
    ``(item_id, raw_score)`` 2-tuples. Returns ``[(item_id, rrf_score), ...]``
    ordered from highest RRF score to lowest, preserving first-seen tie order.
    """
    if k < 0:
        raise ValueError("RRF k must be non-negative")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights length must match rankings length")

    fused_scores: dict[Any, float] = {}
    first_seen: dict[Any, int] = {}
    order_counter = 0

    for list_idx, ranked_list in enumerate(rankings):
        weight = float(weights[list_idx]) if weights is not None else 1.0
        for rank, entry in enumerate(ranked_list):
            if (
                isinstance(entry, tuple)
                and len(entry) == 2
                and isinstance(entry[1], (int, float, np.floating))
            ):
                item_id = entry[0]
            else:
                item_id = entry
            if item_id not in first_seen:
                first_seen[item_id] = order_counter
                order_counter += 1
            fused_scores[item_id] = fused_scores.get(item_id, 0.0) + (
                weight / float(k + rank + 1)
            )

    return sorted(
        fused_scores.items(),
        key=lambda kv: (-kv[1], first_seen[kv[0]]),
    )


def detect_sqlite_vec_platform_guidance() -> str:
    """Return cross-platform remediation guidance when `sqlite-vec` cannot be loaded."""
    os_name = sys.platform
    arch = platform.machine().lower()
    if os_name == "darwin":
        return (
            f"macOS ({arch}) detected: Ensure Python is built with `--enable-loadable-sqlite-extensions` "
            "(e.g., Homebrew `brew install python@3.11`) and `pip install sqlite-vec` provides `vec0.dylib`."
        )
    if os_name.startswith("linux"):
        return (
            f"Linux ({arch}) detected: Ensure glibc >= 2.28 and `libsqlite3-0` with loadable extension support "
            "are installed alongside `pip install sqlite-vec` (`vec0.so`)."
        )
    if os_name in {"win32", "cygwin"}:
        return (
            f"Windows ({arch}) detected: Ensure official python.org CPython >= 3.10 with `sqlite3.dll` "
            "extension loading enabled and `pip install sqlite-vec` (`vec0.dll`)."
        )
    return f"Platform {os_name}/{arch}: Verify `sqlite-vec` C shared library compatibility."


class SQLiteWALPool:
    """Thread-safe LifoQueue pool of pre-configured SQLite WAL connections.

    Configures each connection once on creation with:
    - ``PRAGMA busy_timeout = 5000``
    - ``PRAGMA journal_mode = WAL``
    - ``PRAGMA synchronous = NORMAL``
    - ``PRAGMA foreign_keys = ON``
    - ``PRAGMA temp_store = MEMORY``
    - ``cosine_similarity`` & ``vec_cosine_similarity`` float32 UDFs
    - optional ``sqlite_vec`` extension and custom ``init_hook(conn)``

    Uncommitted transactions are automatically rolled back when a connection
    is released back to the pool.
    """

    def __init__(
        self,
        db_path: str | Path,
        size: int | None = None,
        *,
        max_connections: int = 8,
        busy_timeout_ms: int = 5000,
        journal_mode: str = "WAL",
        synchronous: str = "NORMAL",
        cache_size_kb: int = -64000,
        foreign_keys: bool = True,
        load_sqlite_vec: bool = False,
        init_hook: Callable[[sqlite3.Connection], None] | None = None,
        check_local_storage: bool = True,
    ) -> None:
        effective_max = int(size if size is not None else max_connections)
        if effective_max < 1:
            raise ValueError("pool size must be >= 1")
        self._db_path = os.fspath(db_path)
        if check_local_storage:
            assert_local_storage(self._db_path)
        self._size = effective_max
        self._busy_timeout_ms = max(100, int(busy_timeout_ms))
        self._journal_mode = validate_sql_identifier(journal_mode)
        self._synchronous = validate_sql_identifier(synchronous)
        self._cache_size_kb = int(cache_size_kb)
        self._foreign_keys = bool(foreign_keys)
        self._load_sqlite_vec = bool(load_sqlite_vec)
        self._init_hook = init_hook

        self._pool: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue(maxsize=self._size)
        self._lock = threading.Lock()
        self._all_connections: list[sqlite3.Connection] = []
        self._created = 0
        self._closed = False

        self.sqlite_vec_enabled: bool = False
        self.sqlite_vec_diagnostic: str = "uninitialized"
        self.sqlite_vec_load_count: int = 0
        self.connections_created: int = 0

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def max_connections(self) -> int:
        return self._size

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            timeout=self._busy_timeout_ms / 1000.0,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms};")
        conn.execute(f"PRAGMA journal_mode = {self._journal_mode};")
        conn.execute(f"PRAGMA synchronous = {self._synchronous};")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute(f"PRAGMA cache_size = {self._cache_size_kb};")
        conn.execute(f"PRAGMA foreign_keys = {'ON' if self._foreign_keys else 'OFF'};")

        conn.create_function("cosine_similarity", 2, sqlite_cosine_similarity, deterministic=True)
        conn.create_function("vec_cosine_similarity", 2, sqlite_cosine_similarity, deterministic=True)

        if self._load_sqlite_vec:
            self._load_sqlite_vec_once(conn)

        if self._init_hook is not None:
            self._init_hook(conn)

        with self._lock:
            self._all_connections.append(conn)
            self.connections_created += 1
        return conn

    def _load_sqlite_vec_once(self, conn: sqlite3.Connection) -> None:
        if not hasattr(conn, "enable_load_extension"):
            self.sqlite_vec_enabled = False
            self.sqlite_vec_diagnostic = (
                "Python sqlite3 built without enable_load_extension; using CPU float32 UDF fallback. "
                + detect_sqlite_vec_platform_guidance()
            )
            return

        try:
            import sqlite_vec  # type: ignore[import-untyped]

            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
            self.sqlite_vec_enabled = True
            self.sqlite_vec_diagnostic = f"loaded ({sys.platform}/{platform.machine().lower()})"
            with self._lock:
                self.sqlite_vec_load_count += 1
        except Exception as exc:  # pragma: no cover
            self.sqlite_vec_enabled = False
            self.sqlite_vec_diagnostic = (
                f"fallback_udf ({exc}). {detect_sqlite_vec_platform_guidance()}"
            )
            logger.debug("sqlite-vec extension not loaded: %s", self.sqlite_vec_diagnostic)

    def acquire(self, timeout: float = 10.0) -> sqlite3.Connection:
        """Check out a pooled connection; blocks up to ``timeout`` seconds."""
        try:
            return self._pool.get_nowait()
        except queue.Empty:
            pass

        create_new = False
        with self._lock:
            if self._closed:
                self._closed = False
            if self._created < self._size:
                self._created += 1
                create_new = True

        if create_new:
            try:
                return self._new_connection()
            except Exception:
                with self._lock:
                    self._created -= 1
                raise

        try:
            return self._pool.get(timeout=max(0.01, float(timeout)))
        except queue.Empty as exc:
            raise PoolExhaustedError(
                f"Could not acquire a pooled connection within {timeout}s "
                f"(pool size={self._size})"
            ) from exc

    def release(self, conn: sqlite3.Connection | None) -> None:
        """Return a connection to the pool after rolling back any uncommitted transaction."""
        if conn is None:
            return
        try:
            if getattr(conn, "in_transaction", False):
                conn.rollback()
        except Exception:
            pass

        with self._lock:
            if self._closed:
                try:
                    conn.close()
                except Exception:
                    pass
                return

        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            try:
                conn.close()
            except Exception:
                pass

    @contextmanager
    def connection(self, timeout: float = 10.0) -> Iterator[sqlite3.Connection]:
        """Borrow a pooled connection; commits on clean exit, rolls back on exception."""
        conn = self.acquire(timeout=timeout)
        try:
            yield conn
            if getattr(conn, "in_transaction", False):
                conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise
        finally:
            self.release(conn)

    def close(self) -> None:
        """Close all pooled connections cleanly."""
        with self._lock:
            self._closed = True
            while not self._pool.empty():
                try:
                    self._pool.get_nowait()
                except queue.Empty:
                    break
            conns = list(self._all_connections)
            self._all_connections.clear()
            self._created = 0

        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass

    def close_all(self) -> None:
        """Alias for :meth:`close`."""
        self.close()


#: Backward-compatible alias used by CoreNGN engines.
ConnectionPool = SQLiteWALPool
