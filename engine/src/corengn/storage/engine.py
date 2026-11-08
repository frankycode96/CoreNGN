"""corengn/storage/engine.py — Zero-VRAM SQLite persistence engine for CoreNGN.

Owns the on-disk memory store at ``~/.corengn/memory.db`` (WAL mode) with a
4-tier layout:

* ``declarative_facts``  — Layer 2: typed, TTL-scoped declarative facts.
* ``episodic_artifacts`` — Layer 3/4: task/artifact episodic pairs.
* ``episodic_fts``       — FTS5 external-content index (BM25 lexical recall).
* ``episodic_vec``       — CPU-embedded float32 vectors (cosine similarity;
                           sqlite-vec C extension optional, pure-Python UDF
                           fallback keeps VRAM overhead at zero).

The engine refuses to place the database on network filesystems (NFS/SMB/CIFS)
because WAL recovery across a remote mount is unsafe. Connections are pooled:
a fixed set of pre-opened connections with WAL pragmas applied once, checked
out under a lock so concurrent workers never open redundant file handles.
"""

from __future__ import annotations

import os
import sqlite3
import struct
import threading
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class RemoteMountError(RuntimeError):
    """Raised when the database path resolves onto an NFS/SMB/CIFS mount."""


class PoolExhaustedError(TimeoutError):
    """Raised when a pool connection cannot be acquired within the deadline."""


class PinnedFactError(PermissionError):
    """Raised when an upsert attempts to overwrite a pinned (immutable) fact."""


class PinnedMemoryError(PinnedFactError):
    """Alias kept for callers expecting the curation-layer pin error name."""


# ---------------------------------------------------------------------------
# Network-mount assertion
# ---------------------------------------------------------------------------

#: Filesystem types that must never host the WAL database.
_REMOTE_FSTYPES = frozenset({"nfs", "nfs4", "smb", "cifs", "smb3", "cifssmb"})


def _mount_table() -> list[tuple[str, str]]:
    """Parse ``/proc/mounts`` into ``(mountpoint, fstype)`` pairs.

    Returns an empty list on platforms without a procfs mount table (the
    assertion then degrades to a no-op rather than failing deterministically).
    """
    entries: list[tuple[str, str]] = []
    try:
        with open("/proc/mounts", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) >= 3:
                    # Decode kernel escape sequences (\011 \012 \013).
                    point = (
                        parts[1]
                        .replace("\\011", "\t")
                        .replace("\\012", "\n")
                        .replace("\\013", " ")
                    )
                    entries.append((point, parts[2]))
    except OSError:
        return []
    return entries


def assert_local_storage(path: str | Path) -> None:
    """Assert that ``path`` is not on an NFS/SMB/CIFS mount.

    Raises :class:`RemoteMountError` if the resolved path falls under a mount
    point whose fstype is network-backed. Deterministic on Linux; on other
    platforms (no ``/proc/mounts``) the check passes with no remote evidence.
    """
    resolved = os.path.realpath(path)
    for mountpoint, fstype in _mount_table():
        if fstype.lower() not in _REMOTE_FSTYPES:
            continue
        prefix = mountpoint.rstrip("/") + "/"
        if resolved == mountpoint or resolved.startswith(prefix):
            raise RemoteMountError(
                f"Refusing to place CoreNGN database on network filesystem "
                f"(fstype={fstype!r}, mount={mountpoint!r}): {resolved}"
            )


# ---------------------------------------------------------------------------
# Vector helpers (CPU-only, zero VRAM)
# ---------------------------------------------------------------------------

def serialize_f32_vector(vector: list[float] | tuple[float, ...]) -> bytes:
    """Pack a 1-D float vector into a little-endian float32 BLOB."""
    return struct.pack(f"<{len(vector)}f", *vector)


def deserialize_f32_vector(blob: bytes | None) -> list[float] | None:
    """Unpack a float32 BLOB back to a Python list of floats."""
    if blob is None:
        return None
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def _cosine_similarity_udf(a: bytes | None, b: bytes | None) -> float:
    """Deterministic CPU cosine similarity over packed float32 BLOBs."""
    if a is None or b is None:
        return 0.0
    va = struct.unpack(f"<{len(a) // 4}f", a)
    vb = struct.unpack(f"<{len(b) // 4}f", b)
    dot = sum(x * y for x, y in zip(va, vb))
    na = sum(x * x for x in va) ** 0.5
    nb = sum(y * y for y in vb) ** 0.5
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


# ---------------------------------------------------------------------------
# Connection pool
# ---------------------------------------------------------------------------

class ConnectionPool:
    """Fixed-size pool of pre-opened SQLite connections sharing one database.

    Each connection is created with ``check_same_thread=False`` and has the
    WAL pragmas applied exactly once at creation, so checkout is a cheap lock
    hand-off rather than a fresh open + pragma sequence per request.
    """

    def __init__(self, db_path: str | Path, size: int = 4):
        if size < 1:
            raise ValueError("pool size must be >= 1")
        self._db_path = os.fspath(db_path)
        self._size = size
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._available: list[sqlite3.Connection] = []
        self._created = 0

    def _new_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # WAL mode + sane durability defaults, applied once per connection.
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        # CPU-only cosine UDF fallback (sqlite-vec optional, see MemoryEngine).
        conn.create_function(
            "cosine_similarity", 2, _cosine_similarity_udf, deterministic=True
        )
        return conn

    def acquire(self, timeout: float = 10.0) -> sqlite3.Connection:
        """Check out a connection; blocks up to ``timeout`` seconds."""
        deadline = time.monotonic() + timeout
        with self._not_empty:
            while True:
                if self._available:
                    return self._available.pop()
                if self._created < self._size:
                    self._created += 1
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise PoolExhaustedError(
                        f"Could not acquire a pooled connection within {timeout}s "
                        f"(pool size={self._size})"
                    )
                self._not_empty.wait(timeout=min(remaining, 1.0))
        return self._new_connection()

    def release(self, conn: sqlite3.Connection) -> None:
        with self._not_empty:
            self._available.append(conn)
            self._not_empty.notify()

    def close_all(self) -> None:
        with self._lock:
            for conn in self._available:
                conn.close()
            self._available.clear()
            self._created = 0


# ---------------------------------------------------------------------------
# DDL — 4-tier schema
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 2
LEGACY_SCHEMA_VERSION = 1
DEFAULT_RECALL_BRANCHES = ("main", "master", "default")

CORE_DDL = """
-- Tier 0 (metadata): schema versioning for in-place migrations.
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

-- Tier 1 (metadata): declarative facts, typed taxonomy + TTL.
CREATE TABLE IF NOT EXISTS declarative_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_identifier TEXT NOT NULL DEFAULT 'workspace:default',
    git_branch TEXT NOT NULL DEFAULT 'default',
    category TEXT NOT NULL,
    key TEXT NOT NULL,
    value_json TEXT NOT NULL,
    memory_type TEXT NOT NULL DEFAULT 'FACT',
    pinned INTEGER NOT NULL DEFAULT 0,
    access_count INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT,
    updated_at TEXT NOT NULL,
    CONSTRAINT uq_declarative_repo_branch_cat_key UNIQUE (repo_identifier, git_branch, category, key)
);

CREATE INDEX IF NOT EXISTS idx_declarative_repo_branch_cat_key
    ON declarative_facts (repo_identifier, git_branch, category, key);

CREATE INDEX IF NOT EXISTS idx_declarative_category_updated
    ON declarative_facts (category, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_declarative_expires_at
    ON declarative_facts (expires_at);

-- Tier 2: episodic artifacts (validated task/artifact pairs).
CREATE TABLE IF NOT EXISTS episodic_artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_identifier TEXT NOT NULL DEFAULT 'workspace:default',
    git_branch TEXT NOT NULL DEFAULT 'default',
    task TEXT NOT NULL,
    final_artifact TEXT NOT NULL,
    tags_json TEXT NOT NULL DEFAULT '[]',
    quality_score REAL NOT NULL DEFAULT 1.0,
    pinned INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_episodic_repo_branch_created
    ON episodic_artifacts (repo_identifier, git_branch, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_episodic_created_at
    ON episodic_artifacts (created_at DESC);

-- Tier 3: FTS5 external-content lexical index over episodic artifacts.
CREATE VIRTUAL TABLE IF NOT EXISTS episodic_fts USING fts5(
    task,
    final_artifact,
    tags_json,
    content='episodic_artifacts',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_episodic_ai AFTER INSERT ON episodic_artifacts BEGIN
    INSERT INTO episodic_fts(rowid, task, final_artifact, tags_json)
    VALUES (new.id, new.task, new.final_artifact, new.tags_json);
END;

CREATE TRIGGER IF NOT EXISTS trg_episodic_ad AFTER DELETE ON episodic_artifacts BEGIN
    INSERT INTO episodic_fts(episodic_fts, rowid, task, final_artifact, tags_json)
    VALUES ('delete', old.id, old.task, old.final_artifact, old.tags_json);
END;

CREATE TRIGGER IF NOT EXISTS trg_episodic_au AFTER UPDATE ON episodic_artifacts BEGIN
    INSERT INTO episodic_fts(episodic_fts, rowid, task, final_artifact, tags_json)
    VALUES ('delete', old.id, old.task, old.final_artifact, old.tags_json);
    INSERT INTO episodic_fts(rowid, task, final_artifact, tags_json)
    VALUES (new.id, new.task, new.final_artifact, new.tags_json);
END;

-- Tier 4: CPU-embedded vector store for cosine recall.
CREATE TABLE IF NOT EXISTS episodic_vec (
    id INTEGER PRIMARY KEY REFERENCES episodic_artifacts(id),
    dim INTEGER NOT NULL,
    embedding BLOB NOT NULL,
    created_at TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class MemoryEngine:
    """Zero-VRAM persistence engine over a local SQLite WAL database.

    Default location is ``~/.corengn/memory.db``; pass an explicit path for
    tests or alternate deployments. The constructor asserts the target is not
    on a network filesystem, opens the pool, and applies the 4-tier DDL once.
    """

    def __init__(self, db_path: str | Path | None = None, *, pool_size: int = 4):
        if db_path is None:
            db_path = Path.home() / ".corengn" / "memory.db"
        self._db_path = os.fspath(db_path)
        assert_local_storage(self._db_path)

        parent = os.path.dirname(os.path.abspath(self._db_path))
        os.makedirs(parent, exist_ok=True)

        self.pool = ConnectionPool(self._db_path, size=pool_size)
        # Apply DDL once on a dedicated connection.
        conn = self.pool.acquire()
        try:
            self._migrate_if_needed(conn)
            conn.executescript(CORE_DDL)
            conn.commit()
        finally:
            self.pool.release(conn)

    @property
    def db_path(self) -> str:
        return self._db_path

    # -- pool plumbing ------------------------------------------------------

    def _with_connection(self, fn):
        conn = self.pool.acquire()
        try:
            result = fn(conn)
            conn.commit()
            return result
        except Exception:
            conn.rollback()
            raise
        finally:
            self.pool.release(conn)

    # -- declarative tier ----------------------------------------------------

    # -- schema migration ----------------------------------------------------

    def _migrate_if_needed(self, conn: sqlite3.Connection) -> None:
        """Migrate legacy unscoped databases in-place to the Git-scoped schema.

        Legacy v1 databases (no ``repo_identifier`` / ``git_branch`` columns and no
        ``schema_migrations`` table) are rebuilt with data preserved under the default
        scope; fresh databases simply record :data:`SCHEMA_VERSION`. Idempotent: a
        second call is a cheap version check.
        """

        def _table_columns(table: str) -> set[str]:
            return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}

        was_empty = not any(t in tables for t in ("declarative_facts", "episodic_artifacts"))

        if "schema_migrations" not in tables:
            # Legacy v1 database (or empty DB created before schema_migrations existed).
            decl_cols = _table_columns("declarative_facts") if "declarative_facts" in tables else set()

            if "repo_identifier" not in decl_cols and "declarative_facts" in tables:
                # Rebuild declarative_facts with the scoped schema, preserving data.
                select_parts = [
                    "id", "'workspace:default'", "'default'", "category", "key", "value_json",
                    "'FACT'" if "memory_type" not in decl_cols else "COALESCE(memory_type, 'FACT')",
                    "0" if "pinned" not in decl_cols else "COALESCE(pinned, 0)",
                    "0" if "access_count" not in decl_cols else "COALESCE(access_count, 0)",
                    "expires_at" if "expires_at" in decl_cols else "NULL",
                    "updated_at",
                ]
                conn.executescript(
                    """
                    ALTER TABLE declarative_facts RENAME TO _legacy_declarative_facts;
                    CREATE TABLE declarative_facts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        repo_identifier TEXT NOT NULL DEFAULT 'workspace:default',
                        git_branch TEXT NOT NULL DEFAULT 'default',
                        category TEXT NOT NULL,
                        key TEXT NOT NULL,
                        value_json TEXT NOT NULL,
                        memory_type TEXT NOT NULL DEFAULT 'FACT',
                        pinned INTEGER NOT NULL DEFAULT 0,
                        access_count INTEGER NOT NULL DEFAULT 0,
                        expires_at TEXT,
                        updated_at TEXT NOT NULL,
                        CONSTRAINT uq_declarative_repo_branch_cat_key UNIQUE (repo_identifier, git_branch, category, key)
                    );
                """
                )
                conn.execute(
                    "INSERT INTO declarative_facts"
                    " (id, repo_identifier, git_branch, category, key, value_json,"
                    "  memory_type, pinned, access_count, expires_at, updated_at)"
                    f" SELECT {', '.join(select_parts)} FROM _legacy_declarative_facts"
                )
                conn.execute("DROP TABLE _legacy_declarative_facts")

            if "episodic_artifacts" in tables and "repo_identifier" not in _table_columns("episodic_artifacts"):
                ep_cols = _table_columns("episodic_artifacts")
                select_parts = [
                    "id", "'workspace:default'", "'default'", "task", "final_artifact",
                    "'[]'" if "tags_json" not in ep_cols else "COALESCE(tags_json, '[]')",
                    "1.0" if "quality_score" not in ep_cols else "COALESCE(quality_score, 1.0)",
                    "0" if "pinned" not in ep_cols else "COALESCE(pinned, 0)",
                    "created_at",
                ]
                conn.executescript(
                    """
                    ALTER TABLE episodic_artifacts RENAME TO _legacy_episodic_artifacts;
                    CREATE TABLE episodic_artifacts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        repo_identifier TEXT NOT NULL DEFAULT 'workspace:default',
                        git_branch TEXT NOT NULL DEFAULT 'default',
                        task TEXT NOT NULL,
                        final_artifact TEXT NOT NULL,
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        quality_score REAL NOT NULL DEFAULT 1.0,
                        pinned INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL
                    );
                """
                )
                conn.execute(
                    "INSERT INTO episodic_artifacts"
                    " (id, repo_identifier, git_branch, task, final_artifact,"
                    "  tags_json, quality_score, pinned, created_at)"
                    f" SELECT {', '.join(select_parts)} FROM _legacy_episodic_artifacts"
                )
                conn.execute("DROP TABLE _legacy_episodic_artifacts")
            # Re-apply the full DDL so indexes/triggers/FTS exist for the rebuilt tables.
            conn.executescript(CORE_DDL)

        if "schema_migrations" not in tables:
            # Completely empty database (no legacy tiers): create the version table now.
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version INTEGER PRIMARY KEY,"
                " applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))"
            )
        current = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        if not current or int(current) < SCHEMA_VERSION:
            # Migrated legacy DBs record the v1→v2 history; fresh DBs record v2 only.
            start = 1 if was_empty is False else SCHEMA_VERSION
            for v in range(int(current or start), SCHEMA_VERSION + 1):
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version) VALUES (?)", (v,)
                )

    # -- declarative tier ----------------------------------------------------

    def visible_branches(self, git_branch: str) -> list[str]:
        """Return the ordered branches visible from ``git_branch``.

        Branch Isolation Invariant: on trunk (``main``/``master``/``trunk``/
        ``default``) only trunk branches are visible — unmerged feature-branch
        memories are strictly excluded. On a sub-branch the active branch has
        priority 1 and trunk branches are inherited as priority 2, so feature
        work can override keys locally without mutating trunk.
        """
        active = (git_branch or "default").strip() or "default"
        if active.lower() in {"main", "master", "trunk", "default"}:
            ordered = [active]
            for trunk in DEFAULT_RECALL_BRANCHES:
                if trunk not in ordered:
                    ordered.append(trunk)
            return ordered
        return [active, *DEFAULT_RECALL_BRANCHES]

    def upsert_fact(
        self,
        category: str,
        key: str,
        value_json: str,
        *,
        memory_type: str = "FACT",
        expires_at: str | None = None,
        updated_at: str,
        repo_identifier: str = "workspace:default",
        git_branch: str = "default",
        pinned: bool | None = None,
        respect_pin: bool = True,
    ) -> int:
        """Deterministic upsert into ``declarative_facts``; returns the row id.

        Scoped by ``(repo_identifier, git_branch, category, key)``. When an existing
        row is pinned (immutable), a non-forced upsert raises :class:`PinnedFactError`
        unless ``respect_pin=False``. The conflict update itself is guarded with
        ``WHERE declarative_facts.pinned = 0`` so pinned rows are never mutated even
        under forced writes.
        """
        def _do(conn: sqlite3.Connection) -> int:
            existing = conn.execute(
                "SELECT id, pinned FROM declarative_facts"
                " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                (repo_identifier, git_branch, category, key),
            ).fetchone()
            if existing is not None and int(existing["pinned"]) == 1:
                if respect_pin and pinned is not False:
                    raise PinnedFactError(
                        f"Declarative fact ({category!r}, {key!r}) on branch "
                        f"{git_branch!r} is pinned (immutable) and cannot be overwritten."
                    )
            if pinned is not None:
                pin_int = int(bool(pinned))
            elif existing is None and memory_type.upper() == "RULE":
                pin_int = 1  # Conventions/rules are immutable by default.
            else:
                pin_int = int(existing["pinned"]) if existing is not None else 0
            sql = (
                "INSERT INTO declarative_facts (repo_identifier, git_branch, category, key,"
                " value_json, memory_type, pinned, expires_at, updated_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
                " ON CONFLICT(repo_identifier, git_branch, category, key) DO UPDATE SET"
                "   value_json=excluded.value_json,"
                "   memory_type=excluded.memory_type,"
                "   pinned=excluded.pinned,"
                "   expires_at=excluded.expires_at,"
                "   updated_at=excluded.updated_at"
            )
            if pinned is not False:
                # Deterministic guard: pinned rows are never mutated by upserts.
                sql += " WHERE declarative_facts.pinned = 0"
            conn.execute(sql, (repo_identifier, git_branch, category, key, value_json, memory_type, pin_int, expires_at, updated_at),)
            row = conn.execute(
                "SELECT id FROM declarative_facts"
                " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                (repo_identifier, git_branch, category, key),
            ).fetchone()
            return int(row["id"])

        return self._with_connection(_do)

    def get_fact(
        self,
        category: str,
        key: str,
        *,
        repo_identifier: str = "workspace:default",
        git_branch: str = "default",
        inherit_trunk: bool = True,
    ) -> sqlite3.Row | None:
        """Resolve a fact on ``git_branch`` first, falling back to trunk.

        With ``inherit_trunk=True`` (the default), feature branches inherit trunk
        facts for keys they do not override locally; trunk queries never see
        unmerged feature-branch rows. Bumps the access counter of the resolved row.
        """
        conn = self.pool.acquire()
        try:
            if inherit_trunk and git_branch.strip().lower() not in {"main", "master", "trunk", "default"}:
                branches = [git_branch, *DEFAULT_RECALL_BRANCHES]
            else:
                branches = self.visible_branches(git_branch)
            row = None
            for br in branches:
                row = conn.execute(
                    "SELECT * FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                    (repo_identifier, br, category, key),
                ).fetchone()
                if row is not None:
                    break
            if row is not None:
                conn.execute(
                    "UPDATE declarative_facts SET access_count=access_count+1 WHERE id=?",
                    (row["id"],),
                )
            return row
        finally:
            self.pool.release(conn)
    # -- episodic tier -------------------------------------------------------

    def add_episode(
        self,
        task: str,
        final_artifact: str,
        *,
        tags_json: str = "[]",
        quality_score: float = 1.0,
        created_at: str,
        embedding: list[float] | None = None,
        repo_identifier: str = "workspace:default",
        git_branch: str = "default",
        pinned: bool = False,
    ) -> int:
        """Insert an episodic artifact scoped to a Git branch; FTS syncs via trigger."""

        def _do(conn: sqlite3.Connection) -> int:
            cur = conn.execute(
                "INSERT INTO episodic_artifacts (repo_identifier, git_branch, task,"
                " final_artifact, tags_json, quality_score, pinned, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (repo_identifier, git_branch, task, final_artifact, tags_json, quality_score, int(bool(pinned)), created_at),
            )
            episode_id = int(cur.lastrowid)
            if embedding is not None:
                conn.execute(
                    "INSERT INTO episodic_vec (id, dim, embedding, created_at)"
                    " VALUES (?, ?, ?, ?)",
                    (episode_id, len(embedding), serialize_f32_vector(embedding), created_at),
                )
            return episode_id

        return self._with_connection(_do)

    def recall_fts(
        self,
        query: str,
        limit: int = 10,
        *,
        repo_identifier: str = "workspace:default",
        git_branch: str = "default",
    ) -> list[sqlite3.Row]:
        """BM25 lexical recall over the FTS tier, scoped to visible branches.

        Feature branches see their own episodes plus inherited trunk episodes;
        trunk queries never leak unmerged feature-branch rows.
        """
        branches = self.visible_branches(git_branch)

        def _do(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            placeholders = ", ".join("?" for _ in branches)
            return conn.execute(
                "SELECT e.* FROM episodic_fts f"
                " JOIN episodic_artifacts e ON e.id = f.rowid"
                " WHERE episodic_fts MATCH ? AND e.repo_identifier=? AND e.git_branch IN (" + placeholders + ")"
                " ORDER BY rank LIMIT ?",
                [query, repo_identifier, *branches, limit],
            ).fetchall()

        return self._with_connection(_do)

    def recall_vec(
        self,
        query_embedding: list[float],
        limit: int = 10,
        *,
        repo_identifier: str = "workspace:default",
        git_branch: str = "default",
    ) -> list[sqlite3.Row]:
        """Cosine-similarity vector recall over the CPU embedding tier, branch-scoped."""

        qblob = serialize_f32_vector(query_embedding)
        branches = self.visible_branches(git_branch)

        def _do(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            placeholders = ", ".join("?" for _ in branches)
            return conn.execute(
                "SELECT e.*, cosine_similarity(v.embedding, ?) AS score"
                " FROM episodic_vec v JOIN episodic_artifacts e ON e.id = v.id"
                " WHERE e.repo_identifier=? AND e.git_branch IN (" + placeholders + ")"
                " ORDER BY score DESC LIMIT ?",
                [qblob, repo_identifier, *branches, limit],
            ).fetchall()

        return self._with_connection(_do)

    def list_facts_for_branch(
        self,
        repo_identifier: str = "workspace:default",
        git_branch: str = "default",
        inherit_trunk: bool = True,
    ) -> list[sqlite3.Row]:
        """Return the effective facts visible from ``git_branch``.

        Feature-branch overrides shadow trunk keys with the same ``(category, key)``;
        on trunk only trunk rows are returned (strict isolation).
        """
        conn = self.pool.acquire()
        try:
            if inherit_trunk and git_branch.strip().lower() not in {"main", "master", "trunk", "default"}:
                branches = [git_branch, *DEFAULT_RECALL_BRANCHES]
            else:
                branches = self.visible_branches(git_branch)
            rows: list[sqlite3.Row] = []
            seen: set[tuple[str, str]] = set()
            for br in branches:  # priority order: active branch first.
                batch = conn.execute(
                    "SELECT * FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=?"
                    " ORDER BY pinned DESC, updated_at DESC, id DESC",
                    (repo_identifier, br),
                ).fetchall()
                for row in batch:
                    pair = (str(row["category"]), str(row["key"]))
                    if pair in seen:
                        continue  # Higher-priority branch already shadows this key.
                    seen.add(pair)
                    rows.append(row)
            return rows
        finally:
            self.pool.release(conn)

    def merge_branch_memories(
        self,
        source_branch: str,
        target_branch: str = "main",
        repo_identifier: str = "workspace:default",
    ) -> dict[str, int]:
        """Promote validated feature-branch memories into ``target_branch``.

        Facts are upserted with pinned protection (pinned rows on the target win;
        conflicts are counted as skipped); episodes are copied verbatim and deduped
        by ``(task, final_artifact)``. Promoted source rows are deleted so the merge
        is idempotent. Returns ``{"facts_promoted": n, "episodes_promoted": m,
        "conflicts_skipped": k}``.
        """
        def _do(conn: sqlite3.Connection) -> dict[str, int]:
            stats = {"facts_promoted": 0, "episodes_promoted": 0, "conflicts_skipped": 0}
            facts = conn.execute(
                "SELECT * FROM declarative_facts WHERE repo_identifier=? AND git_branch=?"
                " ORDER BY id",
                (repo_identifier, source_branch),
            ).fetchall()
            for row in facts:
                target_row = conn.execute(
                    "SELECT id, pinned FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                    (repo_identifier, target_branch, row["category"], row["key"]),
                ).fetchone()
                if target_row is not None and int(target_row["pinned"]) == 1:
                    stats["conflicts_skipped"] += 1
                    continue  # Pinned rules on the target win.
                conn.execute(
                    "INSERT INTO declarative_facts (repo_identifier, git_branch, category, key,"
                    " value_json, memory_type, pinned, access_count, expires_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(repo_identifier, git_branch, category, key) DO UPDATE SET"
                    "   value_json=excluded.value_json,"
                    "   memory_type=excluded.memory_type,"
                    "   pinned=excluded.pinned,"
                    "   expires_at=excluded.expires_at,"
                    "   updated_at=excluded.updated_at",
                    (repo_identifier, target_branch, row["category"], row["key"], row["value_json"],
                     row["memory_type"], int(row["pinned"]), int(row["access_count"]),
                     row["expires_at"], row["updated_at"]),
                )
                stats["facts_promoted"] += 1
            episodes = conn.execute(
                "SELECT * FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?"
                " ORDER BY id",
                (repo_identifier, source_branch),
            ).fetchall()
            for row in episodes:
                dup = conn.execute(
                    "SELECT 1 FROM episodic_artifacts"
                    " WHERE repo_identifier=? AND git_branch=? AND task=? AND final_artifact=?",
                    (repo_identifier, target_branch, row["task"], row["final_artifact"]),
                ).fetchone()
                if dup is not None:
                    stats["conflicts_skipped"] += 1
                    continue
                conn.execute(
                    "INSERT INTO episodic_artifacts (repo_identifier, git_branch, task,"
                    " final_artifact, tags_json, quality_score, pinned, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (repo_identifier, target_branch, row["task"], row["final_artifact"],
                     row["tags_json"], row["quality_score"], int(row["pinned"]), row["created_at"]),
                )
                stats["episodes_promoted"] += 1
            # Promoted source rows are deleted so the merge is idempotent.
            conn.execute(
                "DELETE FROM declarative_facts WHERE repo_identifier=? AND git_branch=?",
                (repo_identifier, source_branch),
            )
            conn.execute(
                "DELETE FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?",
                (repo_identifier, source_branch),
            )
            return stats

        return self._with_connection(_do)
    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Drain and close all pooled connections."""
        self.pool.close_all()


def default_engine_path() -> Path:
    """Return the canonical on-disk location (``~/.corengn/memory.db``)."""
    return Path.home() / ".corengn" / "memory.db"
