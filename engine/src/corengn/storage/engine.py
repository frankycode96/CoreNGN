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
a thread-safe ``LifoQueue`` pool of pre-configured connections with WAL pragmas
and ``sqlite_vec`` loaded once per connection at creation time.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from pathlib import Path

import numpy as np
from corengn_kernel.storage import (
    pack_f32,
    unpack_f32_list,
)

from agent_bridge.memory.engine import (
    _SQL_IDENTIFIER_RE,
    ConnectionPool,
    assert_local_storage,
    validate_sql_identifier,
)

# Preserve the exception exports consumed by corengn.storage.
from agent_bridge.memory.engine import PoolExhaustedError as PoolExhaustedError
from agent_bridge.memory.engine import RemoteMountError as RemoteMountError

logger = logging.getLogger(__name__)


class PinnedFactError(PermissionError):
    """Raised when an upsert attempts to overwrite a pinned (immutable) fact."""


class PinnedMemoryError(PinnedFactError):
    """Alias kept for callers expecting the curation-layer pin error name."""


# ---------------------------------------------------------------------------
# Vector helpers (CPU-only, zero VRAM)
# ---------------------------------------------------------------------------


def serialize_f32_vector(vector: list[float] | tuple[float, ...] | np.ndarray) -> bytes:
    """Pack a 1-D float vector into a little-endian float32 BLOB."""
    return pack_f32(vector)


def deserialize_f32_vector(blob: bytes | None) -> list[float] | None:
    """Unpack a float32 BLOB back to a Python list of floats."""
    return unpack_f32_list(blob)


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
    CONSTRAINT uq_declarative_repo_branch_cat_key
                            UNIQUE (repo_identifier, git_branch, category, key)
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
    id INTEGER PRIMARY KEY REFERENCES episodic_artifacts(id) ON DELETE CASCADE,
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
            raw_env = os.environ.get("CORENGN_DB_PATH", "~/.corengn/memory.db")
            db_path = Path(os.path.expanduser(raw_env))
        self._db_path = os.path.expanduser(os.fspath(db_path))
        assert_local_storage(self._db_path)

        if self._db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(self._db_path))
            os.makedirs(parent, exist_ok=True)

        self.pool = ConnectionPool(self._db_path, size=pool_size)
        # Apply DDL once on a dedicated connection.
        with self.pool.connection() as conn:
            self._migrate_if_needed(conn)
            conn.executescript(CORE_DDL)

    @property
    def db_path(self) -> str:
        return self._db_path

    # -- pool plumbing ------------------------------------------------------

    def _with_connection(self, fn):
        with self.pool.connection() as conn:
            return fn(conn)

    # -- schema migration ----------------------------------------------------

    def _migrate_if_needed(self, conn: sqlite3.Connection) -> None:
        """Migrate legacy unscoped databases in-place to the Git-scoped schema."""

        def _table_columns(table: str) -> set[str]:
            safe_table = validate_sql_identifier(table)
            return {
                validate_sql_identifier(str(row[1]))
                for row in conn.execute(f"PRAGMA table_info({safe_table})").fetchall()
            }

        tables = {
            str(r[0])
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if _SQL_IDENTIFIER_RE.match(str(r[0]))
        }

        was_empty = not any(t in tables for t in ("declarative_facts", "episodic_artifacts"))

        if "schema_migrations" not in tables:
            decl_cols = _table_columns("declarative_facts") if "declarative_facts" in tables else set()

            if "repo_identifier" not in decl_cols and "declarative_facts" in tables:
                mem_type_expr = "COALESCE(memory_type, ?)" if "memory_type" in decl_cols else "?"
                pinned_expr = "COALESCE(pinned, ?)" if "pinned" in decl_cols else "?"
                access_expr = "COALESCE(access_count, ?)" if "access_count" in decl_cols else "?"
                expires_expr = "expires_at" if "expires_at" in decl_cols else "NULL"

                conn.execute("ALTER TABLE declarative_facts RENAME TO _legacy_declarative_facts;")
                conn.execute(
                    """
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
                        CONSTRAINT uq_declarative_repo_branch_cat_key
                            UNIQUE (repo_identifier, git_branch, category, key)
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO declarative_facts"  # noqa: S608 - fixed legacy column expressions
                    " (id, repo_identifier, git_branch, category, key, value_json,"
                    "  memory_type, pinned, access_count, expires_at, updated_at)"
                    f" SELECT id, ?, ?, category, key, value_json, {mem_type_expr}, {pinned_expr}, "
                    f"{access_expr}, {expires_expr}, updated_at"
                    " FROM _legacy_declarative_facts;",
                    ("workspace:default", "default", "FACT", 0, 0),
                )
                conn.execute("DROP TABLE _legacy_declarative_facts;")

            if "episodic_artifacts" in tables and "repo_identifier" not in _table_columns("episodic_artifacts"):
                ep_cols = _table_columns("episodic_artifacts")
                tags_expr = "COALESCE(tags_json, ?)" if "tags_json" in ep_cols else "?"
                qual_expr = "COALESCE(quality_score, ?)" if "quality_score" in ep_cols else "?"
                pin_expr = "COALESCE(pinned, ?)" if "pinned" in ep_cols else "?"

                conn.execute("ALTER TABLE episodic_artifacts RENAME TO _legacy_episodic_artifacts;")
                conn.execute(
                    """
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
                    "INSERT INTO episodic_artifacts"  # noqa: S608 - fixed legacy column expressions
                    " (id, repo_identifier, git_branch, task, final_artifact,"
                    "  tags_json, quality_score, pinned, created_at)"
                    f" SELECT id, ?, ?, task, final_artifact, {tags_expr}, {qual_expr}, {pin_expr}, created_at"
                    " FROM _legacy_episodic_artifacts;",
                    ("workspace:default", "default", "[]", 1.0, 0),
                )
                conn.execute("DROP TABLE _legacy_episodic_artifacts;")
            conn.executescript(CORE_DDL)

        if "schema_migrations" not in tables:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                " version INTEGER PRIMARY KEY,"
                " applied_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')))"
            )
        current = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0]
        if not current or int(current) < SCHEMA_VERSION:
            start = 1 if was_empty is False else SCHEMA_VERSION
            for v in range(int(current or start), SCHEMA_VERSION + 1):
                conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version) VALUES (?)", (v,)
                )

    # -- declarative tier ----------------------------------------------------

    def visible_branches(self, git_branch: str) -> list[str]:
        """Return the ordered branches visible from ``git_branch``."""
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
        """Deterministic upsert into ``declarative_facts``; returns the row id."""

        def _do(conn: sqlite3.Connection) -> int:
            existing = conn.execute(
                "SELECT id, pinned FROM declarative_facts"
                " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                (repo_identifier, git_branch, category, key),
            ).fetchone()
            if existing is not None and int(existing["pinned"]) == 1 and respect_pin and pinned is not False:
                raise PinnedFactError(
                    f"Declarative fact ({category!r}, {key!r}) on branch "
                    f"{git_branch!r} is pinned (immutable) and cannot be overwritten."
                )
            if pinned is not None:
                pin_int = int(bool(pinned))
            elif existing is None and memory_type.upper() == "RULE":
                pin_int = 1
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
                sql += " WHERE declarative_facts.pinned = 0"
            conn.execute(
                sql,
                (repo_identifier, git_branch, category, key, value_json, memory_type, pin_int, expires_at, updated_at),
            )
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
        """Resolve a fact on ``git_branch`` first, falling back to trunk."""
        with self.pool.connection() as conn:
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
                (
                    repo_identifier, git_branch, task, final_artifact, tags_json, quality_score,
                    int(bool(pinned)), created_at,
                ),
            )
            episode_id = cur.lastrowid
            assert episode_id is not None, "Episode INSERT did not return a row ID"  # noqa: S101 - internal SQLite invariant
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
        """BM25 lexical recall over the FTS tier, scoped to visible branches."""
        branches = self.visible_branches(git_branch)

        def _do(conn: sqlite3.Connection) -> list[sqlite3.Row]:
            placeholders = ", ".join("?" for _ in branches)
            return conn.execute(
                "SELECT e.* FROM episodic_fts f"  # noqa: S608 - only bound branch placeholders are generated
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
                "SELECT e.*, cosine_similarity(v.embedding, ?) AS score"  # noqa: S608 - only bound branch placeholders are generated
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
        """Return the effective facts visible from ``git_branch``."""
        with self.pool.connection() as conn:
            if inherit_trunk and git_branch.strip().lower() not in {"main", "master", "trunk", "default"}:
                branches = [git_branch, *DEFAULT_RECALL_BRANCHES]
            else:
                branches = self.visible_branches(git_branch)
            rows: list[sqlite3.Row] = []
            seen: set[tuple[str, str]] = set()
            for br in branches:
                batch = conn.execute(
                    "SELECT * FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=?"
                    " ORDER BY pinned DESC, updated_at DESC, id DESC",
                    (repo_identifier, br),
                ).fetchall()
                for row in batch:
                    pair = (str(row["category"]), str(row["key"]))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    rows.append(row)
            return rows

    def merge_branch_memories(
        self,
        source_branch: str,
        target_branch: str = "main",
        repo_identifier: str = "workspace:default",
    ) -> dict[str, int]:
        """Promote validated feature-branch memories into ``target_branch`` without data loss."""
        src = (source_branch or "").strip()
        dst = (target_branch or "main").strip()
        if not src or src == dst:
            return {"facts_promoted": 0, "episodes_promoted": 0, "conflicts_skipped": 0}

        def _do(conn: sqlite3.Connection) -> dict[str, int]:
            stats = {"facts_promoted": 0, "episodes_promoted": 0, "conflicts_skipped": 0}
            facts = conn.execute(
                "SELECT * FROM declarative_facts WHERE repo_identifier=? AND git_branch=?"
                " ORDER BY id",
                (repo_identifier, src),
            ).fetchall()
            for row in facts:
                target_row = conn.execute(
                    "SELECT id, pinned FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                    (repo_identifier, dst, row["category"], row["key"]),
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
                    "   updated_at=excluded.updated_at"
                    " WHERE declarative_facts.pinned = 0",
                    (
                        repo_identifier,
                        dst,
                        row["category"],
                        row["key"],
                        row["value_json"],
                        row["memory_type"],
                        int(row["pinned"]),
                        int(row["access_count"]),
                        row["expires_at"],
                        row["updated_at"],
                    ),
                )
                stats["facts_promoted"] += 1

            episodes = conn.execute(
                "SELECT * FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?"
                " ORDER BY id",
                (repo_identifier, src),
            ).fetchall()
            for row in episodes:
                src_ep_id = int(row["id"])
                dup = conn.execute(
                    "SELECT id, tags_json, quality_score, pinned FROM episodic_artifacts"
                    " WHERE repo_identifier=? AND git_branch=? AND task=? AND final_artifact=?",
                    (repo_identifier, dst, row["task"], row["final_artifact"]),
                ).fetchone()
                if dup is not None:
                    try:
                        merged_tags = sorted(
                            set(json.loads(dup["tags_json"] or "[]")) | set(json.loads(row["tags_json"] or "[]"))
                        )
                    except Exception:
                        merged_tags = []
                    conn.execute(
                        "UPDATE episodic_artifacts"
                        " SET tags_json=?, quality_score=MAX(quality_score, ?), pinned=MAX(pinned, ?)"
                        " WHERE id=?",
                        (
                            json.dumps(merged_tags, ensure_ascii=False),
                            float(row["quality_score"]),
                            int(row["pinned"]),
                            int(dup["id"]),
                        ),
                    )
                    stats["conflicts_skipped"] += 1
                    continue

                cur = conn.execute(
                    "INSERT INTO episodic_artifacts (repo_identifier, git_branch, task,"
                    " final_artifact, tags_json, quality_score, pinned, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        repo_identifier,
                        dst,
                        row["task"],
                        row["final_artifact"],
                        row["tags_json"],
                        row["quality_score"],
                        int(row["pinned"]),
                        row["created_at"],
                    ),
                )
                new_ep_id = cur.lastrowid
                assert new_ep_id is not None, "Episode INSERT did not return a row ID"  # noqa: S101 - internal SQLite invariant
                # Copy vector row from episodic_vec if present so vectors are never lost on merge
                vec_row = conn.execute(
                    "SELECT dim, embedding, created_at FROM episodic_vec WHERE id=?",
                    (src_ep_id,),
                ).fetchone()
                if vec_row is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO episodic_vec (id, dim, embedding, created_at)"
                        " VALUES (?, ?, ?, ?)",
                        (new_ep_id, int(vec_row["dim"]), vec_row["embedding"], vec_row["created_at"]),
                    )
                stats["episodes_promoted"] += 1

            # Delete vector children before source episodic rows, then delete source rows.
            conn.execute(
                "DELETE FROM episodic_vec WHERE id IN ("
                " SELECT id FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?"
                ")",
                (repo_identifier, src),
            )
            conn.execute(
                "DELETE FROM declarative_facts WHERE repo_identifier=? AND git_branch=?",
                (repo_identifier, src),
            )
            conn.execute(
                "DELETE FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?",
                (repo_identifier, src),
            )
            return stats

        return self._with_connection(_do)

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Drain and close all pooled connections."""
        self.pool.close()


def default_engine_path() -> Path:
    """Return the canonical on-disk location (``~/.corengn/memory.db``)."""
    return Path(os.path.expanduser(os.environ.get("CORENGN_DB_PATH", "~/.corengn/memory.db")))
