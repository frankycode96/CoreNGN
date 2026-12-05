"""SQLite + FTS5 knowledge graph persistence primitives."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Iterator, Mapping, Sequence

from .models import Edge, Node

SCHEMA_DDL: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS kg_sources (
        scope TEXT NOT NULL,
        source_key TEXT NOT NULL,
        content_hash TEXT NOT NULL,
        indexed_at TEXT NOT NULL,
        PRIMARY KEY (scope, source_key)
    );""",
    """CREATE TABLE IF NOT EXISTS kg_nodes (
        scope TEXT NOT NULL,
        node_id TEXT NOT NULL,
        label TEXT NOT NULL,
        kind TEXT NOT NULL,
        source_key TEXT,
        location TEXT,
        attrs_json TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (scope, node_id)
    );""",
    """CREATE TABLE IF NOT EXISTS kg_edges (
        scope TEXT NOT NULL,
        src TEXT NOT NULL,
        dst TEXT NOT NULL,
        relation TEXT NOT NULL,
        confidence TEXT NOT NULL CHECK (confidence IN ('EXTRACTED','INFERRED','AMBIGUOUS')),
        weight REAL NOT NULL DEFAULT 1.0,
        source_key TEXT,
        attrs_json TEXT NOT NULL DEFAULT '{}',
        PRIMARY KEY (scope, src, dst, relation)
    );""",
    "CREATE INDEX IF NOT EXISTS idx_kg_edges_dst ON kg_edges(scope, dst, relation);",
    "CREATE INDEX IF NOT EXISTS idx_kg_edges_src ON kg_edges(scope, src, relation);",
    "CREATE INDEX IF NOT EXISTS idx_kg_edges_source ON kg_edges(scope, source_key);",
    "CREATE INDEX IF NOT EXISTS idx_kg_nodes_source ON kg_nodes(scope, source_key);",
    "CREATE INDEX IF NOT EXISTS idx_kg_nodes_kind ON kg_nodes(scope, kind);",
    """CREATE VIRTUAL TABLE IF NOT EXISTS kg_nodes_fts USING fts5(
        label,
        node_id UNINDEXED,
        scope UNINDEXED,
        tokenize='unicode61'
    );""",
)


@contextmanager
def _atomic_savepoint(conn: sqlite3.Connection, name: str) -> Iterator[None]:
    """Wrap mutations in a SQLite SAVEPOINT while preserving outer transactions."""
    was_in_tx = bool(conn.in_transaction)
    conn.execute(f"SAVEPOINT {name}")
    try:
        yield
    except Exception:
        conn.execute(f"ROLLBACK TO SAVEPOINT {name}")
        conn.execute(f"RELEASE SAVEPOINT {name}")
        raise
    else:
        conn.execute(f"RELEASE SAVEPOINT {name}")
        if not was_in_tx and conn.in_transaction:
            conn.commit()


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create all ``kg_*`` tables, indexes, and the FTS5 virtual index if absent."""
    with _atomic_savepoint(conn, "ngn_ensure_schema"):
        for stmt in SCHEMA_DDL:
            conn.execute(stmt)


def _prune_orphaned_shared_nodes(conn: sqlite3.Connection, scope: str) -> int:
    """Delete shared nodes (``source_key IS NULL``) no longer referenced by any edge."""
    orphan_rows = conn.execute(
        """
        WITH referenced(node_id) AS (
            SELECT src FROM kg_edges WHERE scope = ?
            UNION
            SELECT dst FROM kg_edges WHERE scope = ?
        )
        SELECT n.node_id
        FROM kg_nodes n
        LEFT JOIN referenced r ON r.node_id = n.node_id
        WHERE n.scope = ?
          AND n.source_key IS NULL
          AND r.node_id IS NULL;
        """,
        (scope, scope, scope),
    ).fetchall()
    orphan_ids = [str(row[0]) for row in orphan_rows]
    if not orphan_ids:
        return 0
    for node_id in orphan_ids:
        conn.execute(
            "DELETE FROM kg_nodes_fts WHERE scope = ? AND node_id = ?",
            (scope, node_id),
        )
        conn.execute(
            "DELETE FROM kg_nodes WHERE scope = ? AND node_id = ? AND source_key IS NULL",
            (scope, node_id),
        )
    return len(orphan_ids)


def replace_source(
    conn: sqlite3.Connection,
    scope: str,
    source_key: str,
    content_hash: str,
    nodes: Sequence[Node],
    edges: Sequence[Edge],
) -> None:
    """Atomically replace one source unit's owned nodes, edges, and FTS entries."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with _atomic_savepoint(conn, "ngn_replace_source"):
        owned_rows = conn.execute(
            "SELECT node_id FROM kg_nodes WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        ).fetchall()
        for row in owned_rows:
            conn.execute(
                "DELETE FROM kg_nodes_fts WHERE scope = ? AND node_id = ?",
                (scope, str(row[0])),
            )
        conn.execute(
            "DELETE FROM kg_nodes WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        )
        conn.execute(
            "DELETE FROM kg_edges WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        )
        conn.execute(
            """
            INSERT INTO kg_sources(scope, source_key, content_hash, indexed_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(scope, source_key) DO UPDATE SET
                content_hash = excluded.content_hash,
                indexed_at = excluded.indexed_at;
            """,
            (scope, source_key, content_hash, now_iso),
        )

        for node in nodes:
            attrs_json = json.dumps(node.attrs, sort_keys=True, ensure_ascii=False)
            if node.source_key is None:
                conn.execute(
                    """
                    INSERT INTO kg_nodes(scope, node_id, label, kind, source_key, location, attrs_json)
                    VALUES (?, ?, ?, ?, NULL, ?, ?)
                    ON CONFLICT(scope, node_id) DO UPDATE SET
                        label = CASE WHEN kg_nodes.source_key IS NULL THEN excluded.label ELSE kg_nodes.label END,
                        kind = CASE WHEN kg_nodes.source_key IS NULL THEN excluded.kind ELSE kg_nodes.kind END,
                        location = CASE WHEN kg_nodes.source_key IS NULL THEN COALESCE(excluded.location, kg_nodes.location) ELSE kg_nodes.location END,
                        attrs_json = CASE WHEN kg_nodes.source_key IS NULL THEN excluded.attrs_json ELSE kg_nodes.attrs_json END;
                    """,
                    (scope, node.node_id, node.label, node.kind, node.location, attrs_json),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO kg_nodes(scope, node_id, label, kind, source_key, location, attrs_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(scope, node_id) DO UPDATE SET
                        label = excluded.label,
                        kind = excluded.kind,
                        source_key = excluded.source_key,
                        location = excluded.location,
                        attrs_json = excluded.attrs_json;
                    """,
                    (
                        scope,
                        node.node_id,
                        node.label,
                        node.kind,
                        node.source_key,
                        node.location,
                        attrs_json,
                    ),
                )
            conn.execute(
                "DELETE FROM kg_nodes_fts WHERE scope = ? AND node_id = ?",
                (scope, node.node_id),
            )
            conn.execute(
                "INSERT INTO kg_nodes_fts(label, node_id, scope) VALUES (?, ?, ?)",
                (node.label, node.node_id, scope),
            )

        for edge in edges:
            edge_source = edge.source_key if edge.source_key is not None else source_key
            attrs_json = json.dumps(edge.attrs, sort_keys=True, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO kg_edges(scope, src, dst, relation, confidence, weight, source_key, attrs_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope, src, dst, relation) DO UPDATE SET
                    confidence = excluded.confidence,
                    weight = excluded.weight,
                    source_key = excluded.source_key,
                    attrs_json = excluded.attrs_json;
                """,
                (
                    scope,
                    edge.src,
                    edge.dst,
                    edge.relation,
                    edge.confidence,
                    float(edge.weight),
                    edge_source,
                    attrs_json,
                ),
            )

        _prune_orphaned_shared_nodes(conn, scope)


def remove_source(conn: sqlite3.Connection, scope: str, source_key: str) -> None:
    """Atomically delete one source unit's owned nodes/edges and prune orphaned shared nodes."""
    with _atomic_savepoint(conn, "ngn_remove_source"):
        owned_rows = conn.execute(
            "SELECT node_id FROM kg_nodes WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        ).fetchall()
        for row in owned_rows:
            conn.execute(
                "DELETE FROM kg_nodes_fts WHERE scope = ? AND node_id = ?",
                (scope, str(row[0])),
            )
        conn.execute(
            "DELETE FROM kg_edges WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        )
        conn.execute(
            "DELETE FROM kg_nodes WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        )
        conn.execute(
            "DELETE FROM kg_sources WHERE scope = ? AND source_key = ?",
            (scope, source_key),
        )
        _prune_orphaned_shared_nodes(conn, scope)


def stale_sources(
    conn: sqlite3.Connection,
    scope: str,
    current_hashes: Mapping[str, str],
) -> tuple[list[str], list[str]]:
    """Compare stored ``kg_sources`` hashes with ``current_hashes``, returning ``(changed, removed)``."""
    rows = conn.execute(
        "SELECT source_key, content_hash FROM kg_sources WHERE scope = ?",
        (scope,),
    ).fetchall()
    stored: dict[str, str] = {str(r[0]): str(r[1]) for r in rows}

    changed = sorted(
        key for key, digest in current_hashes.items() if stored.get(key) != digest
    )
    removed = sorted(key for key in stored if key not in current_hashes)
    return changed, removed


def drop_scope(conn: sqlite3.Connection, scope: str) -> None:
    """Remove every source, node, edge, and FTS entry belonging to ``scope``."""
    with _atomic_savepoint(conn, "ngn_drop_scope"):
        conn.execute("DELETE FROM kg_nodes_fts WHERE scope = ?", (scope,))
        conn.execute("DELETE FROM kg_edges WHERE scope = ?", (scope,))
        conn.execute("DELETE FROM kg_nodes WHERE scope = ?", (scope,))
        conn.execute("DELETE FROM kg_sources WHERE scope = ?", (scope,))


def scope_counts(conn: sqlite3.Connection, scope: str) -> dict[str, int]:
    """Return ``sources``, ``nodes``, and ``edges`` counts for ``scope``."""
    row = conn.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM kg_sources WHERE scope = ?) AS sources_count,
            (SELECT COUNT(*) FROM kg_nodes WHERE scope = ?) AS nodes_count,
            (SELECT COUNT(*) FROM kg_edges WHERE scope = ?) AS edges_count;
        """,
        (scope, scope, scope),
    ).fetchone()
    return {
        "sources": int(row[0]),
        "nodes": int(row[1]),
        "edges": int(row[2]),
    }
