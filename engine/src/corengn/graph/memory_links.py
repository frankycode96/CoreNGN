"""Link Hindsight episodic/declarative memories with CoreNGN Code Graph nodes."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

MEMORY_LINKS_DDL: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS kg_memory_links (
        episode_id INTEGER NOT NULL,
        tier TEXT NOT NULL DEFAULT 'episodic',
        scope TEXT NOT NULL,
        node_id TEXT NOT NULL,
        linked_at TEXT NOT NULL,
        PRIMARY KEY (episode_id, tier, scope, node_id)
    );""",
    "CREATE INDEX IF NOT EXISTS idx_kg_mem_links_ep ON kg_memory_links(episode_id, tier);",
    "CREATE INDEX IF NOT EXISTS idx_kg_mem_links_node ON kg_memory_links(scope, node_id);",
)

_PATH_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z0-9_./-]+\.(?:py|cs|ts|tsx|js|dart|rs|go|sh|axaml|sql|md))\b"
)
_BACKTICK_TOKEN_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_./:-]{2,80})`")
_CAMEL_OR_SNAKE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9]{2,}[A-Z][a-zA-Z0-9]*|[a-z][a-z0-9]*_[a-z0-9_]{2,})\b"
)


def ensure_memory_links_schema(conn: sqlite3.Connection) -> None:
    """Ensure the ``kg_memory_links`` bridge table exists inside ``graph.db``."""
    was_in_tx = bool(conn.in_transaction)
    for stmt in MEMORY_LINKS_DDL:
        conn.execute(stmt)
    if not was_in_tx and conn.in_transaction:
        conn.commit()


def extract_code_mentions(text: str) -> tuple[list[str], list[str]]:
    """Extract candidate file paths and code symbols from free text."""
    if not text:
        return [], []
    paths: list[str] = []
    symbols: list[str] = []
    seen_p: set[str] = set()
    seen_s: set[str] = set()

    for m in _PATH_MENTION_RE.finditer(text):
        val = m.group(1).strip().lstrip("./")
        if val and val not in seen_p:
            seen_p.add(val)
            paths.append(val)

    for m in _BACKTICK_TOKEN_RE.finditer(text):
        tok = m.group(1).strip()
        if "/" in tok or "." in tok:
            cleaned = tok.lstrip("./")
            if cleaned and cleaned not in seen_p:
                seen_p.add(cleaned)
                paths.append(cleaned)
        elif len(tok) >= 3 and tok not in seen_s:
            seen_s.add(tok)
            symbols.append(tok)

    for m in _CAMEL_OR_SNAKE_RE.finditer(text):
        sym = m.group(1).strip()
        if sym and sym not in seen_s:
            seen_s.add(sym)
            symbols.append(sym)

    return paths[:30], symbols[:40]


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def link_memory_record(
    conn: sqlite3.Connection,
    episode_id: int,
    tier: str,
    text: str,
    *,
    scope: str | None = None,
    limit: int = 20,
) -> int:
    """Resolve file paths and symbols mentioned in ``text`` against ``kg_nodes`` and store links."""
    if episode_id <= 0 or not text:
        return 0
    ensure_memory_links_schema(conn)
    paths, symbols = extract_code_mentions(text)
    if not paths and not symbols:
        return 0

    matched: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    scope_filter = " AND scope = ?" if scope else ""
    scope_params: tuple[Any, ...] = (scope,) if scope else ()

    for rel_path in paths:
        like_pat = f"%{_escape_like(rel_path.lower())}"
        rows = conn.execute(
            f"""
            SELECT scope, node_id
            FROM kg_nodes
            WHERE (LOWER(COALESCE(source_key, '')) = ?
                   OR LOWER(COALESCE(source_key, '')) LIKE ? ESCAPE '\\'
                   OR LOWER(COALESCE(location, '')) LIKE ? ESCAPE '\\')
            {scope_filter}
            LIMIT 10;
            """,  # noqa: S608 - scope/record clauses are fixed SQL with bound values
            (rel_path.lower(), like_pat, like_pat, *scope_params),
        ).fetchall()
        for r in rows:
            pair = (str(r[0]), str(r[1]))
            if pair not in seen:
                seen.add(pair)
                matched.append(pair)

    for sym in symbols:
        rows = conn.execute(
            f"""
            SELECT scope, node_id
            FROM kg_nodes
            WHERE LOWER(label) = ?{scope_filter}
            LIMIT 10;
            """,  # noqa: S608 - scope/record clauses are fixed SQL with bound values
            (sym.lower(), *scope_params),
        ).fetchall()
        for r in rows:
            pair = (str(r[0]), str(r[1]))
            if pair not in seen:
                seen.add(pair)
                matched.append(pair)

    if not matched:
        return 0

    now_iso = datetime.now(timezone.utc).isoformat()
    was_in_tx = bool(conn.in_transaction)
    inserted = 0
    for sc, nid in matched[: max(1, min(limit, 50))]:
        conn.execute(
            """
            INSERT INTO kg_memory_links(episode_id, tier, scope, node_id, linked_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(episode_id, tier, scope, node_id) DO UPDATE SET
                linked_at = excluded.linked_at;
            """,
            (int(episode_id), tier, sc, nid, now_iso),
        )
        inserted += 1
    if not was_in_tx and conn.in_transaction:
        conn.commit()
    return inserted


def resolve_linked_nodes(
    conn: sqlite3.Connection,
    records: Sequence[tuple[int, str]],
    *,
    scope: str | None = None,
    query: str = "",
    limit: int = 20,
    allow_fts_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Return direct graph links for recalled records (optionally scoped to one repo), capped at ``min(limit, 20)``."""
    ensure_memory_links_schema(conn)
    cap = max(1, min(int(limit), 20))
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    if records:
        pair_clauses = " OR ".join("(l.episode_id = ? AND l.tier = ?)" for _ in records)
        pair_params: list[Any] = []
        for ep_id, tier in records:
            pair_params.extend([int(ep_id), str(tier)])

        scope_clause = ""
        if scope:
            scope_clause = " AND l.scope = ?"
            pair_params.append(scope)

        rows = conn.execute(
            f"""
            SELECT n.scope, n.node_id, n.label, n.kind, n.source_key, n.location, n.attrs_json,
                   l.episode_id, l.tier
            FROM kg_memory_links l
            JOIN kg_nodes n ON n.scope = l.scope AND n.node_id = l.node_id
            WHERE ({pair_clauses}){scope_clause}
            ORDER BY l.linked_at DESC, n.label ASC
            LIMIT ?;
            """,  # noqa: S608 - scope/record clauses are fixed SQL with bound values
            [*pair_params, cap],
        ).fetchall()
        for r in rows:
            key = (str(r[0]), str(r[1]))
            if key in seen:
                continue
            seen.add(key)
            results.append(
                {
                    "scope": str(r[0]),
                    "node_id": str(r[1]),
                    "label": str(r[2]),
                    "kind": str(r[3]),
                    "source_key": r[4],
                    "location": r[5],
                    "linked_episode_id": int(r[7]),
                    "linked_tier": str(r[8]),
                }
            )
            if len(results) >= cap:
                return results

    if allow_fts_fallback and len(results) < cap and query.strip():
        tokens = [t for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2]
        if tokens:
            fts_expr = " OR ".join(f'"{t}"*' for t in dict.fromkeys(tokens[:6]))
            fts_scope_clause = " AND scope = ?" if scope else ""
            fts_params: list[Any] = [fts_expr, *([scope] if scope else []), cap, cap]
            try:
                rows = conn.execute(
                    f"""
                    WITH hits AS (
                        SELECT scope, node_id, bm25(kg_nodes_fts) AS rank
                        FROM kg_nodes_fts
                        WHERE kg_nodes_fts MATCH ?{fts_scope_clause}
                        ORDER BY rank
                        LIMIT ?
                    )
                    SELECT n.scope, n.node_id, n.label, n.kind, n.source_key, n.location, n.attrs_json
                    FROM hits h
                    JOIN kg_nodes n ON n.scope = h.scope AND n.node_id = h.node_id
                    ORDER BY h.rank ASC, n.label ASC
                    LIMIT ?;
                    """,  # noqa: S608 - scope/record clauses are fixed SQL with bound values
                    fts_params,
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            for r in rows:
                key = (str(r[0]), str(r[1]))
                if key in seen:
                    continue
                seen.add(key)
                results.append(
                    {
                        "scope": str(r[0]),
                        "node_id": str(r[1]),
                        "label": str(r[2]),
                        "kind": str(r[3]),
                        "source_key": r[4],
                        "location": r[5],
                        "matched_by": "query",
                    }
                )
                if len(results) >= cap:
                    break

    return results
