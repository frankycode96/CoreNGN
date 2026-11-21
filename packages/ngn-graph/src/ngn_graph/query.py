"""Recursive CTE graph query operations for ngn-graph."""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Sequence

DEFAULT_IMPACT_RELATIONS: tuple[str, ...] = (
    "calls",
    "imports",
    "inherits",
    "uses",
    "references",
    "dispatches_to",
    "cites",
    "cites_inline",
    "supported_by",
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _parse_attrs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except (TypeError, ValueError):
        return {}


def _row_to_node_dict(row: Any) -> dict[str, Any]:
    return {
        "node_id": str(row[0]),
        "label": str(row[1]),
        "kind": str(row[2]),
        "source_key": row[3],
        "location": row[4],
        "attrs": _parse_attrs(row[5]),
    }


def _row_to_edge_dict(row: Any) -> dict[str, Any]:
    return {
        "src": str(row[0]),
        "dst": str(row[1]),
        "relation": str(row[2]),
        "confidence": str(row[3]),
        "weight": float(row[4]),
        "source_key": row[5],
        "attrs": _parse_attrs(row[6]),
    }


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def get_node(conn: sqlite3.Connection, scope: str, node_id: str) -> dict[str, Any] | None:
    """Fetch a single node by ``(scope, node_id)``."""
    row = conn.execute(
        """
        SELECT node_id, label, kind, source_key, location, attrs_json
        FROM kg_nodes
        WHERE scope = ? AND node_id = ?;
        """,
        (scope, node_id),
    ).fetchone()
    return _row_to_node_dict(row) if row is not None else None


def search(
    conn: sqlite3.Connection,
    scope: str,
    text: str,
    limit: int = 20,
    kind: str | None = None,
) -> list[dict[str, Any]]:
    """Search graph nodes via FTS5 prefix tokens with parameterized LIKE fallback."""
    capped_limit = max(1, min(int(limit), 200))
    cleaned = (text or "").strip()
    if not cleaned:
        params: list[Any] = [scope]
        kind_clause = ""
        if kind:
            kind_clause = " AND kind = ?"
            params.append(kind)
        params.append(capped_limit)
        rows = conn.execute(
            f"""
            SELECT node_id, label, kind, source_key, location, attrs_json
            FROM kg_nodes
            WHERE scope = ?{kind_clause}
            ORDER BY label ASC, node_id ASC
            LIMIT ?;
            """,
            params,
        ).fetchall()
        return [_row_to_node_dict(r) for r in rows]

    tokens = list(dict.fromkeys(_FTS_TOKEN_RE.findall(cleaned)))
    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _run_fts(match_expr: str) -> None:
        if len(results) >= capped_limit:
            return
        params_fts: list[Any] = [match_expr, scope]
        kind_clause = ""
        if kind:
            kind_clause = " AND n.kind = ?"
            params_fts.append(kind)
        params_fts.append(capped_limit)
        try:
            rows = conn.execute(
                f"""
                WITH ranked AS (
                    SELECT node_id, bm25(kg_nodes_fts) AS rank
                    FROM kg_nodes_fts
                    WHERE kg_nodes_fts MATCH ? AND scope = ?
                    ORDER BY rank
                    LIMIT ?
                )
                SELECT n.node_id, n.label, n.kind, n.source_key, n.location, n.attrs_json
                FROM ranked r
                JOIN kg_nodes n ON n.scope = ? AND n.node_id = r.node_id
                WHERE 1=1{kind_clause}
                ORDER BY r.rank ASC, n.label ASC;
                """,
                [match_expr, scope, capped_limit, scope, *([kind] if kind else [])],
            ).fetchall()
        except sqlite3.OperationalError:
            return
        for row in rows:
            item = _row_to_node_dict(row)
            if item["node_id"] not in seen_ids:
                seen_ids.add(item["node_id"])
                results.append(item)
                if len(results) >= capped_limit:
                    break

    if tokens:
        and_expr = " AND ".join(f'"{tok}"*' for tok in tokens)
        _run_fts(and_expr)
        if len(results) < capped_limit and len(tokens) > 1:
            or_expr = " OR ".join(f'"{tok}"*' for tok in tokens)
            _run_fts(or_expr)

    if len(results) < capped_limit:
        pattern = f"%{_escape_like(cleaned.lower())}%"
        params_like: list[Any] = [scope]
        kind_clause = ""
        if kind:
            kind_clause = " AND kind = ?"
            params_like.append(kind)
        params_like.extend([pattern, pattern, pattern, capped_limit])
        rows = conn.execute(
            f"""
            SELECT node_id, label, kind, source_key, location, attrs_json
            FROM kg_nodes
            WHERE scope = ?{kind_clause}
              AND (
                LOWER(label) LIKE ? ESCAPE '\\'
                OR LOWER(node_id) LIKE ? ESCAPE '\\'
                OR LOWER(COALESCE(location, '')) LIKE ? ESCAPE '\\'
              )
            ORDER BY CASE WHEN LOWER(label) = ? THEN 0 ELSE 1 END, LENGTH(label) ASC, label ASC
            LIMIT ?;
            """,
            [*params_like[:-1], cleaned.lower(), capped_limit],
        ).fetchall()
        for row in rows:
            item = _row_to_node_dict(row)
            if item["node_id"] not in seen_ids:
                seen_ids.add(item["node_id"])
                results.append(item)
                if len(results) >= capped_limit:
                    break

    return results


def neighbors(
    conn: sqlite3.Connection,
    scope: str,
    node_id: str,
    depth: int = 1,
    direction: str = "both",
    relations: Sequence[str] | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Return bounded k-hop neighbor nodes and connecting edges via a recursive CTE."""
    max_depth = max(1, min(int(depth), 6))
    capped_limit = max(1, min(int(limit), 500))
    dir_norm = direction.lower().strip()
    if dir_norm not in ("out", "in", "both"):
        raise ValueError(f"Unsupported direction {direction!r}; expected 'out', 'in', or 'both'.")

    root_node = get_node(conn, scope, node_id)
    if root_node is None:
        return {"node": None, "nodes": [], "edges": []}

    rel_list = [str(r) for r in relations if str(r).strip()] if relations else []
    rel_clause = ""
    if rel_list:
        placeholders = ",".join("?" for _ in rel_list)
        rel_clause = f" AND relation IN ({placeholders})"

    branches: list[str] = []
    branch_params: list[Any] = []
    if dir_norm in ("out", "both"):
        branches.append(f"SELECT src AS from_id, dst AS to_id FROM kg_edges WHERE scope = ?{rel_clause}")
        branch_params.extend([scope, *rel_list])
    if dir_norm in ("in", "both"):
        branches.append(f"SELECT dst AS from_id, src AS to_id FROM kg_edges WHERE scope = ?{rel_clause}")
        branch_params.extend([scope, *rel_list])
    step_sql = "\nUNION ALL\n".join(branches)

    cte_sql = f"""
        WITH RECURSIVE
        step(from_id, to_id) AS (
            {step_sql}
        ),
        walk(nid, hop, visited) AS (
            SELECT ?, 0, '|' || ? || '|'
            UNION ALL
            SELECT s.to_id, w.hop + 1, w.visited || s.to_id || '|'
            FROM walk w
            JOIN step s ON s.from_id = w.nid
            WHERE w.hop < ?
              AND INSTR(w.visited, '|' || s.to_id || '|') = 0
        ),
        nearest AS (
            SELECT nid, MIN(hop) AS min_hop
            FROM walk
            WHERE hop > 0
            GROUP BY nid
            ORDER BY min_hop ASC, nid ASC
            LIMIT ?
        )
        SELECT n.node_id, n.label, n.kind, n.source_key, n.location, n.attrs_json, nr.min_hop
        FROM nearest nr
        JOIN kg_nodes n ON n.scope = ? AND n.node_id = nr.nid
        ORDER BY nr.min_hop ASC, n.label ASC;
    """
    node_rows = conn.execute(
        cte_sql,
        [*branch_params, node_id, node_id, max_depth, capped_limit, scope],
    ).fetchall()

    neighbor_nodes: list[dict[str, Any]] = []
    included_ids: list[str] = [node_id]
    for row in node_rows:
        nd = _row_to_node_dict(row[:6])
        nd["hop"] = int(row[6])
        neighbor_nodes.append(nd)
        included_ids.append(nd["node_id"])

    id_placeholders = ",".join("?" for _ in included_ids)
    edge_sql = f"""
        SELECT src, dst, relation, confidence, weight, source_key, attrs_json
        FROM kg_edges
        WHERE scope = ?
          AND src IN ({id_placeholders})
          AND dst IN ({id_placeholders})
          {rel_clause}
        ORDER BY weight DESC, src ASC, dst ASC, relation ASC
        LIMIT ?;
    """
    edge_params: list[Any] = [scope, *included_ids, *included_ids, *rel_list, capped_limit * 2]
    edge_rows = conn.execute(edge_sql, edge_params).fetchall()
    edges = [_row_to_edge_dict(r) for r in edge_rows]

    if dir_norm == "out" and max_depth == 1:
        edges = [e for e in edges if e["src"] == node_id]
    elif dir_norm == "in" and max_depth == 1:
        edges = [e for e in edges if e["dst"] == node_id]

    return {
        "node": root_node,
        "nodes": neighbor_nodes,
        "edges": edges,
    }


def shortest_path(
    conn: sqlite3.Connection,
    scope: str,
    src: str,
    dst: str,
    max_depth: int = 6,
    directed: bool = False,
) -> dict[str, Any]:
    """Find a bounded shortest path between two nodes using a recursive BFS CTE."""
    capped_depth = max(1, min(int(max_depth), 10))
    src_node = get_node(conn, scope, src)
    dst_node = get_node(conn, scope, dst)
    if src_node is None or dst_node is None:
        return {"found": False, "src": src, "dst": dst, "depth": 0, "nodes": [], "edges": []}

    if src == dst:
        return {
            "found": True,
            "src": src,
            "dst": dst,
            "depth": 0,
            "nodes": [src_node],
            "edges": [],
        }

    step_branches = [
        """
        SELECT src AS from_id, dst AS next_id,
               src AS e_src, dst AS e_dst, relation AS e_rel,
               confidence AS e_conf, weight AS e_weight,
               source_key AS e_sk, attrs_json AS e_attrs,
               'out' AS e_dir
        FROM kg_edges WHERE scope = ?
        """
    ]
    step_params: list[Any] = [scope]
    if not directed:
        step_branches.append(
            """
            SELECT dst AS from_id, src AS next_id,
                   src AS e_src, dst AS e_dst, relation AS e_rel,
                   confidence AS e_conf, weight AS e_weight,
                   source_key AS e_sk, attrs_json AS e_attrs,
                   'in' AS e_dir
            FROM kg_edges WHERE scope = ?
            """
        )
        step_params.append(scope)
    step_sql = "\nUNION ALL\n".join(step_branches)

    bfs_sql = f"""
        WITH RECURSIVE
        step(from_id, next_id, e_src, e_dst, e_rel, e_conf, e_weight, e_sk, e_attrs, e_dir) AS (
            {step_sql}
        ),
        bfs(curr_id, path_nodes, path_edges, depth) AS (
            SELECT ?, '|' || ? || '|', '[]', 0
            UNION ALL
            SELECT
                s.next_id,
                b.path_nodes || s.next_id || '|',
                json_insert(
                    b.path_edges,
                    '$[#]',
                    json_object(
                        'src', s.e_src,
                        'dst', s.e_dst,
                        'relation', s.e_rel,
                        'confidence', s.e_conf,
                        'weight', s.e_weight,
                        'source_key', s.e_sk,
                        'direction', s.e_dir
                    )
                ),
                b.depth + 1
            FROM bfs b
            JOIN step s ON s.from_id = b.curr_id
            WHERE b.depth < ?
              AND b.curr_id != ?
              AND INSTR(b.path_nodes, '|' || s.next_id || '|') = 0
            LIMIT 8000
        )
        SELECT path_nodes, path_edges, depth
        FROM bfs
        WHERE curr_id = ?
        ORDER BY depth ASC
        LIMIT 1;
    """
    row = conn.execute(
        bfs_sql,
        [*step_params, src, src, capped_depth, dst, dst],
    ).fetchone()
    if row is None:
        return {"found": False, "src": src, "dst": dst, "depth": 0, "nodes": [], "edges": []}

    node_ids = [part for part in str(row[0]).split("|") if part]
    raw_edges = json.loads(str(row[1]))
    depth_val = int(row[2])

    placeholders = ",".join("?" for _ in node_ids)
    rows = conn.execute(
        f"""
        SELECT node_id, label, kind, source_key, location, attrs_json
        FROM kg_nodes
        WHERE scope = ? AND node_id IN ({placeholders});
        """,
        [scope, *node_ids],
    ).fetchall()
    node_map = {str(r[0]): _row_to_node_dict(r) for r in rows}
    ordered_nodes = [node_map[nid] for nid in node_ids if nid in node_map]

    return {
        "found": True,
        "src": src,
        "dst": dst,
        "depth": depth_val,
        "nodes": ordered_nodes,
        "edges": raw_edges,
    }


def impact(
    conn: sqlite3.Connection,
    scope: str,
    node_id: str,
    max_depth: int = 4,
    relations: Sequence[str] | None = None,
    limit: int = 200,
) -> dict[str, Any]:
    """Compute transitive reverse-dependency blast radius for ``node_id``."""
    target = get_node(conn, scope, node_id)
    if target is None:
        return {"target": None, "items": [], "total": 0}

    capped_depth = max(1, min(int(max_depth), 8))
    capped_limit = max(1, min(int(limit), 500))
    rel_list = list(relations) if relations else list(DEFAULT_IMPACT_RELATIONS)
    placeholders = ",".join("?" for _ in rel_list)

    sql = f"""
        WITH RECURSIVE
        rev(dependent_id, target_id, relation, hop, visited) AS (
            SELECT e.src, e.dst, e.relation, 1, '|' || e.dst || '|' || e.src || '|'
            FROM kg_edges e
            WHERE e.scope = ?
              AND e.dst = ?
              AND e.relation IN ({placeholders})
            UNION ALL
            SELECT e.src, e.dst, e.relation, r.hop + 1, r.visited || e.src || '|'
            FROM rev r
            JOIN kg_edges e ON e.scope = ? AND e.dst = r.dependent_id
            WHERE r.hop < ?
              AND e.relation IN ({placeholders})
              AND INSTR(r.visited, '|' || e.src || '|') = 0
        ),
        dedup AS (
            SELECT dependent_id, MIN(hop) AS min_hop
            FROM rev
            GROUP BY dependent_id
        ),
        ranked AS (
            SELECT
                d.dependent_id,
                d.min_hop,
                MIN(r.relation) AS via_relation,
                MIN(r.target_id) AS via_node
            FROM dedup d
            JOIN rev r ON r.dependent_id = d.dependent_id AND r.hop = d.min_hop
            GROUP BY d.dependent_id, d.min_hop
            ORDER BY d.min_hop ASC, d.dependent_id ASC
            LIMIT ?
        )
        SELECT n.node_id, n.label, n.kind, n.source_key, n.location, n.attrs_json,
               rk.min_hop, rk.via_relation, rk.via_node
        FROM ranked rk
        JOIN kg_nodes n ON n.scope = ? AND n.node_id = rk.dependent_id
        ORDER BY rk.min_hop ASC, n.label ASC;
    """
    params: list[Any] = [scope, node_id, *rel_list, scope, capped_depth, *rel_list, capped_limit, scope]
    rows = conn.execute(sql, params).fetchall()
    items = [
        {
            "node": _row_to_node_dict(r[:6]),
            "depth": int(r[6]),
            "via_relation": str(r[7]),
            "via_node": str(r[8]),
        }
        for r in rows
    ]
    return {
        "target": target,
        "items": items,
        "total": len(items),
    }


def hubs(conn: sqlite3.Connection, scope: str, limit: int = 20) -> list[dict[str, Any]]:
    """Return the highest-degree hub nodes within ``scope`` via CTE degree aggregation."""
    capped_limit = max(1, min(int(limit), 200))
    rows = conn.execute(
        """
        WITH deg AS (
            SELECT node_id,
                   SUM(out_deg) AS out_degree,
                   SUM(in_deg) AS in_degree
            FROM (
                SELECT src AS node_id, 1 AS out_deg, 0 AS in_deg FROM kg_edges WHERE scope = ?
                UNION ALL
                SELECT dst AS node_id, 0 AS out_deg, 1 AS in_deg FROM kg_edges WHERE scope = ?
            )
            GROUP BY node_id
        )
        SELECT n.node_id, n.label, n.kind, n.source_key, n.location, n.attrs_json,
               d.in_degree, d.out_degree, (d.in_degree + d.out_degree) AS total_degree
        FROM deg d
        JOIN kg_nodes n ON n.scope = ? AND n.node_id = d.node_id
        ORDER BY total_degree DESC, d.in_degree DESC, n.label ASC
        LIMIT ?;
        """,
        (scope, scope, scope, capped_limit),
    ).fetchall()
    return [
        {
            "node": _row_to_node_dict(r[:6]),
            "in_degree": int(r[6]),
            "out_degree": int(r[7]),
            "total_degree": int(r[8]),
        }
        for r in rows
    ]
