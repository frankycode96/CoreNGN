"""Compact LLM context packing from ngn-graph queries."""

from __future__ import annotations

import sqlite3
from typing import Any

from .query import impact, neighbors, search


def context_pack(
    conn: sqlite3.Connection,
    scope: str,
    query: str,
    budget_chars: int = 6000,
    max_seeds: int = 8,
) -> dict[str, Any]:
    """Assemble a concise graph context block capped strictly at ``budget_chars``."""
    cap = max(200, int(budget_chars))
    seeds = search(conn, scope, query, limit=max(1, min(int(max_seeds), 20)))

    if not seeds:
        empty_text = f"# Code Graph Context ({scope})\nQuery: {query}\nNo matching graph symbols found."
        return {
            "scope": scope,
            "query": query,
            "text": empty_text[:cap],
            "char_count": min(len(empty_text), cap),
            "nodes": [],
            "edges": [],
        }

    lines: list[str] = [f"# Knowledge Graph Context ({scope})", f"Query: {query}", ""]
    collected_nodes: dict[str, dict[str, Any]] = {}
    collected_edges: dict[tuple[str, str, str], dict[str, Any]] = {}

    for seed in seeds:
        nid = seed["node_id"]
        collected_nodes[nid] = seed
        loc = seed.get("location") or seed.get("source_key") or "-"
        seed_header = f"## {seed['label']} [{seed['kind']}] @ {loc} ({nid})"

        nb = neighbors(conn, scope, nid, depth=1, direction="both", limit=24)
        imp = impact(conn, scope, nid, max_depth=2, limit=8)

        node_lookup = {n["node_id"]: n for n in [seed, *nb["nodes"]]}
        block_lines = [seed_header]

        for edge in nb["edges"][:10]:
            ekey = (edge["src"], edge["dst"], edge["relation"])
            collected_edges[ekey] = edge
            if edge["src"] == nid:
                peer = node_lookup.get(edge["dst"], {})
                peer_name = peer.get("label", edge["dst"])
                if edge["dst"] in node_lookup:
                    collected_nodes[edge["dst"]] = node_lookup[edge["dst"]]
                block_lines.append(f"  - out --[{edge['relation']}]--> {peer_name} ({edge['dst']})")
            elif edge["dst"] == nid:
                peer = node_lookup.get(edge["src"], {})
                peer_name = peer.get("label", edge["src"])
                if edge["src"] in node_lookup:
                    collected_nodes[edge["src"]] = node_lookup[edge["src"]]
                block_lines.append(f"  - in  <--[{edge['relation']}]-- {peer_name} ({edge['src']})")

        if imp["items"]:
            imp_labels = ", ".join(
                f"{item['node']['label']}(d{item['depth']})" for item in imp["items"][:6]
            )
            block_lines.append(f"  - impact({imp['total']}): {imp_labels}")

        candidate = "\n".join([*lines, *block_lines, ""])
        if len(candidate) <= cap:
            lines.extend(block_lines)
            lines.append("")
        elif len("\n".join(lines)) + len(seed_header) + 2 <= cap:
            lines.append(seed_header)
            lines.append("")
            break
        else:
            break

    text = "\n".join(lines).rstrip()
    if len(text) > cap:
        text = text[:cap]

    return {
        "scope": scope,
        "query": query,
        "text": text,
        "char_count": len(text),
        "nodes": list(collected_nodes.values()),
        "edges": list(collected_edges.values()),
    }
