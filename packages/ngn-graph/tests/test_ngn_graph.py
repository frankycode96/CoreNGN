"""Unit and Graphify-adapter tests for ngn-graph."""

from __future__ import annotations

import importlib.util
import sqlite3
from pathlib import Path

import pytest

from ngn_graph import (
    Edge,
    Node,
    context_pack,
    drop_scope,
    ensure_schema,
    hubs,
    impact,
    neighbors,
    remove_source,
    replace_source,
    scope_counts,
    search,
    shortest_path,
    stale_sources,
)


def _open_mem_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    ensure_schema(conn)
    return conn


def test_schema_and_incremental_replace_remove_with_shared_gc() -> None:
    conn = _open_mem_db()
    ensure_schema(conn)  # idempotent

    replace_source(
        conn,
        "s1",
        "a.py",
        "hash_a1",
        nodes=[
            Node("n:a", "AlphaFunc", "function", source_key="a.py", location="a.py:1"),
            Node("shared:ext", "ExternalLib", "module", source_key=None),
        ],
        edges=[Edge("n:a", "shared:ext", "imports", confidence="EXTRACTED", source_key="a.py")],
    )
    replace_source(
        conn,
        "s1",
        "b.py",
        "hash_b1",
        nodes=[
            Node("n:b", "BetaCaller", "function", source_key="b.py", location="b.py:5"),
            Node("shared:ext", "ExternalLib", "module", source_key=None),
        ],
        edges=[
            Edge("n:b", "n:a", "calls", confidence="EXTRACTED", source_key="b.py"),
            Edge("n:b", "shared:ext", "imports", confidence="EXTRACTED", source_key="b.py"),
        ],
    )

    assert scope_counts(conn, "s1") == {"sources": 2, "nodes": 3, "edges": 3}

    changed, removed = stale_sources(conn, "s1", {"a.py": "hash_a2", "c.py": "hash_c1"})
    assert changed == ["a.py", "c.py"]
    assert removed == ["b.py"]

    # Removing b.py removes n:b, but shared:ext stays because a.py still references it.
    remove_source(conn, "s1", "b.py")
    assert scope_counts(conn, "s1") == {"sources": 1, "nodes": 2, "edges": 1}

    # Removing a.py now orphan-collects shared:ext as well.
    remove_source(conn, "s1", "a.py")
    assert scope_counts(conn, "s1") == {"sources": 0, "nodes": 0, "edges": 0}


def test_search_neighbors_shortest_path_impact_cycles_and_context_pack() -> None:
    conn = _open_mem_db()
    replace_source(
        conn,
        "repo",
        "mod.py",
        "h1",
        nodes=[
            Node("n:health", "/health", "endpoint", source_key="mod.py", location="mod.py:10"),
            Node("n:srv", "BackendServer", "class", source_key="mod.py", location="mod.py:20"),
            Node("n:pool", "SQLiteWALPool", "class", source_key="mod.py", location="mod.py:30"),
            Node("n:cli", "ClientManager", "class", source_key="mod.py", location="mod.py:40"),
        ],
        edges=[
            Edge("n:cli", "n:health", "calls", source_key="mod.py"),
            Edge("n:health", "n:srv", "dispatches_to", source_key="mod.py"),
            Edge("n:srv", "n:pool", "uses", source_key="mod.py"),
            # Cycle edge srv <-> health to test loop guard
            Edge("n:pool", "n:health", "references", source_key="mod.py"),
        ],
    )

    # FTS5 search + punctuation LIKE fallback (/health)
    assert any(r["node_id"] == "n:pool" for r in search(conn, "repo", "SQLiteWALPool"))
    assert any(r["node_id"] == "n:health" for r in search(conn, "repo", "/health"))

    # Neighbors out & in & both
    nb_out = neighbors(conn, "repo", "n:srv", depth=1, direction="out")
    assert {n["node_id"] for n in nb_out["nodes"]} == {"n:pool"}
    nb_in = neighbors(conn, "repo", "n:srv", depth=1, direction="in")
    assert {n["node_id"] for n in nb_in["nodes"]} == {"n:health"}

    # Shortest path across cycle: undirected takes shortcut via n:pool -> n:health (depth=2)
    path_undirected = shortest_path(conn, "repo", "n:cli", "n:pool", max_depth=6, directed=False)
    assert path_undirected["found"] is True
    assert path_undirected["depth"] == 2
    assert [n["node_id"] for n in path_undirected["nodes"]] == ["n:cli", "n:health", "n:pool"]

    # Directed shortest path follows outgoing edges (depth=3)
    path = shortest_path(conn, "repo", "n:cli", "n:pool", max_depth=6, directed=True)
    assert path["found"] is True
    assert path["depth"] == 3
    assert [n["node_id"] for n in path["nodes"]] == ["n:cli", "n:health", "n:srv", "n:pool"]

    # Impact blast radius (cycle-safe)
    imp = impact(conn, "repo", "n:pool", max_depth=4)
    impacted_ids = {item["node"]["node_id"] for item in imp["items"]}
    assert {"n:srv", "n:health", "n:cli"}.issubset(impacted_ids)

    # Hubs & budget-capped context_pack
    top_hubs = hubs(conn, "repo", limit=2)
    assert top_hubs[0]["node"]["node_id"] == "n:health"

    ctx = context_pack(conn, "repo", "SQLiteWALPool", budget_chars=300)
    assert 0 < ctx["char_count"] <= 300
    assert len(ctx["text"]) <= 300

    drop_scope(conn, "repo")
    assert scope_counts(conn, "repo") == {"sources": 0, "nodes": 0, "edges": 0}


@pytest.mark.skipif(
    importlib.util.find_spec("graphify") is None,
    reason="graphifyy optional [code] extra is not installed",
)
def test_graphify_adapter_incremental_and_no_repo_pollution(tmp_path: Path) -> None:
    from ngn_graph.adapters.graphify import export_repo_html, index_repo

    repo = tmp_path / "mini_repo"
    (repo / "py_pkg").mkdir(parents=True)
    (repo / "cs_app").mkdir(parents=True)
    (repo / ".venv" / "lib").mkdir(parents=True)

    (repo / "py_pkg" / "core.py").write_text(
        "class WALPool:\n    def query(self) -> int:\n        return 42\n",
        encoding="utf-8",
    )
    (repo / "py_pkg" / "service.py").write_text(
        "from py_pkg.core import WALPool\n\ndef handle_request() -> int:\n    return WALPool().query()\n",
        encoding="utf-8",
    )
    (repo / "cs_app" / "Program.cs").write_text(
        "namespace Demo { public class BackendClient { public int Run() => 1; } }\n",
        encoding="utf-8",
    )
    # Secrets & excluded venv files must NEVER enter the graph
    (repo / ".env").write_text("SECRET_TOKEN=do_not_index_me\n", encoding="utf-8")
    (repo / ".venv" / "lib" / "ignored_secret.py").write_text(
        "class IgnoredVenvClass: pass\n", encoding="utf-8"
    )

    cache_dir = tmp_path / "external_cache"
    conn = sqlite3.connect(str(tmp_path / "graph.db"))

    report1 = index_repo(conn, "mini", repo, cache_dir=cache_dir)
    assert report1.total_files == 3
    assert report1.changed == 3
    assert report1.removed == 0
    assert report1.nodes_count >= 4
    assert not (repo / "graphify-out").exists()
    assert search(conn, "mini", "IgnoredVenvClass") == []
    assert search(conn, "mini", "SECRET_TOKEN") == []
    assert any("WALPool" in n["label"] for n in search(conn, "mini", "WALPool"))
    assert any("BackendClient" in n["label"] for n in search(conn, "mini", "BackendClient"))

    # Modify exactly 1 file -> incremental index processes changed == 1
    (repo / "py_pkg" / "service.py").write_text(
        "from py_pkg.core import WALPool\n\ndef handle_request() -> int:\n    return WALPool().query() + 1\n",
        encoding="utf-8",
    )
    report2 = index_repo(conn, "mini", repo, cache_dir=cache_dir)
    assert report2.changed == 1
    assert report2.unchanged == 2
    assert report2.removed == 0
    assert not (repo / "graphify-out").exists()

    html_out = export_repo_html(conn, "mini", tmp_path / "out.html")
    assert html_out.exists() and html_out.stat().st_size > 100
    conn.close()
