"""Optional Graphify code-graph adapter for ngn-graph (requires ``ngn-graph[code]``)."""

from __future__ import annotations

import fnmatch
import hashlib
import os
import sqlite3
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from ..models import Confidence, Edge, IndexReport, Node
from ..store import ensure_schema, remove_source, replace_source, scope_counts, stale_sources

_GRAPHIFY_LOCK = threading.Lock()

DEFAULT_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {
        ".venv",
        "venv",
        "node_modules",
        "bin",
        "obj",
        ".git",
        "build",
        "dist",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "target",
        "artifacts",
        "graphify-out",
    }
)

DEFAULT_SECRET_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.crt",
)

_VALID_CONFIDENCES: frozenset[str] = frozenset({"EXTRACTED", "INFERRED", "AMBIGUOUS"})


def _require_graphify() -> tuple[Any, Any, Any]:
    try:
        from graphify import cache as g_cache
        from graphify import extract as g_extract
        from graphify import paths as g_paths
    except ImportError as exc:  # pragma: no cover - tested separately when [code] absent
        raise ImportError(
            "Install 'ngn-graph[code]' (graphifyy) to enable Graphify code extraction."
        ) from exc
    return g_extract, g_paths, g_cache


@contextmanager
def _redirect_graphify_out(cache_dir: Path, g_paths: Any, g_cache: Any) -> Iterator[Path]:
    """Serialize Graphify execution and redirect its global output dir outside the repo."""
    abs_cache = cache_dir.resolve()
    abs_cache.mkdir(parents=True, exist_ok=True)
    cache_str = str(abs_cache)

    with _GRAPHIFY_LOCK:
        prev_env = os.environ.get("GRAPHIFY_OUT")
        prev_paths_out = getattr(g_paths, "GRAPHIFY_OUT", "graphify-out")
        prev_cache_out = getattr(g_cache, "_GRAPHIFY_OUT", "graphify-out")
        os.environ["GRAPHIFY_OUT"] = cache_str
        g_paths.GRAPHIFY_OUT = cache_str
        g_cache._GRAPHIFY_OUT = cache_str
        try:
            yield abs_cache
        finally:
            if prev_env is None:
                os.environ.pop("GRAPHIFY_OUT", None)
            else:
                os.environ["GRAPHIFY_OUT"] = prev_env
            g_paths.GRAPHIFY_OUT = prev_paths_out
            g_cache._GRAPHIFY_OUT = prev_cache_out


def _normalize_rel_path(raw: str | Path, root: Path) -> str:
    """Normalize a repo path (relative or absolute) to a POSIX relative path under ``root``."""
    text = str(raw or "").strip()
    if not text:
        return ""
    candidate = Path(text)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(root).as_posix()
        except ValueError:
            return candidate.as_posix()
    return Path(text.replace("\\", "/")).as_posix().lstrip("./")


def _is_excluded(
    rel_posix: str,
    exclude_dirs: frozenset[str],
    secret_patterns: Sequence[str],
    extra_excludes: Sequence[str],
) -> bool:
    parts = [p for p in rel_posix.split("/") if p]
    if any(part in exclude_dirs for part in parts[:-1]):
        return True
    if parts and parts[-1] in exclude_dirs:
        return True
    name = parts[-1] if parts else rel_posix
    for pat in secret_patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
            return True
    for pat in extra_excludes:
        if pat in parts[:-1] or fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(rel_posix, pat):
            return True
    return False


def _matches_includes(rel_posix: str, includes: Sequence[str] | None) -> bool:
    if not includes:
        return True
    name = rel_posix.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatch(rel_posix, pat) or fnmatch.fnmatch(name, pat)
        for pat in includes
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _scoped_id(scope: str, raw_id: str) -> str:
    prefix = f"{scope}::"
    return raw_id if raw_id.startswith(prefix) else f"{prefix}{raw_id}"


def index_repo(
    conn: sqlite3.Connection,
    scope: str,
    root: str | Path,
    *,
    cache_dir: str | Path,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    max_file_bytes: int = 1_048_576,
    max_files: int = 20_000,
    force: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> IndexReport:
    """Incrementally index a code repository into ``ngn-graph`` using Graphify."""
    started = time.perf_counter()
    g_extract, g_paths, g_cache = _require_graphify()
    ensure_schema(conn)

    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise ValueError(f"Repository root is not a directory: {root_path}")

    cache_path = Path(cache_dir).resolve()
    extra_excludes = list(exclude or ())

    with _redirect_graphify_out(cache_path, g_paths, g_cache):
        raw_files = list(g_extract.collect_files(root_path, follow_symlinks=False, root=root_path))

    file_hashes: dict[str, str] = {}
    rel_to_abs: dict[str, Path] = {}
    for file_path in raw_files:
        try:
            resolved = Path(file_path).resolve()
            if not resolved.is_file():
                continue
            rel = resolved.relative_to(root_path).as_posix()
        except ValueError:
            continue
        if _is_excluded(rel, DEFAULT_EXCLUDE_DIRS, DEFAULT_SECRET_PATTERNS, extra_excludes):
            continue
        if not _matches_includes(rel, include):
            continue
        try:
            size = resolved.stat().st_size
        except OSError:
            continue
        if size <= 0 or size > max_file_bytes:
            continue
        file_hashes[rel] = _sha256_file(resolved)
        rel_to_abs[rel] = resolved
        if len(file_hashes) >= max_files:
            break

    changed_keys, removed_keys = stale_sources(conn, scope, file_hashes)
    if force:
        changed_keys = sorted(file_hashes.keys())
    unchanged_count = max(0, len(file_hashes) - len(changed_keys))

    if progress_cb is not None:
        progress_cb(
            {
                "stage": "collected",
                "scope": scope,
                "total_files": len(file_hashes),
                "changed": len(changed_keys),
                "removed": len(removed_keys),
            }
        )

    for key in removed_keys:
        remove_source(conn, scope, key)

    if changed_keys:
        changed_abs = [rel_to_abs[k] for k in changed_keys]
        with _redirect_graphify_out(cache_path, g_paths, g_cache) as abs_cache:
            extracted = g_extract.extract(
                changed_abs,
                cache_root=abs_cache,
                root=root_path,
                parallel=True,
            )

        raw_nodes = list(extracted.get("nodes") or [])
        raw_edges = list(extracted.get("edges") or [])

        nodes_by_source: dict[str, list[Node]] = defaultdict(list)
        node_source_lookup: dict[str, str] = {}
        shared_nodes: dict[str, Node] = {}
        changed_set = set(changed_keys)

        for rn in raw_nodes:
            raw_nid = str(rn.get("id") or "").strip()
            if not raw_nid:
                continue
            nid = _scoped_id(scope, raw_nid)
            label = str(rn.get("label") or raw_nid)
            kind = str(rn.get("file_type") or rn.get("kind") or "symbol")
            src_rel = _normalize_rel_path(str(rn.get("source_file") or ""), root_path)
            loc = rn.get("source_location")
            loc_str = str(loc) if loc is not None else None
            attrs = {
                k: v
                for k, v in rn.items()
                if k not in {"id", "label", "file_type", "kind", "source_file", "source_location"}
                and v is not None
            }

            if src_rel and src_rel in changed_set:
                node_obj = Node(
                    node_id=nid,
                    label=label,
                    kind=kind,
                    source_key=src_rel,
                    location=loc_str or src_rel,
                    attrs=attrs,
                )
                nodes_by_source[src_rel].append(node_obj)
                node_source_lookup[nid] = src_rel
            else:
                shared_nodes[nid] = Node(
                    node_id=nid,
                    label=label,
                    kind=kind,
                    source_key=None,
                    location=loc_str or (src_rel or None),
                    attrs=attrs,
                )

        edges_by_source: dict[str, list[Edge]] = defaultdict(list)
        referenced_shared_by_source: dict[str, set[str]] = defaultdict(set)

        for re_edge in raw_edges:
            raw_src = str(re_edge.get("source") or "").strip()
            raw_dst = str(re_edge.get("target") or "").strip()
            relation = str(re_edge.get("relation") or "references").strip()
            if not raw_src or not raw_dst or not relation:
                continue
            src_id = _scoped_id(scope, raw_src)
            dst_id = _scoped_id(scope, raw_dst)
            conf_raw = str(re_edge.get("confidence") or "EXTRACTED").upper()
            confidence: Confidence = (
                conf_raw if conf_raw in _VALID_CONFIDENCES else "INFERRED"  # type: ignore[assignment]
            )
            weight = float(re_edge.get("weight", 1.0) or 1.0)
            src_rel = _normalize_rel_path(str(re_edge.get("source_file") or ""), root_path)
            if src_rel not in changed_set:
                src_rel = node_source_lookup.get(src_id, "")
            if src_rel not in changed_set:
                src_rel = node_source_lookup.get(dst_id, "")
            if src_rel not in changed_set:
                continue

            attrs = {
                k: v
                for k, v in re_edge.items()
                if k
                not in {
                    "source",
                    "target",
                    "relation",
                    "confidence",
                    "weight",
                    "source_file",
                }
                and v is not None
            }
            edges_by_source[src_rel].append(
                Edge(
                    src=src_id,
                    dst=dst_id,
                    relation=relation,
                    confidence=confidence,
                    weight=weight,
                    source_key=src_rel,
                    attrs=attrs,
                )
            )
            if src_id in shared_nodes:
                referenced_shared_by_source[src_rel].add(src_id)
            if dst_id in shared_nodes:
                referenced_shared_by_source[src_rel].add(dst_id)

        for key in changed_keys:
            source_nodes = list(nodes_by_source.get(key, ()))
            for shared_id in referenced_shared_by_source.get(key, ()):
                source_nodes.append(shared_nodes[shared_id])
            source_edges = list(edges_by_source.get(key, ()))
            replace_source(conn, scope, key, file_hashes[key], source_nodes, source_edges)

    counts = scope_counts(conn, scope)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if progress_cb is not None:
        progress_cb(
            {
                "stage": "completed",
                "scope": scope,
                "changed": len(changed_keys),
                "removed": len(removed_keys),
                "unchanged": unchanged_count,
                "nodes_count": counts["nodes"],
                "edges_count": counts["edges"],
                "elapsed_ms": round(elapsed_ms, 2),
            }
        )

    return IndexReport(
        scope=scope,
        root=str(root_path),
        total_files=len(file_hashes),
        changed=len(changed_keys),
        removed=len(removed_keys),
        unchanged=unchanged_count,
        nodes_count=counts["nodes"],
        edges_count=counts["edges"],
        elapsed_ms=elapsed_ms,
    )


def export_repo_html(
    conn: sqlite3.Connection,
    scope: str,
    output_path: str | Path,
    *,
    node_limit: int = 800,
) -> Path:
    """Export the indexed code graph for ``scope`` as an interactive HTML file."""
    ensure_schema(conn)
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    node_rows = conn.execute(
        """
        SELECT node_id, label, kind, COALESCE(source_key, 'shared'), COALESCE(location, '')
        FROM kg_nodes
        WHERE scope = ?
        ORDER BY label ASC
        LIMIT ?;
        """,
        (scope, max(10, int(node_limit))),
    ).fetchall()

    try:
        import networkx as nx
        from graphify import export as g_export

        graph = nx.Graph()
        communities: dict[int, list[str]] = defaultdict(list)
        community_labels: dict[int, str] = {}
        group_ids: dict[str, int] = {}

        included: set[str] = set()
        for row in node_rows:
            nid, label, kind, src_key, loc = str(row[0]), str(row[1]), str(row[2]), str(row[3]), str(row[4])
            top_group = src_key.split("/", 1)[0] if "/" in src_key else src_key
            cid = group_ids.setdefault(top_group, len(group_ids))
            community_labels[cid] = top_group
            communities[cid].append(nid)
            included.add(nid)
            graph.add_node(nid, label=label, file_type=kind, source_file=src_key, source_location=loc)

        edge_rows = conn.execute(
            "SELECT src, dst, relation, confidence, weight FROM kg_edges WHERE scope = ?",
            (scope,),
        ).fetchall()
        for erow in edge_rows:
            s_id, d_id = str(erow[0]), str(erow[1])
            if s_id in included and d_id in included:
                graph.add_edge(
                    s_id,
                    d_id,
                    relation=str(erow[2]),
                    confidence=str(erow[3]),
                    weight=float(erow[4]),
                )

        if graph.number_of_nodes() > 0:
            ok = g_export.to_html(
                graph,
                dict(communities),
                str(out),
                community_labels=community_labels,
                node_limit=max(10, int(node_limit)),
            )
            if ok and out.exists():
                return out
    except Exception:
        pass

    # Self-contained offline fallback HTML summary when graph is empty or exporter unavailable.
    import html as _html

    items_html = "\n".join(
        f"<li><code>{_html.escape(str(r[2]))}</code> <strong>{_html.escape(str(r[1]))}</strong> "
        f"({ _html.escape(str(r[4] or r[3])) })</li>"
        for r in node_rows
    )
    out.write_text(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Code Graph ({_html.escape(scope)})</title>
<style>body{{font-family:sans-serif;background:#14141c;color:#e6e6f0;padding:24px}}code{{color:#4f8ef7}}</style>
</head><body><h1>Code Graph ({_html.escape(scope)})</h1><p>Nodes shown: {len(node_rows)}</p><ul>{items_html}</ul></body></html>""",
        encoding="utf-8",
    )
    return out
