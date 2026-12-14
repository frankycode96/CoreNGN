"""Background code-graph indexing and query service backed by ``ngn-graph`` and SQLite WAL."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import subprocess
import threading
import uuid
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path, PurePath
from typing import Any

from corengn_kernel.storage import SQLiteWALPool
from ngn_graph import (
    context_pack,
    drop_scope,
    ensure_schema,
    hubs,
    impact,
    neighbors,
    search,
    shortest_path,
)
from ngn_graph.adapters.graphify import export_repo_html, index_repo

from .memory_links import (
    ensure_memory_links_schema,
    link_memory_record,
    resolve_linked_nodes,
)

logger = logging.getLogger(__name__)

ENV_GRAPH_DB = "CORENGN_GRAPH_DB"
ENV_GRAPH_ROOTS = "CORENGN_GRAPH_ROOTS"
ENV_GRAPH_CACHE_DIR = "CORENGN_GRAPH_CACHE_DIR"
ENV_GRAPH_HTML_DIR = "CORENGN_GRAPH_HTML_DIR"

NO_GRAPH_ROOTS_CONFIGURED = (
    "No graph roots configured. Set CORENGN_GRAPH_ROOTS in the daemon environment and restart the daemon."
)

SCOPES_DDL = """
CREATE TABLE IF NOT EXISTS kg_scopes (
    scope TEXT PRIMARY KEY,
    root TEXT NOT NULL UNIQUE,
    branch TEXT NOT NULL DEFAULT '',
    indexed_at TEXT,
    index_started_at TEXT,
    files_count INTEGER NOT NULL DEFAULT 0,
    nodes_count INTEGER NOT NULL DEFAULT 0,
    edges_count INTEGER NOT NULL DEFAULT 0
);
"""


class GraphValidationError(Exception):
    """Domain validation error carrying an HTTP status code and sanitized detail."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail


def _detect_git_root_and_branch(path: Path) -> tuple[Path, str]:
    """Return ``(git_toplevel, branch)`` if ``path`` is inside a Git repo, else ``(path, '')``."""
    try:
        top = subprocess.run(  # noqa: S603 - fixed Git command; path is the value of -C
            ["git", "-C", str(path), "rev-parse", "--show-toplevel"],  # noqa: S607 - host Git via PATH
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        root_dir = Path(top.stdout.strip()).resolve() if top.returncode == 0 and top.stdout.strip() else path
        br = subprocess.run(  # noqa: S603 - fixed Git command; path is the value of -C
            ["git", "-C", str(root_dir), "rev-parse", "--abbrev-ref", "HEAD"],  # noqa: S607 - host Git via PATH
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        branch = br.stdout.strip() if br.returncode == 0 else ""
        return root_dir, branch
    except Exception:
        return path, ""


class CodeGraphService:
    """Manages ~/.corengn/graph.db, allowlist enforcement, serialized Graphify jobs, and queries."""

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        bus: Any | None = None,
        max_file_bytes: int = 1_048_576,
        max_files: int = 20_000,
    ) -> None:
        self._bus = bus
        self._max_file_bytes = int(max_file_bytes)
        self._max_files = int(max_files)
        self._jobs_lock = threading.Lock()
        self._index_lock = threading.Lock()
        self._async_locks: dict[int, asyncio.Lock] = {}
        self._index_tasks: set[asyncio.Task[None]] = set()
        self._active_job_id: str | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._job_order: deque[str] = deque(maxlen=50)

        resolved_graph_db, cache_base, html_base = self._resolve_storage_paths(db_path)
        self.db_path = resolved_graph_db
        self._cache_base = cache_base
        self._html_base = html_base

        if resolved_graph_db != ":memory:":
            Path(resolved_graph_db).parent.mkdir(parents=True, exist_ok=True)
            self._cache_base.mkdir(parents=True, exist_ok=True)
            self._html_base.mkdir(parents=True, exist_ok=True)

        self.pool = SQLiteWALPool(
            resolved_graph_db,
            max_connections=4,
            check_local_storage=(resolved_graph_db != ":memory:"),
        )
        with self.pool.connection() as conn:
            ensure_schema(conn)
            ensure_memory_links_schema(conn)
            conn.execute(SCOPES_DDL)
            if not any(row[1] == "index_started_at" for row in conn.execute("PRAGMA table_info(kg_scopes)")):
                conn.execute("ALTER TABLE kg_scopes ADD COLUMN index_started_at TEXT")

    @property
    def storage_paths(self) -> tuple[str, Path, Path]:
        """Return the configured graph database, cache directory, and HTML directory."""
        return self.db_path, self._cache_base, self._html_base

    @staticmethod
    def _resolve_storage_paths(memory_db_path: Path | str | None) -> tuple[str, Path, Path]:
        env_graph_db = os.environ.get(ENV_GRAPH_DB, "").strip()
        if env_graph_db:
            expanded = os.path.expanduser(env_graph_db)
            base_dir = (
                Path(expanded).resolve().parent if expanded != ":memory:" else Path(os.path.expanduser("~/.corengn"))
            )
        elif memory_db_path is not None:
            raw_mem = str(memory_db_path).strip()
            if raw_mem == ":memory:":
                base_dir = Path(os.path.expanduser("~/.corengn")).resolve()
                return ":memory:", base_dir / "graphify-cache", base_dir / "graph-html"
            mem_path = Path(os.path.expanduser(raw_mem)).resolve()
            expanded = str(mem_path.with_name("graph.db"))
            base_dir = mem_path.parent
        else:
            core_dir = Path(os.path.expanduser("~/.corengn")).resolve()
            expanded = str(core_dir / "graph.db")
            base_dir = core_dir

        env_cache = os.environ.get(ENV_GRAPH_CACHE_DIR, "").strip()
        env_html = os.environ.get(ENV_GRAPH_HTML_DIR, "").strip()
        cache_dir = Path(os.path.expanduser(env_cache)).resolve() if env_cache else (base_dir / "graphify-cache")
        html_dir = Path(os.path.expanduser(env_html)).resolve() if env_html else (base_dir / "graph-html")
        return expanded, cache_dir, html_dir

    def close(self) -> None:
        """Close the underlying SQLite WAL pool (idempotent)."""
        with suppress(Exception):
            self.pool.close()

    @staticmethod
    def get_allowlist() -> list[Path]:
        """Parse allowed repository parent roots from ``CORENGN_GRAPH_ROOTS``."""
        raw = os.environ.get(ENV_GRAPH_ROOTS, "")
        roots: list[Path] = []
        for entry in raw.split(os.pathsep):
            cleaned = entry.strip()
            if not cleaned:
                continue
            roots.append(Path(os.path.realpath(os.path.expanduser(cleaned))))
        return roots

    @staticmethod
    def _is_within_allowlist(candidate: Path, allowlist: Sequence[Path]) -> bool:
        cand_real = os.path.realpath(str(candidate))
        for root in allowlist:
            root_real = os.path.realpath(str(root))
            if cand_real == root_real or cand_real.startswith(root_real.rstrip(os.sep) + os.sep):
                return True
        return False

    def validate_repo_path(self, raw_path: str) -> tuple[Path, str, str]:
        """Validate ``raw_path`` against path-traversal rules and ``CORENGN_GRAPH_ROOTS``."""
        text = (raw_path or "").strip()
        if not text:
            raise GraphValidationError(400, "Field 'repo_path' is required.")

        # Reject path traversal segments anywhere in the raw path before resolution.
        norm_slashes = text.replace("\\", "/")
        if ".." in norm_slashes.split("/") or ".." in PurePath(norm_slashes).parts:
            raise GraphValidationError(400, "Invalid repository path: path traversal ('..') is forbidden.")

        resolved = Path(os.path.realpath(os.path.expanduser(text)))
        allowlist = self.get_allowlist()
        if not allowlist:
            raise GraphValidationError(403, NO_GRAPH_ROOTS_CONFIGURED)
        if not self._is_within_allowlist(resolved, allowlist):
            raise GraphValidationError(
                403,
                "Repository path is outside CORENGN_GRAPH_ROOTS. Choose a repository inside a configured root.",
            )

        if not resolved.is_dir():
            raise GraphValidationError(400, f"Repository directory does not exist: {resolved}")

        git_root, branch = _detect_git_root_and_branch(resolved)
        effective_root = git_root if self._is_within_allowlist(git_root, allowlist) else resolved
        scope = hashlib.sha1(str(effective_root).encode("utf-8")).hexdigest()[:12]  # noqa: S324 - stable scope ID
        return effective_root, scope, branch

    def resolve_scope(self, repo: str | None) -> str:
        """Resolve a repository path, scope ID, or default single indexed repo to its ``scope``."""
        cleaned = (repo or "").strip()
        with self.pool.connection() as conn:
            if not cleaned:
                rows = conn.execute("SELECT scope FROM kg_scopes ORDER BY indexed_at DESC LIMIT 2").fetchall()
                if not rows:
                    raise GraphValidationError(404, "No indexed repositories exist yet.")
                if len(rows) > 1:
                    raise GraphValidationError(400, "Multiple repositories indexed; pass 'repo' parameter.")
                return str(rows[0][0])

            # Match existing scope directly
            row = conn.execute("SELECT scope FROM kg_scopes WHERE scope = ?", (cleaned,)).fetchone()
            if row is not None:
                return str(row[0])

            # Match existing root path (resolved)
            norm = cleaned.replace("\\", "/")
            if ".." in norm.split("/"):
                raise GraphValidationError(400, "Invalid repository path: path traversal ('..') is forbidden.")
            real_target = os.path.realpath(os.path.expanduser(cleaned))
            row = conn.execute("SELECT scope FROM kg_scopes WHERE root = ?", (real_target,)).fetchone()
            if row is not None:
                return str(row[0])

        # Fall back to deterministic allowlist validation -> scope hash
        _, scope, _ = self.validate_repo_path(cleaned)
        return scope

    def _emit_index_event(self, status: str, payload: dict[str, Any]) -> None:
        if self._bus is None:
            return
        try:
            self._bus.publish_sync(
                event_type="graph_index",
                thread_id=f"graph:{payload.get('job_id', 'index')}",
                node_name="CodeGraphIndexer",
                status=status,
                payload=payload,
            )
        except Exception:
            logger.exception("Failed publishing graph_index tracer event")

    def _get_async_lock(self) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        lock = self._async_locks.get(loop_id)
        if lock is None:
            lock = asyncio.Lock()
            self._async_locks[loop_id] = lock
        return lock

    def _run_index_sync(
        self,
        job_id: str,
        repo_root: Path,
        scope: str,
        branch: str,
        force: bool,
    ) -> dict[str, Any]:
        with self._index_lock:
            now_start = datetime.now(timezone.utc).isoformat()
            with self._jobs_lock:
                self._active_job_id = job_id
                self._jobs[job_id]["status"] = "running"
                self._jobs[job_id]["started_at"] = now_start

            self._emit_index_event(
                "running",
                {
                    "job_id": job_id,
                    "scope": scope,
                    "repo_path": str(repo_root),
                    "stage": "started",
                },
            )

            try:
                cache_dir = self._cache_base / scope

                def _progress(evt: dict[str, Any]) -> None:
                    with self._jobs_lock:
                        self._jobs[job_id]["progress"] = dict(evt)

                with self.pool.connection() as conn:
                    ensure_schema(conn)
                    report = index_repo(
                        conn,
                        scope,
                        repo_root,
                        cache_dir=cache_dir,
                        max_file_bytes=self._max_file_bytes,
                        max_files=self._max_files,
                        force=force,
                        progress_cb=_progress,
                    )
                    indexed_at = datetime.now(timezone.utc).isoformat()
                    conn.execute(
                        """
                        INSERT INTO kg_scopes(
                            scope, root, branch, indexed_at, index_started_at, files_count, nodes_count, edges_count
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(scope) DO UPDATE SET
                            root = excluded.root,
                            branch = excluded.branch,
                            indexed_at = excluded.indexed_at,
                            index_started_at = excluded.index_started_at,
                            files_count = excluded.files_count,
                            nodes_count = excluded.nodes_count,
                            edges_count = excluded.edges_count;
                        """,
                        (
                            scope,
                            str(repo_root),
                            branch,
                            indexed_at,
                            now_start,
                            report.total_files,
                            report.nodes_count,
                            report.edges_count,
                        ),
                    )
                    conn.commit()

                report_dict = report.to_dict()
                logger.info(
                    "CodeGraph indexed scope=%s root=%s changed=%d removed=%d unchanged=%d nodes=%d edges=%d (%.1f ms)",
                    scope,
                    repo_root,
                    report.changed,
                    report.removed,
                    report.unchanged,
                    report.nodes_count,
                    report.edges_count,
                    report.elapsed_ms,
                )
                with self._jobs_lock:
                    self._jobs[job_id]["status"] = "completed"
                    self._jobs[job_id]["finished_at"] = indexed_at
                    self._jobs[job_id]["report"] = report_dict
                    self._active_job_id = None

                self._emit_index_event(
                    "ok",
                    {
                        "job_id": job_id,
                        "scope": scope,
                        "repo_path": str(repo_root),
                        "stage": "completed",
                        **report_dict,
                    },
                )
                return report_dict
            except Exception as exc:
                logger.exception("CodeGraph index failed for scope=%s root=%s", scope, repo_root)
                with self._jobs_lock:
                    self._jobs[job_id]["status"] = "failed"
                    self._jobs[job_id]["finished_at"] = datetime.now(timezone.utc).isoformat()
                    self._jobs[job_id]["error"] = "Code graph indexing failed; inspect daemon logs for details."
                    self._active_job_id = None
                self._emit_index_event(
                    "error",
                    {
                        "job_id": job_id,
                        "scope": scope,
                        "repo_path": str(repo_root),
                        "stage": "failed",
                        "error": type(exc).__name__,
                    },
                )
                raise

    async def enqueue_index(self, repo_path: str, *, force: bool = False) -> dict[str, Any]:
        """Validate ``repo_path``, schedule background indexing, and immediately return job metadata."""
        repo_root, scope, branch = self.validate_repo_path(repo_path)
        job_id = f"idx-{uuid.uuid4().hex[:10]}"
        created_at = datetime.now(timezone.utc).isoformat()
        job_record: dict[str, Any] = {
            "job_id": job_id,
            "scope": scope,
            "repo_path": str(repo_root),
            "branch": branch,
            "status": "queued",
            "created_at": created_at,
            "started_at": None,
            "finished_at": None,
            "report": None,
            "error": None,
        }
        with self._jobs_lock:
            if len(self._job_order) == self._job_order.maxlen:
                evicted = self._job_order.popleft()
                self._jobs.pop(evicted, None)
            self._job_order.append(job_id)
            self._jobs[job_id] = job_record

        async_lock = self._get_async_lock()

        async def _worker() -> None:
            async with async_lock:
                # Errors are logged and recorded on the job by _run_index_sync.
                with suppress(Exception):
                    await asyncio.to_thread(
                        self._run_index_sync,
                        job_id,
                        repo_root,
                        scope,
                        branch,
                        bool(force),
                    )

        task = asyncio.create_task(_worker())
        self._index_tasks.add(task)
        task.add_done_callback(self._index_tasks.discard)
        return {
            "job_id": job_id,
            "scope": scope,
            "repo_path": str(repo_root),
            "status": "queued",
        }

    def get_status(self) -> dict[str, Any]:
        """Return indexed repository summaries plus active and recent index jobs."""
        with self.pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT scope, root, branch, indexed_at, files_count, nodes_count, edges_count
                FROM kg_scopes
                ORDER BY indexed_at DESC, scope ASC;
                """
            ).fetchall()

        repos = [
            {
                "scope": str(r[0]),
                "root": str(r[1]),
                "branch": str(r[2]),
                "indexed_at": r[3],
                "files_count": int(r[4]),
                "nodes_count": int(r[5]),
                "edges_count": int(r[6]),
            }
            for r in rows
        ]
        with self._jobs_lock:
            active_job = (
                dict(self._jobs[self._active_job_id])
                if self._active_job_id and self._active_job_id in self._jobs else None
            )
            recent_jobs = [dict(self._jobs[jid]) for jid in reversed(self._job_order) if jid in self._jobs][:10]

        return {
            "repos": repos,
            "active_job": active_job,
            "recent_jobs": recent_jobs,
            "allowlist": [str(p) for p in self.get_allowlist()],
        }

    def search_nodes(
        self, repo: str | None, query: str, *, limit: int = 20, kind: str | None = None
    ) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        with self.pool.connection() as conn:
            nodes = search(conn, scope, query, limit=limit, kind=kind)
            top_hubs = hubs(conn, scope, limit=10) if not (query or "").strip() else []
        return {"scope": scope, "query": query, "nodes": nodes, "hubs": top_hubs}

    def _resolve_node_id(self, conn: Any, scope: str, raw_node: str) -> str:
        """Resolve exact ``node_id`` or best symbol label match inside ``scope``."""
        candidate = (raw_node or "").strip()
        if not candidate:
            raise GraphValidationError(400, "Node identifier or symbol query is required.")

        exact = conn.execute(
            "SELECT node_id FROM kg_nodes WHERE scope = ? AND node_id = ? LIMIT 1",
            (scope, candidate),
        ).fetchone()
        if exact is not None:
            return str(exact[0])

        scoped_candidate = candidate if candidate.startswith(f"{scope}::") else f"{scope}::{candidate}"
        exact_scoped = conn.execute(
            "SELECT node_id FROM kg_nodes WHERE scope = ? AND node_id = ? LIMIT 1",
            (scope, scoped_candidate),
        ).fetchone()
        if exact_scoped is not None:
            return str(exact_scoped[0])

        by_label = conn.execute(
            """
            SELECT node_id
            FROM kg_nodes
            WHERE scope = ? AND LOWER(label) = LOWER(?)
            ORDER BY LENGTH(node_id) ASC
            LIMIT 1;
            """,
            (scope, candidate),
        ).fetchone()
        if by_label is not None:
            return str(by_label[0])

        hits = search(conn, scope, candidate, limit=1)
        if hits:
            return str(hits[0]["node_id"])

        raise GraphValidationError(404, f"Symbol or node {candidate!r} not found in graph scope {scope}.")

    def get_neighbors(
        self,
        repo: str | None,
        node: str,
        *,
        depth: int = 1,
        direction: str = "both",
        relations: Sequence[str] | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        with self.pool.connection() as conn:
            node_id = self._resolve_node_id(conn, scope, node)
            res = neighbors(conn, scope, node_id, depth=depth, direction=direction, relations=relations, limit=limit)
        return {"scope": scope, **res}

    def find_path(
        self,
        repo: str | None,
        src: str,
        dst: str,
        *,
        max_depth: int = 6,
        directed: bool = False,
    ) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        with self.pool.connection() as conn:
            src_id = self._resolve_node_id(conn, scope, src)
            dst_id = self._resolve_node_id(conn, scope, dst)
            res = shortest_path(conn, scope, src_id, dst_id, max_depth=max_depth, directed=directed)
        return {"scope": scope, **res}

    def get_impact(
        self,
        repo: str | None,
        node: str,
        *,
        depth: int = 4,
        limit: int = 200,
    ) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        with self.pool.connection() as conn:
            node_id = self._resolve_node_id(conn, scope, node)
            res = impact(conn, scope, node_id, max_depth=depth, limit=limit)
        return {"scope": scope, **res}

    def get_context(self, repo: str | None, query: str, *, budget: int = 6000) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        with self.pool.connection() as conn:
            return context_pack(conn, scope, query, budget_chars=budget)

    def delete_repo(self, repo: str) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        with self.pool.connection() as conn:
            drop_scope(conn, scope)
            conn.execute("DELETE FROM kg_memory_links WHERE scope = ?", (scope,))
            cur = conn.execute("DELETE FROM kg_scopes WHERE scope = ?", (scope,))
            deleted = (cur.rowcount or 0) > 0
            conn.commit()
        cache_dir = self._cache_base / scope
        html_file = self._html_base / f"graph_{scope}.html"
        cache_purged = False
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
            cache_purged = True
        if html_file.exists():
            html_file.unlink(missing_ok=True)
            cache_purged = True
        return {"deleted": bool(deleted), "scope": scope, "cache_purged": cache_purged}

    def purge_all(self) -> dict[str, Any]:
        """Remove all indexed scopes, memory links, disk caches, HTML exports, and VACUUM graph.db."""
        with self.pool.connection() as conn:
            scopes = [str(r[0]) for r in conn.execute("SELECT scope FROM kg_scopes").fetchall()]
            for sc in scopes:
                drop_scope(conn, sc)
            conn.execute("DELETE FROM kg_nodes_fts")
            conn.execute("DELETE FROM kg_edges")
            conn.execute("DELETE FROM kg_nodes")
            conn.execute("DELETE FROM kg_sources")
            conn.execute("DELETE FROM kg_memory_links")
            conn.execute("DELETE FROM kg_scopes")
            conn.commit()
            if self.db_path != ":memory:":
                conn.execute("VACUUM")

        cache_purged = False
        for target_dir in (self._cache_base, self._html_base):
            if target_dir.exists():
                for child in list(target_dir.iterdir()):
                    if child.is_dir():
                        shutil.rmtree(child, ignore_errors=True)
                    else:
                        child.unlink(missing_ok=True)
                    cache_purged = True

        return {
            "deleted_repos": len(scopes),
            "scopes": scopes,
            "cache_purged": cache_purged,
        }

    def export_html(self, repo: str | None) -> dict[str, Any]:
        scope = self.resolve_scope(repo)
        out_path = self._html_base / f"graph_{scope}.html"
        with self.pool.connection() as conn:
            exported = export_repo_html(conn, scope, out_path)
            counts = conn.execute(
                """
                SELECT
                    (SELECT COUNT(*) FROM kg_nodes WHERE scope = ?),
                    (SELECT COUNT(*) FROM kg_edges WHERE scope = ?);
                """,
                (scope, scope),
            ).fetchone()
        return {
            "scope": scope,
            "path": str(exported),
            "nodes_count": int(counts[0]) if counts else 0,
            "edges_count": int(counts[1]) if counts else 0,
        }

    def resolve_scope_by_hint(self, repo_hint: str | None) -> str | None:
        """Best-effort resolution of a repo name, path, or scope ID to an indexed ``scope``."""
        cleaned = (repo_hint or "").strip()
        if not cleaned or cleaned.lower() in {"global", "default", "workspace:default"}:
            return None
        with self.pool.connection() as conn:
            rows = conn.execute("SELECT scope, root FROM kg_scopes").fetchall()
        norm_hint = cleaned.lower()
        real_hint = os.path.realpath(os.path.expanduser(cleaned)) if ("/" in cleaned or cleaned.startswith("~")) else ""
        for row in rows:
            sc, root = str(row[0]), str(row[1])
            if sc.lower() == norm_hint or (real_hint and root == real_hint):
                return sc
            if os.path.basename(root.rstrip("/\\")).lower() == norm_hint:
                return sc
        return None

    def link_memory_text(
        self, record_id: int, tier: str, text: str, *, repo_hint: str | None = None, exact_scope: bool = False,
    ) -> int:
        if not text or record_id <= 0:
            return 0
        scope = repo_hint if exact_scope else self.resolve_scope_by_hint(repo_hint)
        with self.pool.connection() as conn:
            if exact_scope and (not scope or not conn.execute(
                "SELECT 1 FROM kg_scopes WHERE scope = ?", (scope,),
            ).fetchone()):
                return 0
            return link_memory_record(conn, record_id, tier, text, scope=scope)

    def resolve_code_context(
        self,
        records: Sequence[tuple[int, str]],
        *,
        repo_hint: str | None = None,
        query: str = "",
        limit: int = 20,
        allow_fts_fallback: bool = False,
    ) -> list[dict[str, Any]]:
        scope = self.resolve_scope_by_hint(repo_hint)
        with self.pool.connection() as conn:
            return resolve_linked_nodes(
                conn,
                records,
                scope=scope,
                query=query,
                limit=limit,
                allow_fts_fallback=allow_fts_fallback,
            )
