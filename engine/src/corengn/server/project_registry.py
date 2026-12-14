"""Local project identities independent of graph indexing and the client cwd."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agent_bridge.memory.git_context import resolve_git_context
from corengn.graph.service import NO_GRAPH_ROOTS_CONFIGURED, CodeGraphService, GraphValidationError

_DDL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root TEXT NOT NULL UNIQUE,
    memory_scope TEXT UNIQUE,
    moved_at TEXT
);
CREATE TABLE IF NOT EXISTS project_retired_roots (root TEXT PRIMARY KEY);
"""
_ROWS = """SELECT p.id, p.name, p.root, p.memory_scope, p.moved_at, g.scope, g.indexed_at, g.index_started_at
FROM projects p LEFT JOIN kg_scopes g ON g.root = p.root"""


class ProjectRegistry:
    """Persist graph-independent rows; graph deletion does not delete projects."""

    def __init__(self, graph: CodeGraphService) -> None:
        self.graph = graph
        with graph.pool.connection() as conn:
            conn.executescript(_DDL)

    def _root(self, raw: str, *, allow_missing: bool = False) -> Path:
        path = Path(raw)
        if not path.is_absolute() or '..' in raw.replace('\\', '/').split('/') or '\x00' in raw:
            raise GraphValidationError(400, 'Expected an absolute root without traversal.')
        roots = self.graph.get_allowlist()
        if not roots:
            raise GraphValidationError(403, NO_GRAPH_ROOTS_CONFIGURED)
        try:
            try:
                resolved = path.resolve(strict=True)
            except FileNotFoundError:
                if not allow_missing:
                    raise
                resolved = path.resolve(strict=False)
        except (OSError, RuntimeError) as exc:
            raise GraphValidationError(400, 'Project root is unavailable.') from exc
        if not any(path.is_relative_to(r) and resolved.is_relative_to(r) for r in roots):
            raise GraphValidationError(403, 'Project root is outside CORENGN_GRAPH_ROOTS. Choose a configured root.')
        if not resolved.is_dir() and not (allow_missing and not resolved.exists()):
            raise GraphValidationError(400, 'Project root must be a directory.')
        return resolved

    def _available(self, root: str) -> bool:
        try:
            return str(self._root(root)) == root
        except GraphValidationError:
            return False

    @staticmethod
    def _insert(conn, root: Path, name: str, *, missing: bool = False) -> None:
        project_id = f'project:{uuid4().hex}'
        scope = None
        if not missing:
            ctx = resolve_git_context(root)
            # Never bind a subdirectory to its enclosing Git project's memory.
            scope = ctx.repo_identifier if ctx.is_git_repo and ctx.repo_root == root else project_id
            if conn.execute('SELECT 1 FROM projects WHERE memory_scope = ?', (scope,)).fetchone():
                scope = project_id
        conn.execute('INSERT INTO projects(id,name,root,memory_scope) VALUES (?,?,?,?)',
                     (project_id, name, str(root), scope))

    def _import_indexed(self, conn) -> None:
        # Lazy, idempotent adoption of existing and newly indexed exact roots.
        for (root,) in conn.execute('''SELECT root FROM kg_scopes
            WHERE root NOT IN (SELECT root FROM projects)
              AND root NOT IN (SELECT root FROM project_retired_roots)
            ORDER BY root''').fetchall():
            path = Path(root)
            try:
                canonical = str(self._root(root, allow_missing=True)) == root
            except GraphValidationError:
                canonical = False
            if canonical and '.pi-worktrees' not in path.parts and not (path / '.git').is_file():
                self._insert(conn, path, path.name, missing=not path.is_dir())

    def _bind_restored(self, conn, root: str, *, non_git_scope: str | None = None) -> bool:
        if not self._available(root):
            return False
        ctx = resolve_git_context(root)
        # Only explicit registration can bind a restored non-Git root.
        scope = ctx.repo_identifier if ctx.is_git_repo and str(ctx.repo_root) == root else None
        if not ctx.is_git_repo:
            scope = non_git_scope
        if scope is None:
            return False
        result = conn.execute('''UPDATE projects SET memory_scope = ?
            WHERE root = ? AND memory_scope IS NULL
              AND NOT EXISTS (SELECT 1 FROM projects WHERE memory_scope = ?)''', (scope, root, scope))
        return result.rowcount == 1

    def _describe(self, row) -> dict:
        project_id, name, root, memory_scope, moved_at, scope, indexed_at, started_at = row
        available = self._available(root)
        fresh = available and bool(indexed_at) and (not moved_at or (bool(started_at) and started_at > moved_at))
        return {'id': project_id, 'name': name, 'root': root, 'memory_scope': memory_scope, 'available': available,
                    'graph_state': 'indexed' if fresh else 'stale' if moved_at or scope else 'unindexed',
                    'graph_scope': scope if fresh else None}

    def list(self) -> list[dict]:
        with self.graph.pool.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            self._import_indexed(conn)
            for (root,) in conn.execute('SELECT root FROM projects WHERE memory_scope IS NULL').fetchall():
                self._bind_restored(conn, root)
            rows = conn.execute(_ROWS + ' ORDER BY p.name, p.id').fetchall()
            conn.commit()
        return [self._describe(row) for row in rows]

    def get_by_id(self, project_id: str) -> dict | None:
        """Resolve only the persisted identity; never match names or import graph roots."""
        query = _ROWS + ' WHERE p.id = ?'
        with self.graph.pool.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute(query, (project_id,)).fetchone()
            if row is not None and row[3] is None and self._bind_restored(conn, row[2]):
                row = conn.execute(query, (project_id,)).fetchone()
        return self._describe(row) if row is not None else None

    def resolve(self, selector: str) -> dict:
        projects = self.list()
        matches = [p for p in projects if selector in (p['id'], p['root'])]
        if not matches:
            matches = [p for p in projects if p['name'] == selector]
        if not matches:
            return {'status': 'unknown'}
        if len(matches) > 1:
            return {'status': 'ambiguous', 'candidates': [{'id': p['id'], 'name': p['name']} for p in matches]}
        project = matches[0]
        if not project['available']:
            return {'status': 'unavailable', 'id': project['id']}
        return {'status': 'resolved', 'project': project}

    def register(self, raw_root: str, name: str) -> dict:
        root = self._root(raw_root)
        with self.graph.pool.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            existing = conn.execute('SELECT id, memory_scope FROM projects WHERE root = ?', (str(root),)).fetchone()
            if existing is None:
                self._insert(conn, root, name)
            else:
                if existing[1] is None:
                    self._bind_restored(conn, str(root), non_git_scope=existing[0])
                conn.execute('UPDATE projects SET name = ? WHERE root = ?', (name, str(root)))
            row = next(r for r in conn.execute(_ROWS) if r[2] == str(root))
            conn.commit()
        return self._describe(row)

    def move(self, project_id: str, raw_root: str) -> dict:
        root = self._root(raw_root)
        with self.graph.pool.connection() as conn:
            conn.execute('BEGIN IMMEDIATE')
            old = conn.execute('SELECT root, memory_scope FROM projects WHERE id = ?', (project_id,)).fetchone()
            if old is None:
                raise GraphValidationError(404, 'Unknown project ID.')
            if old[0] != str(root):
                if old[1] is None and not self._bind_restored(conn, old[0]):
                    raise GraphValidationError(409, 'Restore and verify the original project root before moving.')
                self._import_indexed(conn)
                if conn.execute('SELECT 1 FROM projects WHERE root = ?', (str(root),)).fetchone():
                    raise GraphValidationError(409, 'Destination is registered to another project.')
                conn.execute('INSERT OR IGNORE INTO project_retired_roots(root) VALUES (?)', (old[0],))
                conn.execute('UPDATE projects SET root = ?, moved_at = ? WHERE id = ?',
                             (str(root), datetime.now(timezone.utc).isoformat(), project_id))
            row = next(r for r in conn.execute(_ROWS) if r[0] == project_id)
            conn.commit()
        return self._describe(row)
