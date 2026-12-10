"""Backend project registry contract using isolated databases and roots."""


import pytest
from fastapi.testclient import TestClient

from corengn.server.app import create_app


@pytest.fixture
def registry(tmp_path, monkeypatch):
    roots = tmp_path / 'roots'
    roots.mkdir()
    for key in ('DB', 'CACHE_DIR', 'HTML_DIR'):
        monkeypatch.delenv(f'CORENGN_GRAPH_{key}', raising=False)
    monkeypatch.setenv('CORENGN_GRAPH_ROOTS', str(roots))
    monkeypatch.delenv('CORENGN_AUTH_TOKEN', raising=False)
    with TestClient(create_app(db_path=tmp_path / 'memory.db', repo_root=roots)) as client:
        yield client, roots


def register(client, root, name='Demo'):
    res = client.post('/projects', json={'name': name, 'root': str(root)})
    assert res.status_code == 200, res.text
    return res.json()


def resolve(client, selector):
    res = client.get('/projects/resolve', params={'selector': selector})
    assert res.status_code == 200, res.text
    return res.json()


def index_record(client, root, scope):
    with client.app.state.graph_service.pool.connection() as conn:
        conn.execute('INSERT INTO kg_scopes(scope, root, indexed_at) VALUES (?, ?, ?)',
                     (scope, str(root), '2000-01-01T00:00:00+00:00'))
        conn.commit()


def test_exact_resolution_and_ambiguity(registry):
    client, roots = registry
    a, b = roots / 'a', roots / 'b'
    a.mkdir()
    b.mkdir()
    first = register(client, a)
    second = register(client, b)
    assert first['graph_state'] == 'unindexed'
    assert first == register(client, a)
    assert resolve(client, 'Dem') == {'status': 'unknown'}
    assert resolve(client, 'Demo')['status'] == 'ambiguous'
    assert 'root' not in resolve(client, 'Demo')
    assert resolve(client, first['id'])['project'] == first
    assert resolve(client, str(b))['project'] == second
    a.rmdir()
    missing = resolve(client, first['id'])
    assert missing == {'status': 'unavailable', 'id': first['id']}


def test_index_import_move_and_delete(registry):
    client, roots = registry
    old, new, worktree = [roots / k for k in ('old', 'new', 'worktree')]
    for path in (old, new, worktree):
        path.mkdir()
    (worktree / '.git').write_text('gitdir: ../other\n')
    index_record(client, old, 'old-scope')
    index_record(client, worktree, 'worktree-scope')
    items = client.get('/projects').json()
    assert len(items) == 1 and items[0]['root'] == str(old)
    first = items[0]
    assert first['graph_state'] == 'indexed'
    assert client.get('/projects').json() == items
    assert register(client, old, 'Renamed')['id'] == first['id']
    res = client.patch(f"/projects/{first['id']}/root", json={'root': str(new)})
    assert res.status_code == 200, res.text
    moved = res.json()
    assert moved['id'] == first['id'] and moved['memory_scope'] == first['memory_scope']
    assert moved['graph_state'] == 'stale' and moved['graph_scope'] is None
    assert resolve(client, str(old)) == {'status': 'unknown'}
    index_record(client, new, 'new-scope')
    with client.app.state.graph_service.pool.connection() as conn:
        conn.execute(
            "UPDATE kg_scopes SET indexed_at='2099-01-02T00:00:00+00:00', "
            "index_started_at='2000-01-01T00:00:00+00:00' WHERE scope='new-scope'"
        )
    assert resolve(client, first['id'])['project']['graph_state'] == 'stale'
    with client.app.state.graph_service.pool.connection() as conn:
        conn.execute("UPDATE kg_scopes SET index_started_at='2099-01-01T00:00:00+00:00' WHERE scope='new-scope'")
        conn.commit()
    assert resolve(client, first['id'])['project']['graph_scope'] == 'new-scope'
    with client.app.state.graph_service.pool.connection() as conn:
        conn.execute("DELETE FROM kg_scopes WHERE scope='new-scope'")
        conn.commit()
    assert resolve(client, first['id'])['project']['root'] == str(new)


def symlink_or_skip(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, 'winerror', None) == 1314:
            pytest.skip('Creating a directory symlink requires Windows privilege (WinError 1314)')
        raise


def test_unsafe_paths_and_move_conflict(registry):
    client, roots = registry
    a, b = roots / 'a', roots / 'b'
    a.mkdir()
    b.mkdir()
    for value in ('a', str(a / '..' / 'b')):
        assert client.post('/projects', json={'name': 'demo', 'root': value}).status_code == 400
    first = register(client, a)
    register(client, b)
    assert client.patch(f"/projects/{first['id']}/root", json={'root': str(b)}).status_code == 409


def test_rejects_symlink_outside_allowed_roots(registry, tmp_path):
    client, roots = registry
    outside = tmp_path / 'outside'
    outside.mkdir()
    link = roots / 'link'
    symlink_or_skip(link, outside)
    assert client.post('/projects', json={'name': 'demo', 'root': str(link)}).status_code == 403


def test_registered_root_replaced_by_symlink_is_unavailable(registry):
    client, roots = registry
    a, b = roots / 'a', roots / 'b'
    a.mkdir()
    b.mkdir()
    first = register(client, a)
    register(client, b)
    a.rmdir()
    symlink_or_skip(a, b)
    assert resolve(client, first['id'])['status'] == 'unavailable'


def test_git_scope_and_registration_persist(tmp_path, monkeypatch):
    import subprocess

    from agent_bridge.memory.git_context import resolve_git_context

    roots = tmp_path / 'roots'
    repo = roots / 'repo'
    subdir = repo / 'subdir'
    subdir.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    monkeypatch.setenv('CORENGN_GRAPH_ROOTS', str(roots))
    monkeypatch.setenv('CORENGN_GRAPH_DB', str(tmp_path / 'registry-graph.db'))
    monkeypatch.delenv('CORENGN_AUTH_TOKEN', raising=False)
    db_path = tmp_path / 'memory.db'
    with TestClient(create_app(db_path=db_path, repo_root=roots)) as client:
        project = register(client, repo)
        child = register(client, subdir, 'Subdirectory')
        assert project['memory_scope'] == resolve_git_context(repo).repo_identifier
        assert child['memory_scope'] == child['id']
        assert child['root'] == str(subdir)
    with TestClient(create_app(db_path=db_path, repo_root=roots)) as client:
        assert resolve(client, str(repo))['project'] == project
        assert resolve(client, 'Subdirectory')['project'] == child


@pytest.mark.parametrize('read_first', [False, True])
def test_indexed_registration_order(registry, read_first):
    client, roots = registry
    root = roots / 'indexed'
    root.mkdir()
    index_record(client, root, 'indexed-scope')
    prior = resolve(client, str(root))['project'] if read_first else None
    project = register(client, root, 'Explicit name')
    assert project['name'] == 'Explicit name'
    assert resolve(client, 'Explicit name')['project'] == project
    if prior:
        assert prior['id'] == project['id']


@pytest.mark.parametrize('read_first', [False, True])
def test_indexed_destination_conflict_order(registry, read_first):
    client, roots = registry
    source, destination = roots / 'source', roots / 'destination'
    source.mkdir()
    destination.mkdir()
    project = register(client, source)
    index_record(client, destination, 'destination-scope')
    if read_first:
        assert resolve(client, str(destination))['status'] == 'resolved'
    response = client.patch(f"/projects/{project['id']}/root", json={'root': str(destination)})
    assert response.status_code == 409
    assert resolve(client, project['id'])['project']['root'] == str(source)


def test_missing_indexed_root_is_unavailable(registry):
    client, roots = registry
    root = roots / 'missing'
    index_record(client, root, 'missing-scope')
    items = client.get('/projects').json()
    assert len(items) == 1 and items[0]['available'] is False
    assert items[0]['graph_state'] == 'stale' and items[0]['graph_scope'] is None
    for selector in (root.name, str(root), items[0]['id']):
        assert resolve(client, selector) == {'status': 'unavailable', 'id': items[0]['id']}


def test_graph_job_records_start_without_changing_legacy_status(registry, monkeypatch):
    import threading
    import time

    client, roots = registry
    graph = client.app.state.graph_service
    portal = client.portal
    assert portal is not None
    entered, release = threading.Event(), threading.Event()
    run_index = graph._run_index_sync

    def block_index(*args):
        entered.set()
        assert release.wait(timeout=10), 'Index worker was not released'
        return run_index(*args)

    monkeypatch.setattr(graph, '_run_index_sync', block_index)
    (roots / 'demo.py').write_text('def example():\n    return 1\n')
    try:
        response = client.post('/graph/index', json={'repo_path': str(roots)})
        assert response.status_code == 202
        assert entered.wait(timeout=5), 'Index worker never started'
        assert portal.call(lambda: len(graph._index_tasks)) == 1
    finally:
        release.set()
    scope = response.json()['scope']
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = client.get('/graph/status').json()
        if status['repos'] and not portal.call(lambda: bool(graph._index_tasks)):
            break
        time.sleep(0.02)
    else:
        pytest.fail('Index was not persisted or its completed task was not released')
    with graph.pool.connection() as conn:
        started, completed = conn.execute('SELECT index_started_at, indexed_at FROM kg_scopes WHERE scope=?',
                                          (scope,)).fetchone()
    assert started < completed == status['repos'][0]['indexed_at']
    assert 'index_started_at' not in status['repos'][0]


@pytest.mark.parametrize('first_request', ['resolve', 'register', 'move'])
def test_restored_indexed_git_root_binds_original_scope(registry, first_request):
    import subprocess

    from agent_bridge.memory.git_context import resolve_git_context

    client, roots = registry
    root, backup, destination = [roots / name for name in ('repo', 'backup', 'destination')]
    root.mkdir()
    destination.mkdir()
    subprocess.run(['git', 'init', '-q', str(root)], check=True)
    expected_scope = resolve_git_context(root).repo_identifier
    index_record(client, root, 'repo-scope')
    root.rename(backup)
    project = client.get('/projects').json()[0]
    assert project['memory_scope'] is None
    response = client.patch(f"/projects/{project['id']}/root", json={'root': str(destination)})
    assert response.status_code == 409
    root.mkdir()
    assert resolve(client, str(root))['project']['memory_scope'] is None
    root.rmdir()
    backup.rename(root)
    if first_request == 'move':
        response = client.patch(f"/projects/{project['id']}/root", json={'root': str(destination)})
        assert response.status_code == 200, response.text
        restored = response.json()
        assert restored['root'] == str(destination)
    elif first_request == 'register':
        restored = register(client, root)
    else:
        restored = resolve(client, str(root))['project']
    assert restored['id'] == project['id']
    assert restored['memory_scope'] == expected_scope
    assert resolve(client, project['id'])['project'] == restored



def test_restored_non_git_only_binds_on_explicit_register(registry):
    client, roots = registry
    root = roots / 'missing'
    index_record(client, root, 'missing-scope')
    project = client.get('/projects').json()[0]
    root.mkdir()
    assert resolve(client, str(root))['project']['memory_scope'] is None
    registered = register(client, root)
    assert registered['id'] == registered['memory_scope'] == project['id']
    assert resolve(client, str(root))['project'] == registered
