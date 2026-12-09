"""Project-ID memory operations retain scope through physical relocation."""

import subprocess

import pytest
from fastapi.testclient import TestClient

from corengn.server.app import create_app

PREFIX = '/v1/default/banks'


def test_project_hindsight_relocation_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv('CORENGN_GRAPH_ROOTS', str(tmp_path))
    monkeypatch.delenv('CORENGN_AUTH_TOKEN', raising=False)
    original, moved, other, missing = [tmp_path / name for name in ('original', 'moved', 'other', 'missing')]
    for root in (original, other):
        root.mkdir()
        subprocess.run(['git', 'init', '-q', '-b', 'memory-branch', str(root)], check=True)
    app = create_app(db_path=tmp_path / 'memory.db', repo_root=tmp_path)
    with TestClient(app) as client:
        def register(root):
            response = client.post('/projects', json={'root': str(root), 'name': root.name})
            assert response.status_code == 200, response.text
            return response.json()

        project, sibling = register(original), register(other)
        project_id, scope = project['id'], project['memory_scope']
        ctx = app.state.corengn
        ctx.declarative.upsert_fact('decisions', 'quasar-history', 'Archived quasar procedure',
                                    repo_identifier=scope, git_branch='memory-branch')
        ctx.declarative.upsert_fact('decisions', 'quasar-wrong-branch', 'Wrong branch quasar procedure',
                                    repo_identifier=scope, git_branch='main')
        ctx.declarative.upsert_fact('decisions', 'quasar-global', 'Global quasar procedure',
                                    repo_identifier='global', git_branch='memory-branch')
        ctx.declarative.upsert_fact('decisions', 'quasar-literal', 'Literal bank quasar procedure',
                                    repo_identifier='test-bank', git_branch='main')

        def retain(bank, text, branch=None):
            payload = {'items': [{'content': text, 'document_id': text.split()[0]}]}
            if branch:
                payload['git_branch'] = branch
            response = client.post(f'{PREFIX}/{bank}/memories', json=payload)
            assert response.status_code == 200, response.text
            assert response.json()['bank_id'] == bank
            assert response.json()['items'][0]['retained']

        def recall(bank, suffix='recall', **extra):
            response = client.post(f'{PREFIX}/{bank}/{suffix}', json={'query': 'quasar', **extra})
            assert response.status_code == 200, response.text
            assert response.json()['bank_id'] == bank
            return ' '.join(item['text'] for item in response.json()['results'])

        retain(project_id, 'Before quasar calibration requires measuring the reference signal.')
        original.rename(moved)
        response = client.patch(f'/projects/{project_id}/root', json={'root': str(moved)})
        assert response.status_code == 200, response.text
        retain(project_id, 'After quasar calibration requires recording the reference signal.')
        retain(project_id, 'Override quasar calibration uses a separate worksheet.', 'feature/memory')
        texts = recall(project_id, 'memories/recall')
        assert all(term in texts for term in ('Archived', 'Before', 'After'))
        assert not any(term in texts for term in ('Wrong branch', 'Global', 'Override'))
        assert 'Override' in recall(project_id, git_branch='feature/memory')
        assert recall(sibling['id']) == ''
        assert 'Literal bank' in recall('test-bank')
        with ctx.engine.connection() as conn:
            docs = conn.execute('SELECT DISTINCT bank_id FROM hindsight_documents').fetchall()
            assert [row[0] for row in docs] == [scope]

        with app.state.graph_service.pool.connection() as conn:
            conn.execute('INSERT INTO kg_scopes(scope,root) VALUES (?,?)', ('missing', str(missing)))
        unavailable = next(p for p in client.get('/projects').json() if p['root'] == str(missing))
        missing.mkdir()  # Passive lookup of a restored non-Git path cannot verify its scope.
        for suffix, payload in [('recall', {'query': 'quasar'}), ('memories', {'content': 'Do not retain'})]:
            response = client.post(f"{PREFIX}/{unavailable['id']}/{suffix}", json=payload)
            assert response.status_code == 409, response.text
            assert client.post(f"{PREFIX}/project:{'0'*32}/{suffix}", json=payload).status_code == 404
        with ctx.engine.connection() as conn:
            assert conn.execute(
                'SELECT bank_id FROM hindsight_banks WHERE bank_id=?', (unavailable['id'],),
            ).fetchone() is None


def test_project_documents_and_graph_links_after_relocation(tmp_path, monkeypatch):
    import time

    monkeypatch.setenv('CORENGN_GRAPH_ROOTS', str(tmp_path))
    original, moved, other = (tmp_path / name for name in ('original', 'moved', 'other'))
    for root in (original, other):
        root.mkdir()
        (root / 'demo.py').write_text('def quasar_calibration():\n    return 1\n')
    app = create_app(db_path=tmp_path / 'memory.db', repo_root=tmp_path)
    with TestClient(app) as client:
        def register(root):
            response = client.post('/projects', json={'root': str(root), 'name': root.name})
            assert response.status_code == 200, response.text
            return response.json()['id']

        def index(root):
            response = client.post('/graph/index', json={'repo_path': str(root)})
            assert response.status_code == 202, response.text
            job = response.json()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                for state in client.get('/graph/status').json()['recent_jobs']:
                    if state['job_id'] == job['job_id'] and state['status'] in {'completed', 'failed'}:
                        assert state['status'] == 'completed', state
                        return job['scope']
                time.sleep(0.02)
            pytest.fail('Graph indexing did not finish')

        def retain(bank, doc):
            response = client.post(f'{PREFIX}/{bank}/memories', json={
                'items': [{
                    'content': f'{doc} quasar_calibration in demo.py uses the reference procedure.',
                    'document_id': doc,
                }],
            })
            assert response.status_code == 200, response.text
            item = response.json()['items'][0]
            assert item['retained']
            with app.state.graph_service.pool.connection() as conn:
                return {row[0] for row in conn.execute(
                    'SELECT scope FROM kg_memory_links WHERE episode_id=? AND tier=?',
                    (item['record_id'], item['tier']),
                )}

        project, sibling = register(original), register(other)
        other_scope = index(other)  # Identical symbol exists in another indexed project.
        assert retain(project, 'Unindexed') == set()
        old_scope = index(original)
        assert retain(project, 'Before') == {old_scope}
        original.rename(moved)
        assert client.patch(f'/projects/{project}/root', json={'root': str(moved)}).status_code == 200
        assert retain(project, 'Stale') == set()
        fresh_scope = index(moved)
        assert retain(project, 'After') == {fresh_scope}
        assert other_scope in retain('legacy-bank', 'Legacy')
        lookup = app.state.project_registry.get_by_id
        with monkeypatch.context() as patch:
            patch.setattr(app.state.project_registry, 'get_by_id',
                          lambda pid: {**lookup(pid), 'graph_scope': other.name} if pid == project else lookup(pid))
            # This is a valid legacy basename hint, but not an exact graph scope.
            assert retain(project, 'Unresolved') == set()

        docs, foreign = f'{PREFIX}/{project}/documents', f'{PREFIX}/{sibling}/documents'
        assert {item['id'] for item in client.get(docs).json()['items']} == {
            'Before', 'After', 'Stale', 'Unindexed', 'Unresolved',
        }
        assert client.get(f'{docs}/Before').json()['bank_id'] == project
        assert client.patch(f'{docs}/Before', json={'tags': ['verified']}).status_code == 200
        assert client.get(f'{docs}/Before').json()['tags'] == ['verified']
        assert client.get(foreign).json()['total'] == 0
        assert client.get(f'{foreign}/Before').status_code == 404
        assert client.patch(f'{foreign}/Before', json={'tags': ['wrong']}).status_code == 404
        assert client.delete(f'{foreign}/Before').json()['deleted'] is False
        assert client.get(f'{docs}/Before').json()['tags'] == ['verified']
        assert client.delete(f'{docs}/Before').json()['deleted'] is True
        assert client.get(f'{docs}/Before').status_code == 404
