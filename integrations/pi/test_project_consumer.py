"""Exercise the candidate extension in Pi against an isolated CoreNGN daemon."""

import json
import os
import shlex
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import uvicorn

from corengn.server.app import create_app


def test_pi_explicit_project_scope(tmp_path, monkeypatch):
    monkeypatch.setenv('CORENGN_GRAPH_ROOTS', str(tmp_path / 'projects'))
    for name in ('AUTH_TOKEN', 'GRAPH_DB', 'GRAPH_CACHE_DIR', 'GRAPH_HTML_DIR'):
        monkeypatch.delenv(f'CORENGN_{name}', raising=False)
    indexed, unindexed, missing, first, second = [tmp_path / 'projects' / key
                                                 for key in ('indexed', 'plain', 'missing', 'first', 'second')]
    cwd, home = tmp_path / 'wrong-cwd', tmp_path / 'test-home'
    for directory in (indexed, unindexed, missing, first, second, cwd, home):
        directory.mkdir(parents=True)
    for folder in (indexed, unindexed, cwd, home):
        (folder / 'symbol.py').write_text('def quasar_example():\n    return 17\n')
    subprocess.run(['git', 'init', '-q', str(indexed)], check=True)
    subprocess.run(['git', 'init', '-q', str(cwd)], check=True)
    assert subprocess.check_output(['git', '-C', str(indexed), 'ls-files'], text=True) == ''
    (unindexed / 'nested').mkdir()
    plain_file = unindexed / 'nested' / 'symbol.py'
    (unindexed / 'symbol.py').rename(plain_file)
    (unindexed / 'escape.py').symlink_to(home / 'symbol.py')
    literal_files = {unindexed / 'literal[1].txt', unindexed / 'nested' / 'literal[1].txt'}
    for path in literal_files | {unindexed / 'literal1.txt'}:
        path.touch()
    noise = [f'{i:04d}-{"x" * 180}.txt' for i in range(1500)]
    assert sum(len(os.fsencode(name)) + 1 for name in noise) > 256 * 1024
    for name in noise:
        (unindexed / name).touch()

    routes = []
    app = create_app(db_path=tmp_path / 'memory.db', repo_root=cwd)

    @app.middleware('http')
    async def record_route(request, call_next):
        routes.append((request.method, request.url.path, dict(request.query_params)))
        return await call_next(request)

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        url = f'http://127.0.0.1:{sock.getsockname()[1]}'
        server = uvicorn.Server(uvicorn.Config(app, log_level='error', access_log=False))
        worker = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        worker.start()
        try:
            def wait(callback):
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if value := callback():
                        return value
                    time.sleep(0.02)
                raise AssertionError('Isolated daemon did not finish in time')

            def api(path, body=None):
                data = None if body is None else json.dumps(body).encode()
                return json.load(urlopen(Request(url + path, data=data, headers={'Content-Type': 'application/json'}), timeout=5))

            wait(lambda: server.started)
            for path, name in [(indexed, 'Indexed'), (unindexed, 'Plain'), (missing, 'Missing'), (first, 'Copies'), (second, 'Copies')]:
                api('/projects', {'name': name, 'root': str(path)})
            missing.rmdir()
            job = api('/graph/index', {'repo_path': str(indexed)})
            wait(lambda: any(j['job_id'] == job['job_id'] and j['status'] == 'completed'
                             for j in api('/graph/status')['recent_jobs']))
            # Add the target after indexing; copies outside the root must never surface.
            late_file = indexed / 'late.py'
            late_text = 'def just_added_symbol():\n    return 17\n'
            for folder in (indexed, cwd, home, first, second):
                (folder / late_file.name).write_text(late_text)
            (indexed / 'escape.py').symlink_to(home / late_file.name)
            assert api(f'/graph/search?repo={job["scope"]}&q=just_added_symbol')['nodes'] == []
            routes.clear()
            trace_file = tmp_path / 'pi.json'
            rg_trace = tmp_path / 'rg.txt'
            rg = shutil.which('rg')
            assert rg
            wrapper = tmp_path / 'bin' / 'rg'
            wrapper.parent.mkdir()
            wrapper.write_text(f'#!/bin/sh\nprintf "%s\\n" "$PWD" >> "$PROJECT_RG_TRACE"\nexec {shlex.quote(rg)} "$@"\n')
            wrapper.chmod(0o700)
            cases = [
                ('project_resolve', {'selector': 'Indexed', 'file': 'symbol.py'}),
                ('graph_search', {'project': 'Indexed', 'query': 'quasar_example'}),
                ('graph_search', {'project': 'Plain', 'query': 'quasar_example'}),
                ('project_resolve', {'selector': 'Plain', 'file': 'escape.py'}),
                ('project_resolve', {'selector': 'Missing'}),
                ('graph_search', {'project': 'Missing', 'query': 'quasar_example'}),
                ('project_resolve', {'selector': 'Copies'}),
                ('graph_search', {'project': 'Copies', 'query': 'quasar_example'}),
                ('graph_search', {'project': 'Unknown', 'query': 'quasar_example'}),
                ('graph_search', {'repo': job['scope'], 'query': 'quasar_example'}),
                ('graph_neighbors', {'project': 'Indexed', 'node': 'quasar_example()'}),
                ('graph_path', {'project': 'Indexed', 'from': 'quasar_example()', 'to': 'quasar_example()'}),
                ('graph_impact', {'project': 'Indexed', 'node': 'quasar_example()'}),
                ('graph_context', {'project': 'Indexed', 'query': 'quasar_example'}),
                ('graph_context', {'project': {'bad': 'schema'}, 'query': 'quasar_example'}),
                ('graph_search', {'project': 'Plain', 'query': 'symbol.py'}),
                ('graph_search', {'project': 'Plain', 'query': 'nested/symbol.py'}),
                ('graph_search', {'project': 'Plain', 'query': 'literal[1].txt', 'limit': 1}),
                ('graph_search', {'project': 'Indexed', 'query': 'just_added_symbol'}),
                ('graph_search', {'repo': job['scope'], 'query': 'just_added_symbol'}),
                ('graph_search', {'project': 'Copies', 'query': 'just_added_symbol'}),
                ('graph_search', {'project': 'Missing', 'query': 'just_added_symbol'}),
                ('graph_search', {'query': 'just_added_symbol'}),
            ]
            pi_cli = Path(os.environ['PI_TEST_CLI'])
            assert pi_cli.is_file()
            probe = Path(__file__).with_name('project-probe.ts').resolve()
            result = subprocess.run(
                ['node', str(pi_cli), '--mode', 'json', '--print', '--model', 'project-probe/fixture', '--offline', '--no-session', '--no-extensions', '--no-skills',
                 '--no-context-files', '--no-prompt-templates', '--no-builtin-tools', '-e', str(probe), 'Run probe'],
                capture_output=True, text=True, timeout=20, cwd=cwd,
                env={**os.environ, 'HOME': str(home), 'PI_CODING_AGENT_DIR': str(tmp_path / 'pi-profile'), 'CORENGN_URL': url,
                     'PROJECT_PROBE_TRACE': str(trace_file), 'PROJECT_PROBE_CASES': json.dumps(cases),
                     'PROJECT_RG_TRACE': str(rg_trace), 'PATH': f'{wrapper.parent}:{os.environ["PATH"]}'},
            )
            assert result.returncode == 0 and trace_file.exists(), (result.stdout, result.stderr)
            trace = json.loads(trace_file.read_text())
            assert trace['cwd'] == str(cwd)
            outputs = [entry[2] for entry in trace['trace']]
            assert outputs[0]['details']['file'] == str(indexed / 'symbol.py')
            assert any(n['label'] == 'quasar_example()' and n['source_key'] == 'symbol.py' for n in outputs[1]['details']['nodes'])
            assert {h['file'] for h in outputs[2]['details']['hits']} == {str(plain_file)}
            assert outputs[3]['isError']
            assert outputs[4]['details']['status'] == 'unavailable'
            assert outputs[6]['details']['status'] == 'ambiguous'
            assert all(outputs[i]['isError'] for i in [5, 7, 8])
            assert any(n['label'] == 'quasar_example()' and n['source_key'] == 'symbol.py' for n in outputs[9]['details']['nodes'])
            assert all(outputs[i]['ran'] and not outputs[i]['isError'] for i in range(10, 14))
            assert outputs[14]['isError'] and not outputs[14]['ran']
            assert not outputs[15]['isError'], outputs[15]
            assert {h['file'] for h in outputs[15]['details']['hits']} == {str(plain_file)}
            assert {h['file'] for h in outputs[16]['details']['hits']} == {str(plain_file)}
            assert all(h['line'] is None for i in (15, 16) for h in outputs[i]['details']['hits'])
            literal_hits = outputs[17]['details']['hits']
            assert len(literal_hits) == 1 and Path(literal_hits[0]['file']) in literal_files
            for i in (18, 19):
                details = outputs[i]['details']
                assert details['source'] == 'filesystem' and details['root'] == str(indexed)
                assert {h['file'] for h in details['hits']} == {str(late_file)}
            assert outputs[20]['isError'] and outputs[21]['isError']
            assert outputs[22]['details']['nodes'] == []  # Implicit default graph does not authorize fallback.
            assert rg_trace.read_text().splitlines() == [str(unindexed)] * 7 + [str(indexed)] * 2
            paths = [path for _, path, _ in routes]
            assert paths.count('/projects/resolve') == 21
            assert paths.count('/projects') == 1
            graph_calls = [(method, path, query) for method, path, query in routes if path.startswith('/graph/')]
            # Session startup checks the daemon's roots without submitting an outside Git path.
            assert graph_calls.pop(0) == ('GET', '/graph/status', {})
            assert [path for _, path, _ in graph_calls] == [
                '/graph/search', '/graph/search', '/graph/neighbors', '/graph/path', '/graph/impact', '/graph/context',
                '/graph/search', '/graph/search', '/graph/search',
            ]
            assert all(method == 'GET' and query.get('repo') == job['scope'] for method, _, query in graph_calls[:-1])
            assert 'repo' not in graph_calls[-1][2]
            print(f'Pi trace: cwd={cwd.name}; indexed={job["scope"]}; rg={unindexed.name},{indexed.name} only; missing/ambiguous/unknown blocked')
        finally:
            server.should_exit = True
            worker.join(timeout=10)
