"""Exercise R2 with a fixed daemon stub and disposable Git repositories."""

import os
import subprocess
import time

import pytest
from adapters.refresh import refresh as command
from adapters.refresh.fingerprint import FingerprintUnavailable, fingerprint
from adapters.refresh.refresh_state import PendingJob, ScopeState, locked_state
from fastapi.testclient import TestClient

from corengn.server.app import create_app

SCOPE = "a" * 12
JOB = "idx-0123456789"
ORIGINAL_TIME = "2026-01-01T10:00:00+00:00"
FINISHED_TIME = "2026-01-01T10:01:00+00:00"


@pytest.fixture
def layout(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    repo, private = tmp_path.resolve() / "repo", tmp_path.resolve() / "state"
    repo.mkdir()
    private.mkdir(mode=0o700)
    subprocess.run(  # noqa: S603 - fixed Git command in a disposable repository
        ["git", "init", "-qb", "main", str(repo)],  # noqa: S607 - Git is a test prerequisite
        check=True, capture_output=True,
    )
    (repo / "test.py").write_bytes(b"a=1\n")
    return repo, private


class Stub:
    def __init__(self, path):
        self.path = str(path)
        self.roots = [self.path]
        self.indexed_at = ORIGINAL_TIME
        self.jobs = []
        self.requests = []
        self.on_status = None

    def request(self, method, path, *, payload=None):
        self.requests.append((method, path, payload))
        if method == "GET" and path == "/graph/status":
            if self.on_status is not None:
                self.on_status()
            return 200, {"repos": [{"scope": SCOPE, "root": self.path, "indexed_at": self.indexed_at}],
                         "active_job": None, "recent_jobs": self.jobs, "allowlist": self.roots}
        assert (method, path, payload) == ("POST", "/graph/index", {"repo_path": self.path, "force": False})
        job = {"job_id": JOB, "scope": SCOPE, "repo_path": self.path, "status": "queued"}
        self.jobs = [job.copy()]
        return 202, job

    def finish(self):
        self.jobs[0].update(status="completed", finished_at=FINISHED_TIME, report={"scope": SCOPE, "root": self.path})
        self.indexed_at = FINISHED_TIME

    def writes(self):
        return sum(method == "POST" for method, _, _ in self.requests)


def run(stub, directory, **kwargs):
    lines = []
    with locked_state(directory) as state:
        ok = command.refresh(stub, state, emit=lines.append, **kwargs)
        return ok, lines, state.entries.copy()


def test_no_wait_pending_is_deduplicated_and_force_stays_incremental(layout):
    repo, private = layout
    stub = Stub(repo)
    ok, lines, entries = run(stub, private, wait_timeout=0)
    assert ok and lines == [f"{SCOPE}: queued"]
    assert entries[SCOPE].completed is None
    assert entries[SCOPE].pending == PendingJob(JOB, fingerprint(repo))
    assert len(stub.requests) == 2  # One status read and one enqueue; no polling.
    assert run(stub, private, wait_timeout=0, force=True)[1] == [f"{SCOPE}: pending"]
    assert stub.writes() == 1
    stub.finish()
    ok, lines, entries = run(stub, private, wait_timeout=0)
    assert ok and lines == [f"{SCOPE}: completed"]
    assert entries[SCOPE] == ScopeState(str(repo), fingerprint(repo), FINISHED_TIME)
    assert run(stub, private, wait_timeout=0)[1] == [f"{SCOPE}: unchanged"]
    assert stub.writes() == 1
    assert run(stub, private, wait_timeout=0, force=True)[1] == [f"{SCOPE}: queued"]
    assert stub.writes() == 2


@pytest.mark.parametrize("problem", ["changed", "failed", "scope", "path", "stale", "report"])
def test_only_exact_completion_with_fresh_matching_fingerprint_is_certified(layout, problem):
    repo, private = layout
    stub = Stub(repo)
    run(stub, private, wait_timeout=0)
    stub.finish()
    if problem == "changed":
        (repo / "test.py").write_bytes(b"a=2\n")
    if problem == "failed":
        stub.jobs[0]["status"] = "failed"
    if problem == "scope":
        stub.jobs[0]["scope"] = "b" * 12
    if problem == "path":
        stub.jobs[0]["repo_path"] = str(repo.parent)
    if problem == "stale":
        stub.jobs[0]["finished_at"] = ORIGINAL_TIME
    if problem == "report":
        stub.jobs[0]["report"]["root"] = str(repo.parent)
    ok, lines, entries = run(stub, private, wait_timeout=0)
    assert not ok and lines != [f"{SCOPE}: completed"]
    assert entries[SCOPE].completed is None
    assert stub.writes() == 1


def test_wait_observes_completed_job_within_one_poll(layout):
    repo, private = layout
    stub = Stub(repo)

    def next_status():
        if stub.jobs:
            stub.finish()

    stub.on_status = next_status
    ok, lines, entries = run(stub, private, wait_timeout=1)
    assert ok and lines == [f"{SCOPE}: queued", f"{SCOPE}: completed"]
    assert entries[SCOPE].completed == fingerprint(repo)
    assert len(stub.requests) == 3


def test_bounded_wait_preserves_pending_when_daemon_job_is_missing(layout, monkeypatch):
    repo, private = layout
    stub = Stub(repo)
    clock = [0.0]
    monkeypatch.setattr(command, "time", type("Clock", (), {
        "monotonic": lambda: clock[0], "sleep": lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    }))
    stub.on_status = lambda: stub.jobs.clear()
    ok, lines, entries = run(stub, private, wait_timeout=0.1)
    assert ok and lines == [f"{SCOPE}: queued", f"{SCOPE}: pending (wait expired)"]
    assert len(stub.requests) == 3 and entries[SCOPE].completed is None and entries[SCOPE].pending.job_id == JOB
    assert run(stub, private, wait_timeout=0)[1] == [f"{SCOPE}: queued"]
    assert stub.writes() == 2


def test_out_of_allowlist_has_no_fingerprint_and_no_index_request(layout, monkeypatch):
    repo, private = layout
    stub = Stub(repo)
    stub.roots = [str(private)]

    def unexpected(*args, **kwargs):
        pytest.fail("must not fingerprint an unauthorized root")

    monkeypatch.setattr(command, "fingerprint", unexpected)
    ok, lines, entries = run(stub, private, wait_timeout=0)
    assert not ok and "skipped" in lines[0]
    assert stub.writes() == 0 and not entries


def test_reconciliation_matches_real_graph_api_in_temporary_app(layout, monkeypatch):
    repo, private = layout
    monkeypatch.setenv("CORENGN_GRAPH_ROOTS", str(repo))
    for key in ("AUTH_TOKEN", "GRAPH_DB", "GRAPH_CACHE_DIR", "GRAPH_HTML_DIR"):
        monkeypatch.delenv(f"CORENGN_{key}", raising=False)
    (repo / ".env").touch()
    app = create_app(db_path=private / "memory.db", repo_root=repo)
    with TestClient(app) as client:
        initial = client.post("/graph/index", json={"repo_path": str(repo)})
        assert initial.status_code == 202
        scope = initial.json()["scope"]
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            status = client.get("/graph/status").json()
            if any(row["scope"] == scope for row in status["repos"]):
                break
            time.sleep(0.02)
        else:
            pytest.fail("temporary daemon did not finish its initial index")

        class InProcessTransport:
            def request(self, method, path, *, payload=None):
                response = client.request(method, path, json=payload)
                return response.status_code, response.json()

        ok, lines, entries = run(InProcessTransport(), private, wait_timeout=8)
    assert ok and lines == [f"{scope}: queued", f"{scope}: completed"]
    assert entries[scope].completed == fingerprint(repo) and entries[scope].pending is None


def test_fingerprint_refuses_enclosing_git_root_outside_allowlist(layout):
    repo, _ = layout
    subdir = repo / "subdir"
    subdir.mkdir()
    with pytest.raises(FingerprintUnavailable, match="inside the daemon allowlist"):
        fingerprint(subdir, allowed_roots=(subdir,))


@pytest.mark.parametrize("mode", ["wait", "timeout", "no-wait"])
def test_refresh_history_cap_across_twelve_authorized_repos(layout, monkeypatch, mode):
    first, private = layout
    roots = [first]
    for index in range(1, 12):
        root = first.parent / f"repo-{index}"
        subprocess.run(  # noqa: S603 - fixed Git command in a disposable repository
            ["git", "init", "-qb", "main", str(root)],  # noqa: S607 - Git is a test prerequisite
            check=True, capture_output=True,
        )
        roots.append(root)
    repos = {str(root): {"root": str(root), "scope": f"{i:012x}", "indexed_at": ORIGINAL_TIME}
             for i, root in enumerate(roots)}
    jobs = []
    calls = []
    clock = [0.0]
    monkeypatch.setattr(command, "time", type("Clock", (), {
        "monotonic": lambda: clock[0], "sleep": lambda seconds: clock.__setitem__(0, clock[0] + seconds),
    }))

    class HistoryDaemon:
        def request(self, method, path, *, payload=None):
            calls.append((method, path))
            if method == "GET":
                assert path == "/graph/status"
                return 200, {"repos": [row.copy() for row in repos.values()], "allowlist": list(repos),
                             "active_job": None, "recent_jobs": jobs[-10:][::-1]}
            assert (method, path) == ("POST", "/graph/index") and payload["force"] is False
            row = repos[payload["repo_path"]]
            job = {"job_id": f"idx-{len(jobs):010x}", "scope": row["scope"],
                   "repo_path": row["root"], "status": "queued"}
            if mode != "timeout":
                row["indexed_at"] = FINISHED_TIME
                jobs.append({**job, "status": "completed", "finished_at": FINISHED_TIME,
                             "report": {"scope": row["scope"], "root": row["root"]}})
            else:
                jobs.append(job.copy())
            return 202, job

    ok, lines, entries = run(HistoryDaemon(), private, wait_timeout=0 if mode == "no-wait" else 1)
    assert ok
    if mode == "wait":
        assert len(jobs) == len(entries) == 12
        assert all(record.completed and record.pending is None for record in entries.values())
        assert [method for method, _ in calls] == ["GET"] + ["POST", "GET"] * 12
        assert [line.partition(": ")[2] for line in lines] == ["queued", "completed"] * 12
    elif mode == "timeout":
        assert len(jobs) == len(entries) == 1 and entries["000000000000"].completed is None
        assert entries["000000000000"].pending.job_id == jobs[0]["job_id"]
        assert lines[1] == "000000000000: pending (wait expired)"
        assert all("deferred" in line for line in lines[2:])
    else:
        assert len(jobs) == len(entries) == 12
        assert all(record.completed is None and record.pending for record in entries.values())
        assert [method for method, _ in calls] == ["GET"] + ["POST"] * 12
