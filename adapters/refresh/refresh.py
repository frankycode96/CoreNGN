"""Incrementally refresh indexed CoreNGN repositories using the local daemon."""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from adapters.mcp.corengn_mcp import LocalTransport, TransportError
from adapters.refresh.fingerprint import FingerprintUnavailable, fingerprint
from adapters.refresh.refresh_state import PendingJob, ScopeState, StateError, _LockedState, locked_state

_SCOPE = re.compile(r"[0-9a-f]{12}")
_JOB = re.compile(r"idx-[0-9a-f]{10}")
POLL_SECONDS = 0.25
MAX_WAIT = 300.0


class RefreshError(RuntimeError):
    """The refresh API could not be used safely."""


@dataclass(frozen=True)
class Repo:
    scope: str
    root: str
    indexed_at: str


@dataclass(frozen=True)
class Status:
    roots: tuple[Path, ...]
    repos: dict[str, Repo]
    jobs: dict[str, dict[str, Any]]


def _status(transport: LocalTransport) -> Status:
    code, data = transport.request("GET", "/graph/status")
    if code != 200 or not isinstance(data, dict) or not all(
        isinstance(data.get(key), list) for key in ("allowlist", "repos", "recent_jobs")
    ):
        raise RefreshError("Invalid graph status from the CoreNGN daemon")
    roots = tuple(Path(root) for root in data["allowlist"] if _absolute(root))
    repos = {}
    for row in data["repos"]:
        if not isinstance(row, dict):
            continue
        scope, root, indexed_at = (row.get(key) for key in ("scope", "root", "indexed_at"))
        if isinstance(scope, str) and _SCOPE.fullmatch(scope) and _absolute(root) and (
            isinstance(indexed_at, str) and 0 < len(indexed_at) <= 128
        ):
            if scope in repos:
                raise RefreshError("Duplicate repository scope in graph status")
            repos[scope] = Repo(scope, root, indexed_at)
    jobs = {}
    for job in [data.get("active_job"), *data["recent_jobs"]]:
        if isinstance(job, dict) and isinstance(job.get("job_id"), str) and _JOB.fullmatch(job["job_id"]):
            jobs[job["job_id"]] = job
    return Status(roots, repos, jobs)


def _absolute(value: Any) -> bool:
    return isinstance(value, str) and "\0" not in value and Path(value).is_absolute() and ".." not in Path(value).parts


def _authorized(repo: Repo, roots: tuple[Path, ...]) -> bool:
    path = Path(repo.root)
    if not any(path.is_relative_to(root) for root in roots):
        return False
    try:
        return path.resolve(strict=True) == path and path.is_dir()
    except (OSError, RuntimeError):
        return False


def _same_target(job: dict[str, Any], repo: Repo) -> bool:
    return job.get("scope") == repo.scope and job.get("repo_path") == repo.root


def _active(job: dict[str, Any]) -> bool:
    return job.get("status") in ("queued", "running")


def _queue(transport: LocalTransport, repo: Repo) -> str:
    # CLI --force bypasses the fingerprint comparison, never daemon incremental mode.
    code, data = transport.request("POST", "/graph/index", payload={"repo_path": repo.root, "force": False})
    if code != 202 or not isinstance(data, dict) or not _same_target(data, repo) or data.get("status") != "queued":
        raise RefreshError("CoreNGN did not acknowledge the exact repository for indexing")
    job_id = data.get("job_id")
    if not isinstance(job_id, str) or not _JOB.fullmatch(job_id):
        raise RefreshError("CoreNGN returned an invalid index job identifier")
    return job_id


def _save(state: _LockedState, repo: Repo, record: ScopeState) -> None:
    state.entries[repo.scope] = record
    state.save()


def _reconcile(status: Status, repo: Repo, state: _LockedState, record: ScopeState) -> str:
    pending = record.pending
    if pending is None:
        return "retry"
    job = status.jobs.get(pending.job_id)
    if job is None:
        # Status has only a recent-job window. Do not duplicate missing work
        # while the daemon is still processing a visible queue.
        if any(_active(candidate) for candidate in status.jobs.values()):
            return "pending"
        outcome = "retry"
    elif not _same_target(job, repo):
        outcome = "unverified"
    elif _active(job):
        return "pending"
    elif job.get("status") == "failed":
        outcome = "failed"
    elif job.get("status") == "completed" and job.get("finished_at") == repo.indexed_at:
        report = job.get("report")
        if not isinstance(report, dict) or report.get("scope") != repo.scope or report.get("root") != repo.root:
            outcome = "unverified"
        else:
            try:
                fresh = fingerprint(repo.root, allowed_roots=status.roots)
            except FingerprintUnavailable:
                outcome = "fingerprint unavailable"
            else:
                if fresh == pending.fingerprint:
                    _save(state, repo, ScopeState(repo.root, fresh, repo.indexed_at))
                    return "completed"
                outcome = "changed during indexing"
    else:
        outcome = "unverified"
    _save(state, repo, replace(record, pending=None))
    return outcome


def _wait_for_job(
    transport: LocalTransport, status: Status, repo: Repo, state: _LockedState, deadline: float
) -> tuple[Status, str]:
    while time.monotonic() < deadline:
        status = _status(transport)
        current = status.repos.get(repo.scope)
        if current is None or current.root != repo.root or not _authorized(current, status.roots):
            return status, "unverified"
        entry = state.entries[repo.scope]
        if entry.pending is not None and entry.pending.job_id in status.jobs:
            outcome = _reconcile(status, current, state, entry)
            if outcome != "pending":
                return status, outcome
        # An absent job may be outside the history window. Preserve it until
        # a later invocation can make the retry decision from a new snapshot.
        if (remaining := deadline - time.monotonic()) > 0:
            time.sleep(min(POLL_SECONDS, remaining))
    return status, "pending (wait expired)"


def refresh(
    transport: LocalTransport,
    state: _LockedState,
    *,
    force: bool = False,
    wait_timeout: float = 30.0,
    emit: Callable[[str], None] = print,
) -> bool:
    """Process only daemon-indexed roots; return false if any work cannot be verified or queued."""
    status = _status(transport)
    remaining_wait = wait_timeout
    waiting = wait_timeout > 0
    blocked = False
    ok = True

    def wait(repo: Repo) -> None:
        nonlocal status, remaining_wait, blocked, ok
        if not waiting:
            return
        started = time.monotonic()
        status, outcome = _wait_for_job(transport, status, repo, state, started + remaining_wait)
        remaining_wait -= time.monotonic() - started
        emit(f"{repo.scope}: {outcome}")
        blocked = state.entries[repo.scope].pending is not None
        ok &= outcome in ("completed", "pending (wait expired)")

    candidates = list(status.repos.values())
    if waiting:
        # Reconcile jobs from an earlier invocation before posting new ones.
        pending_scopes = {scope for scope, record in state.entries.items() if record.pending is not None}
        candidates.sort(key=lambda repo: repo.scope not in pending_scopes)
    for original in candidates:
        if blocked or (waiting and remaining_wait <= 0):
            emit(f"{original.scope}: deferred (previous job unresolved or wait budget exhausted)")
            continue
        repo = status.repos.get(original.scope)
        if repo is None or repo.root != original.root or not _authorized(repo, status.roots):
            emit(f"{original.scope}: skipped (outside daemon roots or unavailable)")
            ok = False
            continue
        record = state.entries.get(repo.scope, ScopeState(repo.root))
        if record.root != repo.root:
            record = ScopeState(repo.root)
        if record.pending is not None:
            outcome = _reconcile(status, repo, state, record)
            if outcome != "retry":
                emit(f"{repo.scope}: {outcome}")
                if outcome == "pending":
                    wait(repo)
                ok &= outcome in ("pending", "completed")
                continue
            record = replace(record, pending=None)
        if any(_active(job) and _same_target(job, repo) for job in status.jobs.values()):
            emit(f"{repo.scope}: pending (already queued by daemon)")
            continue
        try:
            digest = fingerprint(repo.root, allowed_roots=status.roots)
        except FingerprintUnavailable:
            emit(f"{repo.scope}: fingerprint unavailable")
            ok = False
            continue
        if not force and record.completed == digest and record.indexed_at == repo.indexed_at:
            emit(f"{repo.scope}: unchanged")
            continue
        try:
            job_id = _queue(transport, repo)
        except (RefreshError, TransportError):
            emit(f"{repo.scope}: index request failed or was not confirmed")
            blocked = waiting
            ok = False
            continue
        _save(state, repo, replace(record, pending=PendingJob(job_id, digest)))
        emit(f"{repo.scope}: queued")
        # In wait mode, reconcile before another enqueue can evict this job
        # from the daemon's ten-entry status history.
        wait(repo)
    return ok


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True, help="Existing private local state directory")
    parser.add_argument("--force", action="store_true", help="Queue an incremental job even if unchanged")
    parser.add_argument("--no-wait", action="store_true", help="Queue without polling for completion")
    parser.add_argument("--wait-timeout", type=float, default=30.0, help="Polling budget in seconds (0-300)")
    args = parser.parse_args(argv)
    if not 0 <= args.wait_timeout <= MAX_WAIT:
        parser.error("--wait-timeout must be between 0 and 300 seconds")
    try:
        transport = LocalTransport.from_env()
    except (ValueError, OSError):
        print("Invalid CoreNGN refresh URL or token-file configuration.", file=sys.stderr)
        return 2
    try:
        with locked_state(args.state_dir) as state:
            return 0 if refresh(transport, state, force=args.force,
                                wait_timeout=0 if args.no_wait else args.wait_timeout) else 1
    except (TransportError, RefreshError):
        print("Could not read the CoreNGN daemon at the configured loopback URL.", file=sys.stderr)
    except StateError as exc:
        print(f"Refresh state unavailable: {exc}.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
