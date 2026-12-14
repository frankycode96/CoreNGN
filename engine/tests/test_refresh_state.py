"""Exercise durable refresh state in private temporary directories only."""

import json
import os
import subprocess
import sys

import pytest
from adapters.refresh import refresh_state as state

SCOPE = "a" * 12
COMPLETED = "a" * 64
PENDING = "b" * 64


@pytest.fixture
def private(tmp_path):
    root = tmp_path / "private"
    root.mkdir(mode=0o700)
    return root


def test_state_round_trips_completed_and_pending_separately(private):
    path = private / state.STATE_NAME
    entry = state.ScopeState(str(private), COMPLETED, "2026-01-02T03:04:05Z", state.PendingJob("job-1", PENDING))
    with state.locked_state(private) as locked:
        assert locked.entries == {}
        assert not path.exists()
        locked.entries[SCOPE] = entry
        locked.save()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == state.STATE_VERSION
    assert payload["repos"][SCOPE]["completed"] == COMPLETED
    assert payload["repos"][SCOPE]["pending"]["fingerprint"] == PENDING
    with state.locked_state(private) as reopened:
        assert reopened.entries == {SCOPE: entry}
    with pytest.raises(state.StateError, match="not locked"):
        locked.save()
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_single_writer_blocks_a_second_process_and_releases_on_exit(private):
    code = """
import sys
from adapters.refresh.refresh_state import StateBusy, locked_state
try:
    with locked_state(sys.argv[1]):
        print('acquired')
except StateBusy:
    print('busy')
"""

    def run_child():
        return subprocess.check_output(  # noqa: S603 - fixed child fixture under temporary storage
            [sys.executable, "-c", code, str(private)], timeout=5,
        ).strip()

    with state.locked_state(private):
        assert run_child() == b"busy"
    assert run_child() == b"acquired"


def test_pre_replace_failure_preserves_previous_snapshot(private, monkeypatch):
    path = private / state.STATE_NAME
    with state.locked_state(private) as locked:
        locked.entries[SCOPE] = state.ScopeState(str(private), COMPLETED)
        locked.save()
        previous = path.read_bytes()

        def fail(*args):
            raise PermissionError("test replacement failure")

        monkeypatch.setattr(os, "replace", fail)
        locked.entries[SCOPE] = state.ScopeState(str(private), PENDING)
        with pytest.raises(state.StateError, match="save"):
            locked.save()
    assert path.read_bytes() == previous
    assert list(private.glob(".refresh-state-*")) == []


@pytest.mark.parametrize("data", [b"{", b'{"version":2,"repos":{}}', b'{"version":1,"repos":{"wrong":{}}}'])
def test_corrupt_or_unknown_state_is_not_silently_overwritten(private, data):
    path = private / state.STATE_NAME
    with os.fdopen(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600), "wb") as stream:
        stream.write(data)
    with pytest.raises(state.StateError), state.locked_state(private):
        pytest.fail("must not acquire an unusable state")
    assert path.read_bytes() == data


@pytest.mark.skipif(os.name != "posix", reason="POSIX private-directory mode")
def test_rejects_non_private_directory(private):
    private.chmod(0o750)
    with pytest.raises(state.StateError, match="owner-only"), state.locked_state(private):
        pytest.fail("must not use a directory with shared permissions")
    assert not list(private.iterdir())


def test_rejects_symlinked_state_without_touching_target(private, tmp_path):
    target = tmp_path / "outside"
    target.write_bytes(b"outside")
    try:
        (private / state.STATE_NAME).symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available to the test account")
    with pytest.raises(state.StateError, match="regular files"), state.locked_state(private):
        pytest.fail("must not use a linked state file")
    assert target.read_bytes() == b"outside"
