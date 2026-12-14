"""Startup storage reporting is advisory and preserves path selection."""

import logging
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corengn.server.app import create_app
from corengn.server.storage_diagnostics import _warn_storage_permissions

LOGGER = "uvicorn.error.corengn.storage"


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for key in (
        "CORENGN_GRAPH_DB", "CORENGN_GRAPH_CACHE_DIR", "CORENGN_GRAPH_HTML_DIR",
        "CORENGN_DB_PATH", "AGENT_BRIDGE_DB_PATH", "CORENGN_AUTH_TOKEN",
    ):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").touch()
    return tmp_path


def test_lifespan_reports_effective_paths_without_changing_env_resolution(isolated_env, monkeypatch, caplog):
    root = isolated_env.resolve()
    memory_db = root / "custom" / "memory.db"
    monkeypatch.setenv("CORENGN_DB_PATH", str(memory_db))
    app = create_app(repo_root=root)
    with caplog.at_level(logging.INFO, logger=LOGGER), TestClient(app) as client:
        assert client.get("/health").status_code == 200
    graph_dir = root / ".corengn"
    for label, path in {
        "Memory database": memory_db,
        "Graph database": graph_dir / "graph.db",
        "Graph cache": graph_dir / "graphify-cache",
        "Graph HTML": graph_dir / "graph-html",
    }.items():
        assert f"{label}: {path}" in caplog.messages
    assert memory_db.is_file()
    assert (graph_dir / "graph.db").is_file()
    assert not (memory_db.parent / "graph.db").exists()


def test_in_memory_graph_reports_sentinel_and_missing_directories_are_nonfatal(isolated_env, monkeypatch, caplog):
    monkeypatch.setenv("CORENGN_GRAPH_DB", ":memory:")
    missing = isolated_env / "uncreated"
    monkeypatch.setenv("CORENGN_GRAPH_CACHE_DIR", str(missing))
    monkeypatch.setenv("CORENGN_GRAPH_HTML_DIR", str(missing))
    with caplog.at_level(logging.DEBUG, logger=LOGGER), TestClient(
        create_app(db_path=isolated_env / "memory.db", repo_root=isolated_env)
    ) as client:
        assert client.get("/health").status_code == 200
    assert "Graph database: :memory:" in caplog.messages
    assert f"Graph cache: {missing.resolve()}" in caplog.messages
    assert f"Graph HTML: {missing.resolve()}" in caplog.messages
    assert not missing.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX permission modes")
def test_permission_warnings_are_advisory_and_deduplicated(isolated_env, monkeypatch, caplog):
    for name in ("private", "shared"):
        directory = isolated_env / name
        directory.mkdir()
        directory.chmod(0o700 if name == "private" else 0o750)
    private, shared = (isolated_env / name for name in ("private", "shared"))
    monkeypatch.setenv("CORENGN_GRAPH_DB", str(shared / "graph.db"))
    monkeypatch.setenv("CORENGN_GRAPH_CACHE_DIR", str(shared))
    monkeypatch.setenv("CORENGN_GRAPH_HTML_DIR", str(private))
    with TestClient(create_app(db_path=shared / "memory.db", repo_root=isolated_env)) as client:
        assert client.get("/health").status_code == 200
    warnings = [message for message in caplog.messages if "group or other permission bits" in message]
    assert warnings == [f"Storage directory has group or other permission bits set: {shared.resolve()}"]
    assert shared.stat().st_mode & 0o777 == 0o750
    assert private.stat().st_mode & 0o777 == 0o700


def test_unreadable_directory_diagnostic_is_nonfatal(tmp_path, monkeypatch, caplog):
    target = tmp_path / "inaccessible"
    original_stat = Path.stat

    def stat_with_error(self, *args, **kwargs):
        if self == target:
            raise PermissionError("test stat failure")
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat_with_error)
    _warn_storage_permissions({target}, platform="posix")
    assert f"Could not check storage directory permissions: {target}" in caplog.messages


def test_windows_acl_not_evaluated(tmp_path, monkeypatch, caplog):
    def unexpected_stat(*args, **kwargs):
        pytest.fail("must not infer Windows ACLs from permission bits")

    with monkeypatch.context() as patch, caplog.at_level(logging.INFO, logger=LOGGER):
        patch.setattr(Path, "stat", unexpected_stat)
        _warn_storage_permissions({tmp_path}, platform="nt")
    assert "Storage permissions: ACLs not evaluated on this platform" in caplog.messages
