"""Integration, incremental indexing, memory-linking, and security tests for CoreNGN Code Graph."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from corengn.server.app import create_app


def _make_sample_repo(root: Path) -> Path:
    repo = root / "sample_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "wal_pool.py").write_text(
        "class SQLiteWALPool:\n    def execute(self, sql: str) -> str:\n        return sql\n",
        encoding="utf-8",
    )
    (repo / "src" / "backend.py").write_text(
        "from src.wal_pool import SQLiteWALPool\n\n"
        "class BackendManager:\n"
        "    def __init__(self) -> None:\n"
        "        self.pool = SQLiteWALPool()\n"
        "    def get_health(self) -> str:\n"
        "        return self.pool.execute('SELECT 1')\n",
        encoding="utf-8",
    )
    return repo


def _wait_index_done(client: TestClient, job_id: str, headers: dict[str, str] | None = None) -> dict:
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        res = client.get("/graph/status", headers=headers or {})
        assert res.status_code == 200
        data = res.json()
        for job in data.get("recent_jobs", []):
            if job.get("job_id") == job_id and job.get("status") in {"completed", "failed"}:
                return job
        time.sleep(0.05)
    raise AssertionError(f"Graph index job {job_id} did not finish within timeout")


def test_code_graph_indexing_queries_incremental_and_memory_linking(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _make_sample_repo(tmp_path)
    monkeypatch.setenv("CORENGN_GRAPH_ROOTS", str(tmp_path))
    monkeypatch.delenv("CORENGN_AUTH_TOKEN", raising=False)

    app = create_app(db_path=tmp_path / "memory.db")
    with TestClient(app) as client:
        # 1. Schedule background indexing
        idx_res = client.post("/graph/index", json={"repo_path": str(repo)})
        assert idx_res.status_code == 202
        job_info = idx_res.json()
        scope = job_info["scope"]
        finished = _wait_index_done(client, job_info["job_id"])
        assert finished["status"] == "completed"
        assert finished["report"]["changed"] == 2
        assert finished["report"]["nodes_count"] >= 3
        assert not (repo / "graphify-out").exists()

        # 2. Search, neighbors, path, impact, context, HTML export
        sr = client.get("/graph/search", params={"repo": scope, "q": "SQLiteWALPool"})
        assert sr.status_code == 200
        assert any("SQLiteWALPool" in n["label"] for n in sr.json()["nodes"])

        nb = client.get("/graph/neighbors", params={"repo": scope, "node": "BackendManager", "depth": 2})
        assert nb.status_code == 200
        assert nb.json()["node"] is not None

        imp = client.get("/graph/impact", params={"repo": scope, "node": "SQLiteWALPool", "depth": 3})
        assert imp.status_code == 200
        assert "target" in imp.json()

        path = client.get(
            "/graph/path",
            params={"repo": scope, "from": "BackendManager", "to": "get_health"},
        )
        assert path.status_code == 200
        assert path.json()["found"] is True

        ctx = client.get("/graph/context", params={"repo": scope, "q": "SQLiteWALPool", "budget": 600})
        assert ctx.status_code == 200
        assert 0 < ctx.json()["char_count"] <= 600

        html_res = client.post("/graph/export-html", json={"repo": scope})
        assert html_res.status_code == 200
        html_path = Path(html_res.json()["path"])
        assert html_path.exists()

        # 3. Incremental re-index after changing 1 file
        (repo / "src" / "backend.py").write_text(
            "from src.wal_pool import SQLiteWALPool\n\n"
            "class BackendManager:\n"
            "    def get_health(self) -> str:\n"
            "        return SQLiteWALPool().execute('OK')\n",
            encoding="utf-8",
        )
        idx_res2 = client.post("/graph/index", json={"repo_path": str(repo)})
        assert idx_res2.status_code == 202
        finished2 = _wait_index_done(client, idx_res2.json()["job_id"])
        assert finished2["status"] == "completed"
        assert finished2["report"]["changed"] == 1
        assert finished2["report"]["unchanged"] == 1
        assert not (repo / "graphify-out").exists()

        # 4. Hindsight retain -> memory link -> recall(include_code_context=True)
        retain_res = client.post(
            "/retain",
            json={
                "category": "architecture",
                "key": "wal_pool_usage",
                "value": "BackendManager in src/backend.py calls SQLiteWALPool for persistence.",
                "pinned": False,
            },
        )
        assert retain_res.status_code == 200
        assert retain_res.json()["retained"] is True

        recall_res = client.post(
            "/recall",
            json={"query": "SQLiteWALPool", "include_code_context": True},
        )
        assert recall_res.status_code == 200
        recall_data = recall_res.json()
        assert recall_data["estimated_tokens"] < 300
        assert 1 <= len(recall_data["code_context"]) <= 20
        assert all("linked_episode_id" in node for node in recall_data["code_context"])

        # Native Hindsight bank retain + recall returns direct code links (<=5) only when include_code_context=True
        bank_retain = client.post(
            "/v1/default/banks/global/memories",
            json={
                "items": [
                    {
                        "content": "Architecture note: BackendManager in src/backend.py "
                        "delegates persistence to SQLiteWALPool.",
                        "context": "architecture",
                    }
                ]
            },
        )
        assert bank_retain.status_code == 200

        bank_with_cc = client.post(
            "/v1/default/banks/global/recall",
            json={
                "query": "SQLiteWALPool",
                "include_code_context": True,
                "repo_identifier": repo.name,
            },
        )
        assert bank_with_cc.status_code == 200
        bank_cc_data = bank_with_cc.json()
        assert len(bank_cc_data.get("memories", [])) >= 1
        assert 1 <= len(bank_cc_data.get("code_context", [])) <= 5
        assert all("linked_episode_id" in node for node in bank_cc_data["code_context"])

        bank_no_cc = client.post(
            "/v1/default/banks/global/recall",
            json={"query": "SQLiteWALPool", "include_code_context": False},
        )
        assert bank_no_cc.status_code == 200
        assert "code_context" not in bank_no_cc.json()

        # Non-code memory without direct links must NOT trigger FTS noise even when query mentions a symbol
        client.post(
            "/v1/default/banks/prefs_only/memories",
            json={
                "items": [
                    {
                        "content": "Preference: user prefers concise Italian responses.",
                        "context": "preferences",
                    }
                ]
            },
        )
        non_code_recall = client.post(
            "/v1/default/banks/prefs_only/recall",
            json={
                "query": "SQLiteWALPool concise Italian responses",
                "include_code_context": True,
                "repo_identifier": repo.name,
            },
        )
        assert non_code_recall.status_code == 200
        assert len(non_code_recall.json().get("memories", [])) >= 1
        assert non_code_recall.json().get("code_context", []) == []

        # 5. Delete repo graph cleanly & verify purge endpoint
        del_res = client.delete("/graph/repo", params={"repo": scope})
        assert del_res.status_code == 200
        assert del_res.json()["deleted"] is True

        purge_res = client.post("/graph/purge")
        assert purge_res.status_code == 200
        assert purge_res.json()["deleted_repos"] == 0


def test_code_graph_security_allowlist_traversal_and_auth(tmp_path: Path, monkeypatch) -> None:
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    monkeypatch.setenv("CORENGN_GRAPH_ROOTS", str(allowed_dir))
    monkeypatch.setenv("CORENGN_AUTH_TOKEN", "top-secret-graph-token")

    app = create_app(db_path=tmp_path / "memory.db")
    headers = {"Authorization": "Bearer top-secret-graph-token"}

    with TestClient(app) as client:
        # Unauthenticated requests rejected with 401
        assert client.get("/graph/status").status_code == 401
        assert client.post("/graph/index", json={"repo_path": str(allowed_dir)}).status_code == 401

        # Path outside allowlist rejected with 403
        r_outside = client.post(
            "/graph/index",
            json={"repo_path": str(outside_dir)},
            headers=headers,
        )
        assert r_outside.status_code == 403

        # Path traversal ('..') rejected with 400
        r_trav = client.post(
            "/graph/index",
            json={"repo_path": f"{allowed_dir}/../outside"},
            headers=headers,
        )
        assert r_trav.status_code == 400
