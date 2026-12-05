"""engine/tests/test_hindsight_native.py — Comprehensive tests for native Hindsight routes.

Tests the Vectorize Hindsight API routes mounted at /v1/default/banks:
- Bank creation idempotency & lifecycle
- Mental models CRUD, metadata/content projection, refresh, history
- Memory retain, recall, and reflection under bank scope
- Document CRUD operations
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corengn.server.app import create_app


@pytest.fixture()
def app_and_client(tmp_path: Path):
    """Build an isolated daemon app (tmp DB + repo) with a live TestClient."""
    app = create_app(db_path=tmp_path / "hindsight_test.db", repo_root=tmp_path)
    with TestClient(app) as client:
        yield app, client


class TestHindsightBanksLifecycle:
    def test_bank_creation_idempotency_and_get(self, app_and_client):
        _, client = app_and_client

        # 1. Create bank with missions
        resp = client.put(
            "/v1/default/banks/project-alpha",
            json={
                "reflect_mission": "Reflect on project architecture",
                "retain_mission": "Retain key architectural decisions",
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["bank_id"] == "project-alpha"
        assert data["reflect_mission"] == "Reflect on project architecture"
        assert data["retain_mission"] == "Retain key architectural decisions"

        # 2. Idempotent PUT updates missions or leaves them intact
        resp2 = client.put(
            "/v1/default/banks/project-alpha",
            json={"reflectMission": "Updated reflect mission"},
        )
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["bank_id"] == "project-alpha"
        assert data2["reflect_mission"] == "Updated reflect mission"
        assert data2["retain_mission"] == "Retain key architectural decisions"

        # 3. GET /v1/default/banks/{bank_id}
        resp_get = client.get("/v1/default/banks/project-alpha")
        assert resp_get.status_code == 200
        assert resp_get.json()["bank_id"] == "project-alpha"

        # 4. GET /v1/default/banks
        resp_list = client.get("/v1/default/banks")
        assert resp_list.status_code == 200
        banks = resp_list.json()["banks"]
        assert any(b["bank_id"] == "project-alpha" for b in banks)

        # 5. Non-existent bank returns 404
        resp_404 = client.get("/v1/default/banks/non-existent-bank")
        assert resp_404.status_code == 404

        # 6. DELETE bank
        resp_del = client.delete("/v1/default/banks/project-alpha")
        assert resp_del.status_code == 200
        assert resp_del.json()["ok"] is True

        resp_get_after = client.get("/v1/default/banks/project-alpha")
        assert resp_get_after.status_code == 404


class TestHindsightMentalModels:
    def test_mental_models_crud_and_refresh(self, app_and_client):
        _, client = app_and_client

        # Initial list on empty bank returns 200 with empty items
        resp_init = client.get("/v1/default/banks/test-bank/mental-models")
        assert resp_init.status_code == 200
        assert resp_init.json()["items"] == []
        assert resp_init.json()["total"] == 0

        # Create mental model
        create_payload = {
            "id": "user-preferences",
            "name": "User Preferences",
            "source_query": "What does the user prefer in coding style?",
            "tags": ["style", "preferences"],
            "max_tokens": 500,
            "trigger": {"mode": "delta", "refresh_after_consolidation": True},
        }
        resp_create = client.post(
            "/v1/default/banks/test-bank/mental-models",
            json=create_payload,
        )
        assert resp_create.status_code == 201
        model = resp_create.json()
        assert model["id"] == "user-preferences"
        assert model["bank_id"] == "test-bank"
        assert model["name"] == "User Preferences"
        assert model["tags"] == ["style", "preferences"]
        assert model["max_tokens"] == 500

        # Fetch single model with detail=content
        resp_get = client.get("/v1/default/banks/test-bank/mental-models/user-preferences?detail=content")
        assert resp_get.status_code == 200
        assert resp_get.json()["id"] == "user-preferences"

        # Fetch single model with detail=metadata
        resp_meta = client.get("/v1/default/banks/test-bank/mental-models/user-preferences?detail=metadata")
        assert resp_meta.status_code == 200
        assert resp_meta.json()["content"] == ""

        # Refresh mental model
        resp_ref = client.post("/v1/default/banks/test-bank/mental-models/user-preferences/refresh")
        assert resp_ref.status_code == 200
        assert resp_ref.json()["id"] == "user-preferences"
        assert resp_ref.json()["last_refreshed_at"] is not None

        # History returns items
        resp_hist = client.get("/v1/default/banks/test-bank/mental-models/user-preferences/history")
        assert resp_hist.status_code == 200
        assert "items" in resp_hist.json()

        # Delete mental model
        resp_del = client.delete("/v1/default/banks/test-bank/mental-models/user-preferences")
        assert resp_del.status_code == 200
        assert resp_del.json()["ok"] is True

        resp_get_after = client.get("/v1/default/banks/test-bank/mental-models/user-preferences")
        assert resp_get_after.status_code == 404


class TestHindsightMemoriesAndRecall:
    @pytest.mark.parametrize("query, expected", [
        ("quasar spectroscopy", set()),
        ("OMP GitHub configured GitHub Copilot OAuth git SSH gh credential oh my pi migration", set()),
        ("octokit", {
            "decisions:octokit = Use the official API client",
            "Task: Configure octokit => Artifact: Use paginated API calls for long lists.",
        }),
    ])
    def test_manual_recall_requires_relevance_and_deduplicates(self, app_and_client, query, expected):
        app, client = app_and_client
        ctx = app.state.corengn
        for bank in ("omp", "global"):
            ctx.declarative.upsert_fact(
                "decisions", "octokit", "Use the official API client",
                repo_identifier=bank,
            )
        ctx.declarative.upsert_fact(
            "conventions", "shader", "Always validate graphics driver changes",
            repo_identifier="omp", memory_type="RULE", pinned=True,
        )
        for _ in range(2):
            ctx.episodic.record_episode(
                "Configure octokit", "Use paginated API calls for long lists.", repo_identifier="omp",
            )
        ctx.episodic.record_episode(
            "Inspect GPU thermals", "Record fan speed under sustained graphics load.", repo_identifier="omp",
        )

        ctx.episodic.record_episode(
            "Evaluate Ghidra", "Review the GitHub project for static analysis.", repo_identifier="omp",
        )

        response = client.post("/v1/default/banks/omp/recall", json={"query": query})
        assert response.status_code == 200
        data = response.json()
        assert data["bank_id"] == "omp"
        assert data["query"] == query
        assert data["results"] == data["memories"]
        assert data["total"] == len(data["results"])
        texts = [item["text"] for item in data["results"]]
        assert set(texts) == expected
        assert len(texts) == len(expected)

    @pytest.mark.parametrize("term", ["日本語", "città"])
    def test_manual_recall_finds_exact_unicode_episode(self, app_and_client, term):
        app, client = app_and_client
        app.state.corengn.episodic.record_episode(
            "Language configuration", f"Select {term} in the settings.", repo_identifier="omp",
        )

        response = client.post("/v1/default/banks/omp/recall", json={"query": term})
        assert response.status_code == 200
        assert [item["text"] for item in response.json()["results"]] == [
            f"Task: Language configuration => Artifact: Select {term} in the settings.",
        ]

    @pytest.mark.parametrize("first_batch_match", [False, True])
    def test_manual_recall_finds_episode_using_terms_after_first_fts_batch(self, app_and_client, first_batch_match):
        app, client = app_and_client
        app.state.corengn.episodic.record_episode(
            "API credentials", "Configure octokit with passkeys.", repo_identifier="omp",
        )
        filler = [f"unrelated{i}" for i in range(16)]
        terms = ["octokit", *filler, "passkeys"] if first_batch_match else [*filler, "octokit", "passkeys"]
        query = " ".join(terms)

        response = client.post("/v1/default/banks/omp/recall", json={"query": query})
        assert response.status_code == 200
        assert [item["text"] for item in response.json()["results"]] == [
            "Task: API credentials => Artifact: Configure octokit with passkeys.",
        ]

    def test_manual_recall_finds_fact_after_candidate_exhaustion(self, app_and_client):
        app, client = app_and_client
        facts = app.state.corengn.declarative
        facts.upsert_fact("decisions", "octokit", "Use the API client", repo_identifier="omp")
        for index in range(41):
            facts.upsert_fact(
                "conventions", f"shader-{index}", "Validate graphics drivers",
                repo_identifier="omp", memory_type="RULE", pinned=True,
            )

        response = client.post("/v1/default/banks/omp/recall", json={"query": "octokit", "limit": 1})
        assert response.status_code == 200
        assert [item["text"] for item in response.json()["results"]] == [
            "decisions:octokit = Use the API client",
        ]

    def test_manual_recall_finds_unique_episode_after_candidate_exhaustion(self, app_and_client):
        app, client = app_and_client
        episodes = app.state.corengn.episodic
        episodes.record_episode(
            "Pagination", "Add a cursor to each octokit request.",
            repo_identifier="omp", created_at="2000-01-01T00:00:00Z",
        )
        for _ in range(60):
            episodes.record_episode("octokit", "Configure the API client.", repo_identifier="omp")

        response = client.post("/v1/default/banks/omp/recall", json={"query": "octokit", "limit": 1})
        assert response.status_code == 200
        texts = [item["text"] for item in response.json()["results"]]
        assert sorted(texts) == [
            "Task: Pagination => Artifact: Add a cursor to each octokit request.",
            "Task: octokit => Artifact: Configure the API client.",
        ]

    def test_memories_retain_recall_and_reflect(self, app_and_client):
        _, client = app_and_client

        # Retain memories into test-bank
        retain_payload = {
            "items": [
                {
                    "content": "User prefers tabs over spaces for indentation and strict TypeScript typing.",
                    "documentId": "doc-pref-1",
                    "tags": ["preferences", "style"],
                },
                {
                    "content": "All API endpoints must return camelCase JSON responses.",
                    "documentId": "doc-rule-1",
                    "tags": ["conventions", "api"],
                },
            ],
            "document_tags": ["engineering"],
        }
        resp_retain = client.post("/v1/default/banks/test-bank/memories", json=retain_payload)
        assert resp_retain.status_code == 200
        data = resp_retain.json()
        assert data["ok"] is True
        assert data["retained_count"] == 2

        # Recall memories via /memories/recall
        recall_payload = {
            "query": "indentation and typing preferences",
            "budget": "mid",
            "max_tokens": 300,
        }
        resp_recall = client.post("/v1/default/banks/test-bank/memories/recall", json=recall_payload)
        assert resp_recall.status_code == 200
        rec_data = resp_recall.json()
        assert "results" in rec_data
        assert "memories" in rec_data
        assert len(rec_data["results"]) >= 1
        first_item = rec_data["results"][0]
        assert "id" in first_item
        assert "text" in first_item
        assert "score" in first_item
        assert "mentioned_at" in first_item

        # Recall memories via alternative /recall
        resp_recall2 = client.post("/v1/default/banks/test-bank/recall", json=recall_payload)
        assert resp_recall2.status_code == 200
        assert len(resp_recall2.json()["results"]) >= 1

        # Reflect on memories
        resp_reflect = client.post(
            "/v1/default/banks/test-bank/reflect",
            json={"query": "What are the indentation preferences?"},
        )
        assert resp_reflect.status_code == 200
        assert "text" in resp_reflect.json()
        assert len(resp_reflect.json()["text"]) > 0

        # List memories
        resp_list = client.get("/v1/default/banks/test-bank/memories/list")
        assert resp_list.status_code == 200
        assert "items" in resp_list.json()

        # Document CRUD
        resp_docs = client.get("/v1/default/banks/test-bank/documents")
        assert resp_docs.status_code == 200
        docs = resp_docs.json()["items"]
        assert len(docs) >= 1

        doc_id = docs[0]["id"]
        resp_doc = client.get(f"/v1/default/banks/test-bank/documents/{doc_id}")
        assert resp_doc.status_code == 200
        assert resp_doc.json()["id"] == doc_id

        resp_patch = client.patch(
            f"/v1/default/banks/test-bank/documents/{doc_id}",
            json={"tags": ["updated-tag"]},
        )
        assert resp_patch.status_code == 200
        assert "updated-tag" in resp_patch.json()["tags"]

        resp_doc_del = client.delete(f"/v1/default/banks/test-bank/documents/{doc_id}")
        assert resp_doc_del.status_code == 200
        assert resp_doc_del.json()["ok"] is True
