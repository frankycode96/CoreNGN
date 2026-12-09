"""Phase A — Hindsight-compatible REST adapter & telemetry daemon tests.

Covers the four acceptance groups for the CoreNGN Exobrain daemon:
1. ``GET /health`` (zero-VRAM + WAL verification) and ``GET /models`` contract.
2. ``POST /retain`` strips transient reasoning blocks and persists atomic tuples.
3. ``GET|POST /recall`` honours the strict < 300 token ceiling and maps mental models.
4. The ``/ws/tracer`` WebSocket streams live ``memory_transaction`` frames during
   retain/recall/pipeline activity (plus SSE route availability).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corengn.api.server import create_app


@pytest.fixture()
def app_and_client(tmp_path: Path):
    """Build an isolated daemon app (tmp DB + repo) with a live TestClient."""
    app = create_app(db_path=tmp_path / "phase_a.db", repo_root=tmp_path)
    with TestClient(app) as client:
        yield app, client


# ---------------------------------------------------------------------------
# Group 1: Health & models contract
# ---------------------------------------------------------------------------


class TestHealthAndModels:
    def test_health_zero_vram_and_wal(self, app_and_client):
        _, client = app_and_client
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()

        # Zero-VRAM invariant + WAL verification.
        assert body["vram_bytes_used"] == 0
        assert body["wal_status"] == "WAL"
        assert body["status"] in {"ok", "degraded"}
        assert body["uptime_seconds"] >= 0.0
        assert body["active_sessions"] >= 0

    def test_models_contract(self, app_and_client):
        _, client = app_and_client
        resp = client.get("/models")
        assert resp.status_code == 200
        body = resp.json()

        names = [m["name"] for m in body["mental_models"]]
        assert "user-preferences" in names
        assert "project-conventions" in names
        assert "project-decisions" in names
        # Every descriptor is a mental-model kind with a config block.
        for mm in body["mental_models"]:
            assert mm["kind"] == "mental-model"
            assert isinstance(mm["config"], dict)

        s1 = body["system1_runtime"]
        assert s1["backend"] == "local_embedded"
        assert s1["vector_dim"] > 0


# ---------------------------------------------------------------------------
# Group 2: Retain strips transient reasoning & persists atomic tuples
# ---------------------------------------------------------------------------


class TestRetainStripsReasoning:
    def test_retain_strips_think_blocks(self, app_and_client):
        _, client = app_and_client
        resp = client.post(
            "/retain",
            json={
                "turns": [
                    {
                        "role": "assistant",
                        "content": (
                            "<thinking>hmm, let me reason...\n"
                            "I should store this preference</thinking>\n"
                            "Done. Saved the preference."
                        ),
                    }
                ],
                "mental_model": "user-preferences",
                "category": "preferences",
                "key": "indentation_style",
            },
        )
        assert resp.status_code == 200
        body = resp.json()

        # The <thinking>...</thinking> region must be stripped (chars removed).
        assert body["stripped_reasoning_chars"] > 0
        assert body["retained"] is True
        assert body["tier"] in {"declarative", "episodic"}
        assert body["record_id"] > 0

    def test_retain_persists_declarative_fact(self, app_and_client):
        _, client = app_and_client
        resp = client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "always use 4-space indentation"}],
                "mental_model": "user-preferences",
                "category": "preferences",
                "key": "indentation_style",
            },
        )
        assert resp.status_code == 200

        # The fact is now visible through the curation listing endpoint.
        facts = client.get("/memory/facts").json()
        assert any(f["key"] == "indentation_style" for f in facts)

    def test_retain_discards_empty_payload(self, app_and_client):
        _, client = app_and_client
        resp = client.post(
            "/retain",
            json={"turns": [{"role": "user", "content": "<thinking>only reasoning</thinking>"}]},
        )
        assert resp.status_code == 200
        body = resp.json()
        # After stripping, nothing durable remains -> retained=False.
        assert body["retained"] is False


# ---------------------------------------------------------------------------
# Group 3: Recall honours the strict < 300 token ceiling & maps Mental Models
# ---------------------------------------------------------------------------


class TestRecallTokenCeiling:
    def test_recall_under_300_tokens_with_large_artifacts(self, app_and_client):
        _, client = app_and_client

        # Ingest a large episodic artifact (well beyond the recall budget).
        big_artifact = "The cache uses an LRU eviction policy with TTL-based expiry. " * 60
        resp = client.post(
            "/retain",
            json={
                "task": "Implement a complex caching layer",
                "artifact": big_artifact,
                "mental_model": "project-decisions",
            },
        )
        assert resp.status_code == 200

        rec = client.get("/recall?query=cache+eviction&limit=10").json()
        # Strict ceiling: estimated tokens MUST be < 300.
        assert rec["estimated_tokens"] < 300
        assert rec["max_token_ceiling"] <= 299

    def test_recall_mental_models_populated(self, app_and_client):
        _, client = app_and_client
        client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "prefer snake_case naming"}],
                "mental_model": "project-conventions",
                "category": "conventions",
                "key": "naming_style",
            },
        )

        rec = client.get("/recall?query=naming+style").json()
        assert rec["estimated_tokens"] < 300
        # The mental_models map is keyed by the mental-model taxonomy values.
        models_map = rec["mental_models"]
        assert "project-conventions" in models_map
        # At least one item was recalled and mapped to a mental model.
        total_items = sum(len(v) for v in models_map.values())
        assert total_items >= 1

    def test_recall_requires_query(self, app_and_client):
        _, client = app_and_client
        resp = client.get("/recall")
        assert resp.status_code == 422

    def test_recall_post_variant(self, app_and_client):
        _, client = app_and_client
        client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "use PostgreSQL for persistence"}],
                "mental_model": "project-decisions",
                "category": "decisions",
                "key": "database_choice",
            },
        )

        resp = client.post("/recall", json={"query": "persistence database"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["estimated_tokens"] < 300


# ---------------------------------------------------------------------------
# Group 4: /ws/tracer streams live memory_transaction frames
# ---------------------------------------------------------------------------


class TestTracerWebSocket:
    def test_ws_welcome_and_live_retain_frame(self, app_and_client):
        app, client = app_and_client
        with client.websocket_connect("/ws/tracer") as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "welcome"
            assert isinstance(welcome["replay"], list)

            # Ping/pong command handling.
            ws.send_text(json.dumps({"action": "ping"}))
            pong = ws.receive_json()
            assert pong["type"] == "pong"

            # A concurrent retain must stream a live memory_transaction frame.
            resp = client.post(
                "/retain",
                json={
                    "turns": [{"role": "user", "content": "store this decision"}],
                    "mental_model": "project-decisions",
                    "category": "decisions",
                    "key": "ws_decision",
                },
            )
            assert resp.status_code == 200

            frame = ws.receive_json()
            assert frame["event_type"] == "memory_transaction"
            assert frame["payload"]["action"] == "retain"

            # The base publisher's keyword must deliver to the same subscribers.
            event = app.state.corengn.bus.publish_sync(event_or_type="test_probe")
            probe = ws.receive_json()
            assert probe["event_type"] == "test_probe"
            assert probe["seq"] == event["seq"] == frame["seq"] + 1

    def test_ws_live_recall_frame(self, app_and_client):
        _, client = app_and_client
        with client.websocket_connect("/ws/tracer") as ws:
            welcome = ws.receive_json()  # consume welcome frame
            assert welcome["type"] == "welcome"

            resp = client.get("/recall?query=anything")
            assert resp.status_code == 200

            frame = ws.receive_json()
            assert frame["event_type"] == "memory_transaction"
            assert frame["payload"]["action"] == "recall"

    def test_pipeline_run_streams_node_transitions(self, app_and_client):
        _, client = app_and_client
        with client.websocket_connect("/ws/tracer") as ws:
            welcome = ws.receive_json()  # consume welcome frame
            assert welcome["type"] == "welcome"

            resp = client.post(
                "/pipeline/run", json={"task": "Summarize the project conventions."}
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] in {"consolidated", "validated"}
            # The audit trail must include all four macro-FSM nodes.
            node_names = {e["node"] for e in body["audit_trail"]}
            assert "Context_Loader" in node_names
            assert "SubWorker_Node" in node_names
            assert "System1_Gatekeeper" in node_names
            assert "Episodic_Consolidator" in node_names

            # Live node_transition frames were broadcast on the bus.
            saw_node_transition = False
            for _ in range(20):
                frame = ws.receive_json()
                if frame["event_type"] == "node_transition":
                    saw_node_transition = True
                    break
            assert saw_node_transition

    def test_sse_route_available(self, app_and_client):
        _, client = app_and_client
        # The SSE tracer route must be present and stream text/event-stream.
        with client.stream("GET", "/ws/tracer/sse") as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            first_chunk = next(resp.iter_text())
            # First SSE frame is the welcome/replay frame.
            assert "welcome" in first_chunk
