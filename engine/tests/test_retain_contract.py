"""HTTP contract for explicit facts and retention outcomes."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corengn.server.app import create_app


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CORENGN_AUTH_TOKEN", raising=False)
    (tmp_path / ".env").touch()
    with TestClient(create_app(db_path=tmp_path / "retain.db", repo_root=tmp_path)) as test_client:
        yield test_client


@pytest.mark.parametrize("route", ["/retain", "/memory/retain"])
@pytest.mark.parametrize(
    "fields",
    [
        {"key": " ", "value": "userò UTF-8"},
        {"category": "conventions", "value": False},
        {"category": " ", "key": "example", "value": 0},
    ],
)
def test_incomplete_fact_is_rejected_without_persistence(client, route, fields):
    response = client.post(route, json={"mental_model": "project-conventions", **fields})
    assert response.status_code == 422
    assert response.json()["retained"] is False
    assert response.json()["reason"] == "incomplete_fact"
    assert client.get("/memory/facts").json() == []
    assert client.get("/memory/episodes").json() == []


@pytest.mark.parametrize("value", ["userò UTF-8", False, 0, {"città": "Forlì"}])
def test_explicit_fact_round_trips_json_value(client, value):
    response = client.post("/retain", json={"category": "conventions", "key": "example", "value": value})
    assert response.status_code == 200
    assert response.json()["retained"] is True
    assert response.json()["reason"] is None
    if isinstance(value, str):
        assert value.encode("utf-8") in response.request.content
    facts = client.get("/memory/facts", params={"category": "conventions"}).json()
    assert len(facts) == 1
    assert facts[0]["key"] == "example"
    assert type(facts[0]["value"]) is type(value)
    assert facts[0]["value"] == value


@pytest.mark.parametrize("route", ["/retain", "/memory/retain"])
@pytest.mark.parametrize("value", ["ok", False, 0, {"città": "Forlì"}])
def test_omitted_category_defaults_to_general(client, route, value):
    response = client.post(route, json={"key": "example", "value": value})
    assert response.status_code == 200
    assert response.json()["retained"] is True
    assert response.json()["tier"] == "declarative"
    facts = client.get("/memory/facts", params={"category": "general"}).json()
    assert len(facts) == 1
    assert facts[0]["key"] == "example"
    assert type(facts[0]["value"]) is type(value)
    assert facts[0]["value"] == value
    assert client.get("/memory/facts", params={"category": "conventions"}).json() == []


def test_empty_ingestion_is_an_intentional_discard(client):
    response = client.post("/retain", json={})
    assert response.status_code == 200
    assert response.json()["retained"] is False
    assert response.json()["reason"] == "empty_payload_after_strip"


def test_pinned_fact_conflict_keeps_409(client):
    payload = {"category": "conventions", "key": "example", "value": "original", "pinned": True}
    assert client.post("/retain", json=payload).status_code == 200
    response = client.post("/retain", json={**payload, "value": "replacement"})
    assert response.status_code == 409
    assert response.json()["error"] == "pinned_memory_conflict"
    assert client.get("/memory/facts").json()[0]["value"] == "original"
