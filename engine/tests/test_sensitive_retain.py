"""Sensitive-data coverage for the common daemon retain path."""

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corengn.server.app import create_app

EMAIL = "user@example.test"
SECRET = "dummy-credential"


def make_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str):
    monkeypatch.delenv("CORENGN_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("CORENGN_SENSITIVE_PACKS", raising=False)
    monkeypatch.delenv("CORENGN_SENSITIVE_PATTERNS_FILE", raising=False)
    monkeypatch.setenv("CORENGN_SENSITIVE_FILTER", mode)
    (tmp_path / ".env").touch()
    return create_app(db_path=tmp_path / "retain.db", repo_root=tmp_path)


@pytest.mark.parametrize("route", ["/retain", "/memory/retain"])
@pytest.mark.parametrize("field", ["value", "key", "category", "repo_identifier", "git_branch", "task"])
def test_reject_precedes_routing_and_storage(tmp_path, monkeypatch, caplog, route, field):
    app = make_app(tmp_path, monkeypatch, "reject")
    with TestClient(app) as client:
        def unexpected(*args, **kwargs):
            pytest.fail("rejected input reached the sandbox")

        monkeypatch.setattr(app.state.corengn.decision.sandbox, "validate_artifact", unexpected)
        payload = {"key": "example", "value": "safe", field: EMAIL}
        if field == "value":
            payload[field] = {"items": [{"note": EMAIL}]}
        response = client.post(route, json=payload)
        assert response.status_code == 200
        assert response.json()["retained"] is False
        assert response.json()["reason"] == "sensitive_data_rejected"
        assert response.json()["categories"] == ["email address"]
        assert response.json()["system1_verdict"] == {}
        assert EMAIL not in response.text
        assert EMAIL not in caplog.text
        with sqlite3.connect(tmp_path / "retain.db") as conn:
            assert conn.execute("SELECT count(*) FROM declarative_facts").fetchone() == (0,)
        assert client.get("/memory/episodes").json() == []


@pytest.mark.parametrize("mode", ["off", "redact"])
def test_nested_redaction_preserves_json_types(tmp_path, monkeypatch, caplog, mode):
    with TestClient(make_app(tmp_path, monkeypatch, mode)) as client:
        response = client.post("/retain", json={"key": "example", "value": {"items": [
            {"note": EMAIL, "detail": f"password: {SECRET}"}, False, 0,
        ]}})
        assert response.status_code == 200
        assert response.json()["retained"] is True
        facts = client.get("/memory/facts", params={"category": "general"})
        items = facts.json()[0]["value"]["items"]
        assert items[1] is False and type(items[2]) is int and items[2] == 0
        if mode == "off":
            assert items[0] == {"note": EMAIL, "detail": f"password: {SECRET}"}
        else:
            assert items[0] == {"note": "[REDACTED:email address]", "detail": "[REDACTED:credential assignment]"}
            assert EMAIL not in facts.text + response.text + caplog.text
            assert SECRET not in facts.text + response.text + caplog.text


def test_redact_rejects_sensitive_identity(tmp_path, monkeypatch):
    with TestClient(make_app(tmp_path, monkeypatch, "redact")) as client:
        response = client.post("/retain", json={"key": EMAIL, "value": 0})
        assert response.json()["reason"] == "sensitive_data_rejected"
        assert EMAIL not in response.text
        assert client.get("/memory/facts").json() == []


def test_redacts_before_sandbox(tmp_path, monkeypatch):
    app = make_app(tmp_path, monkeypatch, "redact")
    with TestClient(app) as client:
        sandbox = app.state.corengn.decision.sandbox
        validate = sandbox.validate_artifact
        seen = []

        def observe(text):
            seen.append(text)
            return validate(text)

        monkeypatch.setattr(sandbox, "validate_artifact", observe)
        response = client.post("/retain", json={
            "category": "conventions", "key": "example", "artifact": f"Contact {EMAIL} for reviews.",
        })
        assert response.json()["retained"] is True
        expected = "Contact [REDACTED:email address] for reviews."
        assert set(seen) == {expected}
        assert client.get("/memory/facts").json()[0]["value"] == expected


def test_match_formed_by_joining_fields_rejects_without_persistence(tmp_path, monkeypatch):
    with TestClient(make_app(tmp_path, monkeypatch, "redact")) as client:
        response = client.post("/retain", json={"task": "password:", "artifact": SECRET, "pinned": True})
        assert response.json()["reason"] == "sensitive_data_rejected"
        assert SECRET not in response.text
        assert client.get("/memory/facts").json() == []
        assert client.get("/memory/episodes").json() == []


def test_invalid_mode_fails_before_database_initialization(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="CORENGN_SENSITIVE_FILTER"):
        make_app(tmp_path, monkeypatch, "bad-mode")
    assert not (tmp_path / "retain.db").exists()
