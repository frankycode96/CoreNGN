"""Native ingestion must not bypass the daemon's sensitive-data guard."""

import json
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from corengn.api.schemas import MemoryRetainRequest
from corengn.server.app import create_app

EMAIL = "user@example.test"
SAFE = "Project convention: use tabs when editing the configuration templates."
BANKS = "/v1/default/banks"


@pytest.fixture
def native_app(tmp_path, monkeypatch):
    monkeypatch.delenv("CORENGN_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("CORENGN_SENSITIVE_PACKS", raising=False)
    monkeypatch.delenv("CORENGN_SENSITIVE_PATTERNS_FILE", raising=False)
    (tmp_path / ".env").touch()

    def create(mode):
        monkeypatch.setenv("CORENGN_SENSITIVE_FILTER", mode)
        return create_app(db_path=tmp_path / "native.db", repo_root=tmp_path)

    return create


@pytest.mark.parametrize("mode", ["reject", "redact"])
@pytest.mark.parametrize("identity", ["bank", "branch", "document"])
def test_native_sensitive_identity_is_not_stored_or_echoed(native_app, caplog, mode, identity):
    app = native_app(mode)
    bank = EMAIL if identity == "bank" else "test-bank"
    item = {"content": SAFE, "documentId": EMAIL if identity == "document" else "safe-doc"}
    body = {"items": [item]}
    if identity == "branch":
        body["git_branch"] = EMAIL
    with TestClient(app) as client:
        response = client.post(f"{BANKS}/{quote(bank, safe='')}/memories", json=body)
        assert response.status_code == 200
        assert response.json()["items"] == [{
            "retained": False, "reason": "sensitive_data_rejected", "categories": ["email address"],
        }]
        assert "bank_id" not in response.json()
        assert EMAIL not in response.text + caplog.text
        with app.state.corengn.engine.connection() as conn:
            assert conn.execute("SELECT id FROM hindsight_documents").fetchall() == []
            assert conn.execute("SELECT bank_id FROM hindsight_banks WHERE bank_id = ?", (EMAIL,)).fetchall() == []


@pytest.mark.parametrize("field", ["content", "tags", "metadata", "document_tags"])
@pytest.mark.parametrize("doc_id", [None, "safe-doc"])
def test_native_reject_does_not_persist_any_payload_fields(native_app, caplog, field, doc_id):
    app = native_app("reject")
    item = {"content": SAFE, "document_id": doc_id}
    body = {"items": [item]}
    if field == "metadata":
        item[field] = {"nested": [{"note": EMAIL}]}
    elif field == "content":
        item[field] = f"{SAFE} Contact {EMAIL}."
    elif field == "document_tags":
        body[field] = [EMAIL]
    else:
        item[field] = [EMAIL]
    with TestClient(app) as client:
        response = client.post(f"{BANKS}/test-bank/memories", json=body)
        assert response.json()["items"] == [{
            "retained": False, "reason": "sensitive_data_rejected", "categories": ["email address"],
        }]
        assert EMAIL not in response.text + caplog.text
        with app.state.corengn.engine.connection() as conn:
            for table in ("hindsight_documents", "declarative_facts", "episodic_artifacts"):
                assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] == 0  # noqa: S608


@pytest.mark.parametrize("mode", ["off", "redact"])
def test_native_document_sanitizes_before_upsert(native_app, caplog, mode):
    app = native_app(mode)
    with TestClient(app) as client:
        response = client.post(f"{BANKS}/test-bank/memories", json={"items": [{
            "content": f"{SAFE} Contact {EMAIL} for reviews.", "documentId": "safe-doc",
            "metadata": {"nested": [{"contact": EMAIL, "enabled": False}]}, "tags": [EMAIL],
        }]})
        assert response.status_code == 200
        item = response.json()["items"][0]
        assert item["retained"] is True
        assert item["document_id"] == "safe-doc"
        with app.state.corengn.engine.connection() as conn:
            row = conn.execute("SELECT content, tags_json, metadata_json FROM hindsight_documents").fetchone()
        expected = EMAIL if mode == "off" else "[REDACTED:email address]"
        assert row["content"] == f"{SAFE} Contact {expected} for reviews."
        assert json.loads(row["tags_json"]) == [expected]
        assert json.loads(row["metadata_json"]) == {"nested": [{"contact": expected, "enabled": False}]}
        if mode == "redact":
            assert EMAIL not in response.text + caplog.text


def test_common_sensitive_rejection_leaves_existing_document_unchanged(native_app, monkeypatch):
    app = native_app("redact")
    ctx = app.state.corengn
    with TestClient(app) as client:
        url = f"{BANKS}/test-bank/memories"
        item = {"content": SAFE, "documentId": "safe-doc"}
        assert client.post(url, json={"items": [item]}).json()["items"][0]["document_id"] == "safe-doc"
        rejection = ctx.retain(MemoryRetainRequest(key=EMAIL, value=0))
        monkeypatch.setattr(ctx, "retain", lambda *args, **kwargs: rejection)
        response = client.post(url, json={"items": [{**item, "content": "Replacement draft."}]})
        assert response.json()["items"] == [{
            "retained": False, "reason": "sensitive_data_rejected", "categories": ["email address"],
        }]
        with ctx.engine.connection() as conn:
            assert conn.execute("SELECT content FROM hindsight_documents").fetchone()[0] == SAFE


@pytest.mark.parametrize("mode", ["off", "reject", "redact"])
def test_patch_replacement_tags_respect_mode(native_app, mode):
    app = native_app(mode)
    with TestClient(app) as client:
        base = f"{BANKS}/test-bank"
        client.post(f"{base}/memories", json={"items": [{
            "content": SAFE, "documentId": "safe-doc", "tags": ["original"],
        }]})
        url = f"{base}/documents/safe-doc"
        response = client.patch(url, json={"tags": [EMAIL]})
        if mode == "reject":
            assert response.status_code == 422
            assert response.json()["detail"]["reason"] == "sensitive_data_rejected"
            assert EMAIL not in response.text
            expected = ["original"]
        else:
            assert response.status_code == 200
            expected = [EMAIL if mode == "off" else "[REDACTED:email address]"]
            assert response.json()["tags"] == expected
        assert client.get(url).json()["tags"] == expected


@pytest.mark.parametrize("mode", ["reject", "redact"])
@pytest.mark.parametrize("field", ["bank", "document"])
def test_patch_rejects_sensitive_route_identity_before_lookup(native_app, monkeypatch, mode, field):
    app = native_app(mode)
    bank, doc = (EMAIL, "safe-doc") if field == "bank" else ("safe-bank", EMAIL)
    with TestClient(app) as client:
        def unexpected(*args, **kwargs):
            pytest.fail("rejected route identity reached the database")

        with monkeypatch.context() as patch:
            patch.setattr(app.state.corengn.engine, "connection", unexpected)
            response = client.patch(f"{BANKS}/{quote(bank, safe='')}/documents/{quote(doc, safe='')}", json={})
        assert response.status_code == 422
        assert response.json()["detail"]["categories"] == ["email address"]
        assert EMAIL not in response.text


def test_patch_omitted_tags_does_not_rescan_legacy_tags(native_app):
    app = native_app("reject")
    with TestClient(app) as client:
        base = f"{BANKS}/test-bank"
        client.post(f"{base}/memories", json={"items": [{"content": SAFE, "documentId": "safe-doc"}]})
        with app.state.corengn.engine.connection() as conn:
            conn.execute("UPDATE hindsight_documents SET tags_json = ?", (json.dumps([EMAIL]),))
        response = client.patch(f"{base}/documents/safe-doc", json={})
        assert response.status_code == 200
        assert response.json()["tags"] == [EMAIL]


@pytest.mark.parametrize(
    ("mode", "items", "expected"),
    [
        ("reject", [EMAIL], (False, "rejected", 0)),
        ("reject", [EMAIL, SAFE], (True, "partial", 1)),
        ("reject", [SAFE], (True, "retained", 1)),
        ("reject", [], (False, "empty", 0)),
        ("off", [SAFE], (True, "retained", 1)),
    ],
)
def test_batch_reports_successful_retains(native_app, mode, items, expected):
    with TestClient(native_app(mode)) as client:
        response = client.post(f"{BANKS}/test-bank/memories", json={"items": items}).json()
    assert (response["ok"], response["status"], response["retained_count"]) == expected
    assert len(response["items"]) == len(items)


def test_document_write_failure_does_not_undo_or_misreport_memory_retain(native_app, caplog):
    app = native_app("redact")
    ctx = app.state.corengn
    with TestClient(app) as client:
        with ctx.engine.connection() as conn:
            conn.execute("""
                CREATE TRIGGER test_fail_document BEFORE INSERT ON hindsight_documents
                BEGIN SELECT RAISE(ABORT, 'user@example.test'); END;
            """)
        response = client.post(f"{BANKS}/test-bank/memories", json={"items": [{
            "content": SAFE, "documentId": "safe-doc",
        }]})
        body = response.json()
        assert (body["ok"], body["status"], body["retained_count"]) == (True, "partial", 1)
        item = body["items"][0]
        assert item["retained"] is True and item["record_id"] > 0
        assert item["document_error"] == "document_write_failed"
        assert "document_id" not in item and "error" not in item
        assert EMAIL not in response.text + caplog.text
        with ctx.engine.connection() as conn:
            assert conn.execute("SELECT id FROM hindsight_documents").fetchall() == []
            table = "declarative_facts" if item["tier"] == "declarative" else "episodic_artifacts"
            assert conn.execute(f"SELECT id FROM {table} WHERE id = ?", (item["record_id"],)).fetchone()  # noqa: S608
