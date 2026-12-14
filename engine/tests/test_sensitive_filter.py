"""Unit tests for the defensive sensitive-data filter (slice A, no wiring)."""

import json
from pathlib import Path

import pytest

from corengn.safety.sensitive import (
    ENV_FILE,
    ENV_MODE,
    ENV_PACKS,
    REASON_KEY_AMBIGUOUS,
    REASON_SENSITIVE,
    REDACTED_PREFIX,
    SensitiveDataFilter,
    SensitiveVerdict,
)

EMAIL = "franco@esempio.it"
PASSWORD = "hunter2"  # noqa: S105 - synthetic test canary, not a credential
LONG_TOKEN = "t" * 48
JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0VhhTPo"
ACCESS_KEY = "AKIA" + "B" * 16
PEM_BODY = "MIIEpAIBAAKCAQEA7v5x"
PEM = f"-----BEGIN RSA PRIVATE KEY-----\n{PEM_BODY}\n-----END RSA PRIVATE KEY-----"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch):
    for var in (ENV_MODE, ENV_PACKS, ENV_FILE):
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


def build(env, mode: str = "redact", packs: str = "", patterns_file: Path | None = None) -> SensitiveDataFilter:
    env.setenv(ENV_MODE, mode)
    if packs:
        env.setenv(ENV_PACKS, packs)
    if patterns_file is not None:
        env.setenv(ENV_FILE, str(patterns_file))
    return SensitiveDataFilter.from_env()


def test_off_mode_is_a_noop(env):
    f = SensitiveDataFilter.from_env()
    assert f.enabled is False
    assert f.inspect(f"{EMAIL} {PASSWORD} {ACCESS_KEY}") == SensitiveVerdict()
    assert f.redact(f"{EMAIL} {PASSWORD}") == f"{EMAIL} {PASSWORD}"
    result = f.sanitize({"password": PASSWORD})
    assert result.value == {"password": PASSWORD}
    assert result.rejected is False and result.categories == ()


def test_missing_env_defaults_to_off(env):
    assert SensitiveDataFilter.from_env().mode == "off"


def test_invalid_mode_fails_closed(env):
    env.setenv(ENV_MODE, "bogus")
    with pytest.raises(ValueError, match=ENV_MODE):
        SensitiveDataFilter.from_env()


def test_unknown_pack_fails_closed(env):
    env.setenv(ENV_PACKS, "iban,doesnotexist")
    with pytest.raises(ValueError, match="doesnotexist"):
        SensitiveDataFilter.from_env()


@pytest.mark.parametrize(
    ("category", "sample"),
    [
        ("email address", f"contact {EMAIL} for details"),
        ("credential assignment", f"password = {PASSWORD}"),
        ("connection string", "server=db;user=franco;password=hunter2"),
        ("private key block", PEM),
        ("JWT", f"token is {JWT}"),
        ("cloud access key", f"aws {ACCESS_KEY}"),
        ("long opaque token", f"hash {LONG_TOKEN}"),
    ],
)
def test_each_default_category_is_detected(env, category, sample):
    verdict = build(env).inspect(sample)
    assert category in verdict.categories
    assert verdict.matched is True


def test_inspect_returns_names_never_matched_text(env):
    verdict = build(env).inspect(f"{EMAIL} {ACCESS_KEY} {PASSWORD}")
    rendered = str(verdict)
    assert EMAIL not in rendered and ACCESS_KEY not in rendered and PASSWORD not in rendered


def test_redact_replaces_whole_sensitive_units(env):
    f = build(env)
    text = f"mail {EMAIL}; password = {PASSWORD}; key {ACCESS_KEY}"
    out = f.redact(text)
    assert EMAIL not in out and PASSWORD not in out and ACCESS_KEY not in out
    assert out == "mail [REDACTED:email address]; [REDACTED:credential assignment]; key [REDACTED:cloud access key]"


def test_redact_covers_full_private_key_block(env):
    f = build(env)
    out = f.redact(f"prefix\n{PEM}\nsuffix")
    assert PEM_BODY not in out
    assert "[REDACTED:private key block]" in out
    truncated = f.redact(f"-----BEGIN RSA PRIVATE KEY-----\n{PEM_BODY}")
    assert PEM_BODY not in truncated


def test_redact_json_credential_field_keeps_other_fields(env):
    f = build(env)
    text = json.dumps({"password": "short-secret", "user": "franco"})
    out = f.redact(text)
    assert "short-secret" not in out
    assert '"user": "franco"' in out
    assert "[REDACTED:credential assignment]" in out


def test_overlapping_matches_are_merged_and_not_rematched(env):
    f = build(env)
    text = f"token = {LONG_TOKEN}"
    out = f.redact(text)
    assert LONG_TOKEN not in out
    assert out.count(REDACTED_PREFIX) == 1
    assert f.redact(out) == out  # idempotent: markers never re-match


def test_opt_in_packs(env):
    f = build(env, packs="iban,us-ssn")
    assert f.inspect("IBAN DE89370400440532013000").categories == ("IBAN",)
    assert f.inspect("SSN 123-45-6789").categories == ("US SSN",)
    env.delenv(ENV_PACKS, raising=False)
    assert "IBAN" not in build(env).inspect("IBAN DE89370400440532013000").categories


def test_custom_patterns_file(env, tmp_path: Path):
    path = tmp_path / "patterns.json"
    path.write_text(json.dumps([{"name": "custom id", "regex": r"\bCUST-\d{4}\b"}]), encoding="utf-8")
    f = build(env, patterns_file=path)
    assert f.inspect("id CUST-1234").categories == ("custom id",)
    assert "CUST-1234" not in f.redact("id CUST-1234")


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ("{", "JSON"),
        (json.dumps({"name": "x", "regex": "y"}), "list"),
        (json.dumps([{"name": "x"}]), "regex"),
        (json.dumps([{"name": "  ", "regex": "x"}]), "name"),
        (json.dumps([{"name": "x", "regex": "("}]), "invalid regex"),
    ],
)
def test_invalid_patterns_file_fails_closed(env, tmp_path: Path, payload: str, error: str):
    path = tmp_path / "patterns.json"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        build(env, patterns_file=path)


def test_reject_mode_reports_and_never_rewrites(env):
    f = build(env, "reject")
    assert f.enabled is True
    assert f.inspect(EMAIL).matched is True
    assert f.redact(EMAIL) == EMAIL  # no rewrite path in reject mode
    result = f.sanitize(f"mail {EMAIL}")
    assert result.rejected is True and result.reason == REASON_SENSITIVE and EMAIL in result.value


def test_identity_is_rejected_in_both_modes(env):
    for mode in ("reject", "redact"):
        f = build(env, mode)
        result = f.sanitize(EMAIL, identity=True)
        assert result.rejected is True and result.reason == REASON_SENSITIVE


def test_sanitize_preserves_types_and_structure(env):
    f = build(env)
    value = {"user": EMAIL, "ids": [LONG_TOKEN, 7, False, None], "nested": {"token": "abc"}}
    result = f.sanitize(value)
    assert result.rejected is False
    assert result.value["user"].startswith(REDACTED_PREFIX)
    assert result.value["ids"][0].startswith(REDACTED_PREFIX)
    assert result.value["ids"][1:] == [7, False, None]
    assert result.value["nested"] == {"token": "abc"}
    assert result.categories == ("email address", "long opaque token")
    source = {"a": (1, EMAIL)}
    assert isinstance(f.sanitize(source).value["a"], tuple)


def test_mapping_keys_redact_and_collisions_reject(env):
    f = build(env)
    result = f.sanitize({EMAIL: 1, "other": 2})
    assert result.rejected is False
    assert result.value == {"[REDACTED:email address]": 1, "other": 2}
    collision = f.sanitize({EMAIL: 1, "alice@esempio.it": 2})
    assert collision.rejected is True and collision.reason == REASON_KEY_AMBIGUOUS
    existing_marker = f.sanitize({"[REDACTED:email address]": 1, EMAIL: 2})
    assert existing_marker.rejected is True and existing_marker.reason == REASON_KEY_AMBIGUOUS


def test_reject_mode_rejects_sensitive_mapping_keys(env):
    f = build(env, "reject")
    result = f.sanitize({EMAIL: 1})
    assert result.rejected is True and result.reason == REASON_SENSITIVE


def test_nested_rejection_propagates_up(env):
    f = build(env)
    result = f.sanitize({"outer": {"inner": [EMAIL]}})
    assert result.rejected is False
    assert result.value["outer"]["inner"][0].startswith(REDACTED_PREFIX)
    collision = f.sanitize({"outer": {EMAIL: 1, "alice@esempio.it": 2}})
    assert collision.rejected is True and collision.reason == REASON_KEY_AMBIGUOUS


# --- Regression: slice B issue 1 — nested JSON credential fields ----------


@pytest.mark.parametrize(
    "payload",
    [
        {"a": {"password": "short secret"}},
        {"config": {"db": {"password": PASSWORD}}, "auth": {"token": "abc"}},
        {"db_password": "hunter2"},
        {"nested": [{"api_key": "k1"}, {"secret": "s1"}]},
    ],
)
def test_nested_json_credentials_redact_to_parseable_json(env, payload):
    f = build(env)
    out = f.redact(json.dumps(payload))
    assert json.loads(out)  # redacted output must stay valid JSON
    for secret in ("short secret", PASSWORD, "hunter2", "k1", "s1"):
        assert secret not in out
    assert "[REDACTED:credential assignment]" in out


def test_nested_json_credential_value_with_spaces_is_fully_redacted(env):
    f = build(env)
    text = json.dumps({"a": {"password": "my secret value"}})
    out = f.redact(text)
    assert "my secret value" not in out and "my secret" not in out
    assert json.loads(out)


# --- Regression: slice B issue 2 — collisions anywhere, categories kept ---


def test_key_collision_rejects_and_preserves_categories(env):
    f = build(env)
    result = f.sanitize({EMAIL: 1, "alice@esempio.it": 2})
    assert result.rejected is True and result.reason == REASON_KEY_AMBIGUOUS
    assert "email address" in result.categories


def test_nested_key_collision_rejects_and_preserves_categories(env):
    f = build(env)
    result = f.sanitize({"outer": {EMAIL: 1, "alice@esempio.it": 2}})
    assert result.rejected is True and result.reason == REASON_KEY_AMBIGUOUS
    assert "email address" in result.categories


def test_deeply_nested_key_collision_preserves_all_categories(env):
    f = build(env)
    result = f.sanitize({"outer": {"inner": [{EMAIL: 1, "alice@esempio.it": 2}]}})
    assert result.rejected is True and result.reason == REASON_KEY_AMBIGUOUS
    assert "email address" in result.categories


def test_redacted_key_categories_preserved_on_success(env):
    f = build(env)
    result = f.sanitize({EMAIL: "password: hunter2"})
    assert result.rejected is False
    assert result.value == {"[REDACTED:email address]": "[REDACTED:credential assignment]"}
    assert "email address" in result.categories
    assert "credential assignment" in result.categories


def test_rejected_key_preserves_categories_in_reject_mode(env):
    f = build(env, "reject")
    result = f.sanitize({EMAIL: {"x": "alice@esempio.it"}})
    assert result.rejected is True and result.reason == REASON_SENSITIVE
    assert result.categories == ("email address",)


# --- Regression: slice B issue 3 — quoted passwords with spaces ----------


@pytest.mark.parametrize(
    "text",
    [
        'server=db;user=franco;password="my secret pw"',
        "server=db;pwd='a b c'",
        "data source=sql;host=db;password=\"p w\"",
    ],
)
def test_connection_string_quoted_password_with_spaces_fully_redacted(env, text):
    f = build(env)
    assert "connection string" in f.inspect(text).categories
    out = f.redact(text)
    for fragment in ("my secret pw", "my secret", "a b c", "p w"):
        assert fragment not in out
    assert out.count(REDACTED_PREFIX) == 1  # one merged unit, no partial leak
    assert f.redact(out) == out  # idempotent
