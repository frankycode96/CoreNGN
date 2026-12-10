"""Configuration compatibility for bridge and standalone storage consumers."""

from pathlib import Path

import pytest

from agent_bridge.config import BridgeConfig
from corengn.config import agent_bridge_db_path, default_db_path
from corengn.storage.engine import MemoryEngine, default_engine_path

_URL_KEYS = ("CORENGN_LLM_BASE_URL", "AGENT_BRIDGE_LLM_BASE_URL", "LLM_BASE_URL", "CORENGN_LLM_URL")
_MODEL_KEYS = ("CORENGN_LLM_MODEL", "AGENT_BRIDGE_LLM_MODEL", "LLM_MODEL")


@pytest.mark.parametrize(
    "urls,models,expected_url,expected_model",
    [
        ((" https://canonical.example/v1 ",), (" canonical ",), "https://canonical.example/v1", "canonical"),
        (
            ("https://canonical.example/v1", "https://bridge.example/v1", "https://generic.example/v1"),
            ("canonical", "bridge", "generic"),
            "https://canonical.example/v1",
            "canonical",
        ),
        (
            (None, "https://bridge.example/v1", "https://generic.example/v1", "https://desktop.example/v1"),
            (None, "bridge", "generic"),
            "https://bridge.example/v1",
            "bridge",
        ),
        (
            (" \t", "", "https://generic.example/v1", "https://desktop.example/v1"),
            ("", " ", "generic"),
            "https://generic.example/v1",
            "generic",
        ),
        ((None, None, None, "https://desktop.example/v1"), (), "https://desktop.example/v1", "qwen2.5-coder:7b"),
        ((), (), "http://localhost:11434/v1", "qwen2.5-coder:7b"),
    ],
)
def test_bridge_llm_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    urls: tuple[str | None, ...],
    models: tuple[str | None, ...],
    expected_url: str,
    expected_model: str,
) -> None:
    for keys, values in ((_URL_KEYS, urls), (_MODEL_KEYS, models)):
        for index, key in enumerate(keys):
            value = values[index] if index < len(values) else None
            if value is None:
                monkeypatch.delenv(key, raising=False)
            else:
                monkeypatch.setenv(key, value)

    dotenv = tmp_path / ".env"
    dotenv.touch()
    config = BridgeConfig.from_env(dotenv_path=dotenv)

    assert config.llm.base_url == expected_url
    assert config.llm.model == expected_model


@pytest.mark.parametrize(
    "canonical,legacy,bridge,standalone",
    [
        (None, None, ".corengn/memory.db", ".corengn/memory.db"),
        (None, "legacy.db", "legacy.db", ".corengn/memory.db"),
        ("canonical.db", None, "canonical.db", "canonical.db"),
        ("canonical.db", "legacy.db", "canonical.db", "canonical.db"),
        ("", "legacy.db", "legacy.db", ""),
    ],
)
def test_db_path_routing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    canonical: str | None,
    legacy: str | None,
    bridge: str,
    standalone: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    for key, value in (("CORENGN_DB_PATH", canonical), ("AGENT_BRIDGE_DB_PATH", legacy)):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, str(tmp_path / value) if value else value)

    dotenv = tmp_path / ".env"
    dotenv.touch()
    explicit = tmp_path / "explicit.db"
    expected = tmp_path / standalone if standalone else Path()
    assert BridgeConfig.from_env(dotenv_path=dotenv).db_path == (tmp_path / bridge).resolve()
    assert BridgeConfig.from_env(db_path=explicit, dotenv_path=dotenv).db_path == explicit.resolve()
    assert agent_bridge_db_path() == tmp_path / bridge
    assert default_db_path() == default_engine_path() == expected

    if standalone:
        engine = MemoryEngine(pool_size=1)
        try:
            assert Path(engine.db_path) == expected
        finally:
            engine.close()
