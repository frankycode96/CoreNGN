"""Configuration management for Hybrid Agent Bridge & CoreNGN.

Centralizes filesystem paths, Git branch scoping overrides, SQLite WAL tuning
parameters, System-1 (Jev/Local) decision thresholds, System-2
(Ollama / llama.cpp / vLLM) endpoints, and `.env` environment loading.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


def load_dotenv_file(dotenv_path: Path | str | None = None, *, override: bool = False) -> None:
    """Load key=value definitions from a `.env` file into `os.environ` without overriding existing variables."""
    candidates: list[Path] = []
    if dotenv_path is not None:
        candidates.append(Path(dotenv_path).expanduser())
    else:
        cwd_env = Path.cwd() / ".env"
        candidates.append(cwd_env)
        repo_env = Path(__file__).resolve().parents[3] / ".env"
        if repo_env != cwd_env:
            candidates.append(repo_env)

    for path in candidates:
        if not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                if not key:
                    continue
                # Strip inline comments if value is unquoted
                val = val.strip()
                if val and val[0] in {'"', "'"} and val[-1] == val[0] and len(val) >= 2:
                    val = val[1:-1]
                elif "#" in val:
                    val = val.split("#", 1)[0].strip()
                if override or key not in os.environ:
                    os.environ[key] = val
        except OSError:
            continue
        break


def load_repo_dotenv(repo_root: Path | str | None = None) -> None:
    """Load the repository's dotenv file, falling back to the default search."""
    candidate = Path(repo_root).expanduser().resolve() / ".env" if repo_root is not None else None
    load_dotenv_file(candidate if candidate is not None and candidate.is_file() else None)


def _default_db_path_from_env() -> Path:
    raw = os.environ.get("CORENGN_DB_PATH") or os.environ.get("AGENT_BRIDGE_DB_PATH") or "~/.corengn/memory.db"
    return Path(os.path.expanduser(raw)).resolve()


def _default_port_from_env() -> int:
    raw = os.environ.get("CORENGN_PORT", "8766").strip()
    try:
        return int(raw)
    except ValueError:
        return 8766


def _optional_env(key: str) -> str | None:
    val = os.environ.get(key)
    if val is None:
        return None
    stripped = val.strip()
    return stripped if stripped else None


class SQLiteConfig(BaseModel):
    """Low-level SQLite engine tuning parameters."""

    journal_mode: str = Field(default="WAL", description="SQLite journal mode (WAL mandatory for concurrency)")
    synchronous: str = Field(default="NORMAL", description="NORMAL balances durability with NVMe speed in WAL")
    busy_timeout_ms: int = Field(default=5000, ge=100, description="Lock wait timeout in milliseconds")
    cache_size_kb: int = Field(default=-64000, description="Negative value means kibibytes (64MB page cache)")
    foreign_keys: bool = Field(default=True, description="Enforce relational foreign keys")
    vector_dim: int = Field(default=64, ge=8, le=4096, description="Dimension of CPU-embedded dense vectors")
    max_connections: int = Field(default=4, ge=1, le=64, description="Maximum pooled SQLite connections")


class ContextBudgetConfig(BaseModel):
    """Hard limits for Context Injector to protect local LLM KV-cache."""

    max_context_tokens: int = Field(
        default=800,
        ge=64,
        le=800,
        description="Strict upper bound on injected memory context tokens (< 800 tokens)",
    )
    chars_per_token: int = Field(
        default=4,
        ge=2,
        le=8,
        description="Conservative character-to-token approximation ratio",
    )
    top_k_declarative: int = Field(default=12, ge=1, le=50)
    top_k_episodic: int = Field(default=4, ge=1, le=20)
    bm25_weight: float = Field(default=0.6, ge=0.0, le=1.0)
    vector_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    @property
    def max_context_chars(self) -> int:
        """Maximum characters allowed in the injected memory payload."""
        return self.max_context_tokens * self.chars_per_token


class DecisionConfig(BaseModel):
    """System-1 Decision Controller configuration (Jev-Mem pattern)."""

    backend: Literal["local_embedded", "typesafe_jev"] = Field(
        default="local_embedded",
        description="Active System-1 driver",
    )
    jev_api_url: str = Field(
        default="https://api.jev-typesafe.local/v1",
        description="Endpoint for remote/sidecar Jev TypeSafe engine",
    )
    jev_api_key: str | None = Field(default=None, description="Optional Bearer token for Jev API")
    jev_timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)
    onnx_model_path: Path | None = Field(
        default=None,
        description="Optional path to quantized ONNX classification model for CPU inference",
    )
    gatekeeper_min_score: float = Field(
        default=0.70,
        ge=0.0,
        le=1.0,
        description="Minimum normalized Score(0..1) required by System1_Gatekeeper to accept an artifact",
    )
    stopping_min_noul: float = Field(
        default=0.75,
        ge=0.0,
        le=1.0,
        description="Minimum Noul(0..1) truth probability that sub-worker task has converged",
    )


class LLMConfig(BaseModel):
    """System-2 Local Generative Inference configuration (Ollama / llama.cpp / vLLM)."""

    base_url: str = Field(
        default="http://localhost:11434/v1",
        description="OpenAI-compatible local inference server URL",
    )
    model: str = Field(
        default="qwen2.5-coder:7b",
        description="Model identifier served by Ollama, llama-server, or vLLM",
    )
    api_key: str = Field(default="local-inference", description="API key placeholder for local endpoints")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1536, ge=64, le=8192)
    request_timeout_seconds: float = Field(default=45.0, ge=1.0, le=120.0)


class SubWorkerConfig(BaseModel):
    """Deterministic Sub-Worker Isolation parameters."""

    max_rounds: int = Field(
        default=3,
        ge=1,
        le=3,
        description="Strict upper limit on internal exploratory sub-worker rounds (max_round <= 3)",
    )
    timeout_seconds: float = Field(
        default=120.0,
        ge=1.0,
        le=120.0,
        description="Mandatory wall-clock timeout for the isolated sub-worker cluster",
    )
    max_gatekeeper_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Maximum macro-FSM retries when System1_Gatekeeper rejects an artifact",
    )


class BridgeConfig(BaseModel):
    """Root configuration object for the Hybrid Agent Bridge & CoreNGN Daemon."""

    db_path: Path = Field(
        default_factory=_default_db_path_from_env,
        description="Unified SQLite persistence file path (default: ~/.corengn/memory.db)",
    )
    repo_root: Path = Field(
        default_factory=lambda: (
            Path(os.environ.get("AGENT_BRIDGE_REPO_ROOT") or os.environ.get("CORENGN_REPO_ROOT") or os.getcwd())
            .expanduser()
            .resolve()
        ),
        description="Repository root path for Repo Truth Hierarchy and Git scoping",
    )
    host: str = Field(
        default_factory=lambda: os.environ.get("CORENGN_HOST", "127.0.0.1"),
        description="Daemon bind host (default: 127.0.0.1)",
    )
    port: int = Field(
        default_factory=_default_port_from_env,
        description="Daemon bind port (default: $CORENGN_PORT or 8766)",
    )
    git_branch_override: str | None = Field(
        default_factory=lambda: _optional_env("AGENT_BRIDGE_GIT_BRANCH"),
        description="Optional explicit Git branch override for memory scoping",
    )
    repo_id_override: str | None = Field(
        default_factory=lambda: _optional_env("AGENT_BRIDGE_REPO_ID"),
        description="Optional explicit repository identifier override",
    )
    sqlite: SQLiteConfig = Field(default_factory=SQLiteConfig)
    budget: ContextBudgetConfig = Field(default_factory=ContextBudgetConfig)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    subworker: SubWorkerConfig = Field(default_factory=SubWorkerConfig)

    @field_validator("db_path", mode="before")
    @classmethod
    def _expand_db_path(cls, value: str | Path) -> Path:
        return Path(os.path.expanduser(str(value))).resolve()

    @field_validator("repo_root", mode="before")
    @classmethod
    def _expand_repo_root(cls, value: str | Path) -> Path:
        return Path(os.path.expanduser(str(value))).resolve()

    @classmethod
    def from_env(
        cls,
        *,
        db_path: Path | str | None = None,
        repo_root: Path | str | None = None,
        dotenv_path: Path | str | None = None,
    ) -> BridgeConfig:
        """Construct configuration loaded from `.env` (if present) and environment variables."""
        if dotenv_path is not None:
            load_dotenv_file(dotenv_path)
        else:
            load_repo_dotenv(repo_root)

        resolved_db = (
            Path(os.path.expanduser(str(db_path))).resolve() if db_path is not None else _default_db_path_from_env()
        )
        raw_repo = (
            repo_root
            if repo_root is not None
            else (os.environ.get("AGENT_BRIDGE_REPO_ROOT") or os.environ.get("CORENGN_REPO_ROOT") or os.getcwd())
        )
        resolved_repo = Path(os.path.expanduser(str(raw_repo))).resolve()

        llm_base_url = (
            _optional_env("CORENGN_LLM_BASE_URL")
            or _optional_env("AGENT_BRIDGE_LLM_BASE_URL")
            or _optional_env("LLM_BASE_URL")
            or _optional_env("CORENGN_LLM_URL")
            or "http://localhost:11434/v1"
        )
        llm_model = (
            _optional_env("CORENGN_LLM_MODEL")
            or _optional_env("AGENT_BRIDGE_LLM_MODEL")
            or _optional_env("LLM_MODEL")
            or "qwen2.5-coder:7b"
        )
        decision_backend = _optional_env("AGENT_BRIDGE_DECISION_BACKEND") or "local_embedded"

        return cls(
            db_path=resolved_db,
            repo_root=resolved_repo,
            host=_optional_env("CORENGN_HOST") or "127.0.0.1",
            port=_default_port_from_env(),
            git_branch_override=_optional_env("AGENT_BRIDGE_GIT_BRANCH"),
            repo_id_override=_optional_env("AGENT_BRIDGE_REPO_ID"),
            llm=LLMConfig(base_url=llm_base_url, model=llm_model),
            decision=DecisionConfig(
                backend="typesafe_jev" if decision_backend == "typesafe_jev" else "local_embedded",
                jev_api_url=_optional_env("AGENT_BRIDGE_JEV_URL") or "https://api.jev-typesafe.local/v1",
                jev_api_key=_optional_env("AGENT_BRIDGE_JEV_API_KEY"),
            ),
        )
