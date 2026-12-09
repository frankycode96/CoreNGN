<div align="center">

# ⚡ CoreNGN
### *Zero-Bloat, Local-First Agent Memory & Dual-Core LangGraph Orchestration*

[![CI](https://github.com/frankycode96/CoreNGN/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/frankycode96/CoreNGN)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![SQLite WAL](https://img.shields.io/badge/storage-SQLite%20WAL%20v3-green.svg)](https://www.sqlite.org/wal.html)
[![Zero VRAM](https://img.shields.io/badge/persistence%20VRAM-0.0%20MB-success.svg)](#zero-vram-guarantee)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

*Stop letting runaway prompts eat your local LLM's KV-cache. CoreNGN gives your local coding agents structured long-term memory, sub-millisecond AST gating, and surgical context retrieval—without allocating a single megabyte of GPU VRAM.*

[Why CoreNGN?](#-the-problem-were-solving) • [Monorepo Layout](#-monorepo-layout) • [Architecture](#-how-it-works-under-the-hood) • [Code Graph](#-code-knowledge-graph--project-registry) • [Quickstart](#-get-started-in-60-seconds) • [CLI Commands](#-command-line-toolkit) • [Desktop GUI](#-desktop-gui-avalonia-client) • [Agent Integration](#-working-with-hindsight-compatible-agents) • [Pi Extension](#-pi-integration-code-graph-extension)

---

</div>

## 💡 The Problem We're Solving

If you've ever tried running local agentic workflows with **Ollama**, **llama.cpp**, or **vLLM**, you've probably hit the same wall:

1. **Context Bloat Kills Local Models:** When you dump 4,000 tokens of chat logs and file dumps into a 7B or 27B model, generation slows down, KV-cache consumes precious VRAM, and the model starts hallucinating or writing `# TODO: implement this`.
2. **Memory Rot (The Telephone Game):** Summarizing past conversations recursively distorts intent over time. The agent forgets what was actually merged into the codebase.
3. **Heavy Vector Databases Waste Compute:** Running Postgres+pgvector, Milvus, or Chroma in Docker containers alongside your local LLM wastes RAM and CPU cycles you actually need for inference.
4. **No Code Safety Net:** Local models occasionally try to `eval()`, write destructive bash commands, or forget imports.

**CoreNGN fixes this with a clean, local-first philosophy:**
- 📦 **A single embedded SQLite WAL database** (`~/.corengn/memory.db`) with BM25 (FTS5) and CPU float32 vectors (`sqlite-vec`).
- 🎯 **Strict < 800 Token Context Budget:** Your model only receives what it needs right now.
- 🛡️ **Sub-millisecond System-1 Gatekeeper:** Pre-flight AST syntax validation, anti-placeholder checks, and a 5-layer sandbox run in `< 1.5ms` on CPU before anything is saved or executed.
- 🌿 **Git-Branch Isolation:** Memories created on `feature/auth` never leak into `main`.

---

## 📁 Monorepo Layout

CoreNGN is a single repository with three consolidated, independently buildable slices:

```text
CoreNGN/
├── engine/                  # Python runtime (canonical source of truth)
│   ├── src/corengn/         #   unified package: cli.py, server/, api/, memory/, graph/, orchestrator/…
│   ├── src/agent_bridge/    #   legacy import path — fully delegated to corengn.*
│   └── tests/               #   125 pytest tests incl. live E2E daemon harness (Phase E)
├── ui-desktop/              # .NET 8 Avalonia desktop client
│   ├── CoreNGN.UI.Core/     #   ICoreNgnApiClient, SSE reader, ViewModels, tracer canvas, Graph Explorer
│   ├── CoreNGN.UI.Desktop/  #   App shell: Time Travel editor, Explain panel, keybindings
│   ├── packaging/           #   corengn-ui.desktop + run-linux.sh deployment assets
│   └── artifacts/           #   self-contained single-file publishes (linux-x64 / win-x64)
├── packages/                # vendored shared libraries
│   ├── corengn-kernel/      #   security & kernel primitives shared by engine and tooling
│   ├── CoreNGN.UI.Foundation/ # shared Avalonia UI foundation
│   └── ngn-graph/           #   dependency-free SQLite+FTS5 knowledge-graph store & CTE queries
├── integrations/pi/         # Pi coding-agent Code Graph extension (codegraph.ts)
├── adapters/hindsight/      # Hindsight-compatible agent configuration template
├── examples/                # runnable task & config samples
└── .env.example             # all daemon/UI/engine environment keys, documented
```

- **`engine/`** owns the `corengn serve` / `corengn run` / `corengn doctor` runtime: SQLite WAL persistence, FTS5 BM25 + RRF retrieval, mental-model taxonomy, Git branch scoping, and the REST/SSE/WebSocket telemetry daemon.
- **`ui-desktop/`** is a zero-bloat native desktop console (Avalonia 11) that talks to the daemon over HTTP + WebSocket: live tracer canvas, memory vault, runtime doctor, Time Travel intercept/resume, and an Explain panel with token-budget breakdowns.
- **`adapters/hindsight/`** ships `config.sample.yml` — sample configuration for Hindsight-compatible agents (auto-retain every 3 turns, strict 299-token recall ceiling).

---

## 🧠 How It Works Under the Hood

CoreNGN separates **deliberation (System 2)** from **validation and memory (System 1)**:

```mermaid
flowchart LR
    Task["User / Planner Task"] --> CL["1. Context Loader<br/>(Repo Truth + RLM + &lt;800 tok)"]
    CL --> SW["2. Sub-Worker Node<br/>(Local LLM: Qwen / LLaMA / Ollama)"]
    SW --> GK{"3. System-1 Gatekeeper<br/>(AST + 5-Layer Sandbox + Noul)"}
    GK -- "✅ Passed (>0.75)" --> EC["4. Episodic Consolidator<br/>(RRF k=60 + Auto-Merge &gt;=0.92)"]
    GK -- "🔁 Retry (&lt;=3 rounds)" --> SW
    GK -- "❌ Reject" --> Abort["Abort / Escalate"]
    EC --> Done["Memory Saved & Done"]
```

### The 4 Memory Tiers (SQLite v3)

| Tier | Backing Mechanism | What It Stores | Eviction / Scope |
| :--- | :--- | :--- | :--- |
| **Working Memory** | LangGraph `SqliteSaver` | Step-by-step thread execution state | Ephemeral per task thread |
| **Declarative Memory** | SQLite table + Audit Log | Architectural `RULE`s, `FACT`s, `PREFERENCE`s | Pinned or branch-scoped; automatic 30-day TTL for `BELIEF`s |
| **Episodic Memory** | FTS5 (BM25) + `sqlite-vec` + RRF ($k=60$) | Validated `(Task, Final_Artifact)` pairs | Auto-consolidated (`cosine >= 0.92`), pruned when stale |
| **Thought Journal** | `reasoning_journal` table | Multi-step reasoning trace & confidence | Decoupled from artifact search to prevent prompt clutter |

### Absolute Truth Hierarchy
When there's a conflict between what was said in the past and what's on disk today, CoreNGN enforces an unambiguous rule:
$$\mathbf{Repo\ State\ (Live\ Disk)} \;\;>\;\; \mathbf{Declarative\ Rules\ (RULE)} \;\;>\;\; \mathbf{Episodic\ Memories}$$

---

## 🕸️ Code Knowledge Graph & Project Registry

CoreNGN indexes your repositories into an AST-level knowledge graph (via the vendored `ngn-graph` store + `graphifyy` tree-sitter extraction) and keeps it **zero-VRAM on CPU**, alongside the memory tiers:

- **Index & query:** `POST /graph/index` builds a per-project scope; `GET /graph/search|neighbors|path|impact|context` traverse nodes and edges; `GET /graph/export-html` renders a shareable graph report; `DELETE /graph/repo` and `POST /graph/purge` remove scopes with disk-cache purge.
- **Memory ↔ code links:** retained Hindsight memories are linked to the symbols they cite (`kg_memory_links`), so a bank recall can attach up to 5 direct code-context entries scoped to the current repository — zero extra tokens when no links exist.
- **Project registry:** `GET/POST /projects`, `GET /projects/resolve`, `PATCH /projects/{id}/root` register local project roots. Each project gets a stable 32-hex ID, a graph scope, and a dedicated memory scope — the Hindsight-native API accepts reserved `project:<32-hex>` bank IDs so every project keeps its own isolated memory bank with exact-scope recall (no global fallback leakage).

The desktop client exposes the same surface through the **Graph Explorer**: folder picker, index status, node/edge browsing, project registration, and one-click graph delete / purge-all.

---

## 🚀 Get Started in 60 Seconds

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/frankycode96/CoreNGN.git
cd CoreNGN

# Set up virtual environment with uv (fastest) or standard venv
uv venv --python python3.11 .venv
source .venv/bin/activate
uv pip install -e ".[dev,all]"
```

### 2. Run Pre-Flight Diagnostics

CoreNGN automatically scans your local network for active inference engines:

```bash
corengn init --seed-defaults
corengn doctor
```

It probes **Ollama** (`:11434`), **llama.cpp** (`:8080` / `:8020`), and **vLLM/LM Studio** (`:1234`), verifies SQLite WAL triggers, checks your active Git branch, and ensures zero VRAM is being leaked.

> `corengn`, `agentic`, and `agent-bridge` are all valid entry points (same CLI surface).

### 3. Launch the Exobrain Daemon

```bash
# REST + SSE + WebSocket telemetry daemon on an ephemeral or fixed port
corengn serve --host 127.0.0.1 --port 8765 \
  --repo-root /path/to/your/project \
  --db-path ~/.corengn/memory.db

curl -s http://127.0.0.1:8765/health
# {"status":"ok","wal_status":"WAL","vram_bytes_used":0,"active_sessions":0,…}
```

Daemon endpoints: `/health` · `/models` · `/recall` · `/retain` (Hindsight) · `/pipeline/run|intercept|resume` (Time Travel) · `/projects` (project registry) · `/graph/*` (Code Graph: index, search, neighbors, path, impact, context, export-html, purge) · `/v1/default/banks/{bank}/memories|documents` (Hindsight-native API) · streams on `/ws/tracer` (WebSocket), `/telemetry/stream` + `/ws/tracer/sse` (SSE).

---

## 🛠️ Command-Line Toolkit

CoreNGN comes with a zero-bloat CLI designed for developer ergonomics:

```bash
# 🎯 Run an autonomous task with automatic Gatekeeper checks
corengn run "Write a Python function calculate_sha256_checksum(path: str) -> str reading in chunks"

# 📌 Pin an architectural rule (protected against overwrites)
corengn memory upsert coding_conventions orm "SQLAlchemy 2.0 async only" --type RULE

# 💡 Store a temporary hypothesis with a 30-day self-destruct TTL
corengn memory upsert hypothesis active_port "8020" --type BELIEF --ttl-days 30

# 🔍 Surgical RLM file inspection (without loading 5,000 lines into the model)
corengn rlm peek engine/src/corengn/server/app.py --start-line 104 --end-line 129
corengn rlm search "compute_normalized_rrf"

# 📊 Explain why specific memories won the < 800 token budget (RRF + BM25 + Cosine)
corengn explain "calculate_sha256_checksum"

# 🧹 Consolidate near-duplicate episodic memories (cosine >= 0.92)
corengn consolidate --threshold 0.92

# 🗑️ Garbage-collect stale memories and expired BELIEF facts
corengn prune --older-than 30 --min-score 0.50

# 🖥️ Launch the Zero-Bloat Terminal UI (or get a rich text snapshot)
corengn tui
corengn inspect

# ⚡ Run the 100-iteration latency & RAM footprint benchmark
corengn benchmark --iterations 100 --format both
```

---

## 🖥️ Desktop GUI (Avalonia Client)

The desktop console is a native .NET 8 Avalonia app — no Electron, no webview. It connects to the daemon and renders live telemetry: tracer canvas with macro-FSM node transitions, memory vault with pin/forget curation, runtime doctor, Time Travel intercept/resume controls (AvaloniaEdit draft editor), an Explain panel showing per-item token-budget math, and the **Graph Explorer** for indexing, browsing, and managing project code graphs and registrations.

### Build & Run from Source

```bash
cd ui-desktop
dotnet build CoreNGN.UI.sln -c Release
CORENGN_DAEMON_URL=http://127.0.0.1:8765 dotnet run --project CoreNGN.UI.Desktop -c Release
```

### Publish Self-Contained Single-File Binaries

No .NET runtime required on the target machine — each publish is a self-extracting executable:

```bash
# Linux x64 (self-extracting ELF)
dotnet publish ui-desktop/CoreNGN.UI.Desktop/CoreNGN.UI.Desktop.csproj \
  -c Release -r linux-x64 --self-contained true \
  -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true \
  -o ui-desktop/artifacts/linux-x64

# Windows x64 (PE + Skia/HarfBuzz native libs)
dotnet publish ui-desktop/CoreNGN.UI.Desktop/CoreNGN.UI.Desktop.csproj \
  -c Release -r win-x64 --self-contained true \
  -p:PublishSingleFile=true \
  -o ui-desktop/artifacts/win-x64
```

### Deploy on Linux (`.desktop` + launcher)

```bash
# Launch the published binary with a sane daemon URL default
CORENGN_DAEMON_URL=http://127.0.0.1:8765 ./ui-desktop/packaging/run-linux.sh

# Register as an application entry for your desktop session
cp ui-desktop/packaging/corengn-ui.desktop ~/.local/share/applications/
```

`run-linux.sh` exports `CORENGN_DAEMON_URL` (default `http://127.0.0.1:8765`) and execs the single-file binary; Wayland/X11 selection happens automatically inside Avalonia's platform detection, routed per the `.desktop` entry.

---

## 🖥️ Interactive Terminal UI (TUI) & HTML5 Dashboard

CoreNGN rejects heavy Electron apps and bulky multi-container web stacks. It provides an ultra-fast full-screen terminal dashboard built on `textual` / `rich`, alongside a standalone HTML5 export:

### 1. Zero-Bloat Terminal Dashboard (`corengn tui` / `corengn inspect`)

<div align="center">
  <img src="assets/tui-screenshot.svg" alt="CoreNGN Terminal UI Screenshot" width="100%" />
</div>

- 🧭 **Memory Explorer (Tabs 1A & 1B):** Live browsing and hotkey curation (`pin`, `unpin`, `forget`) across Declarative Rules and Episodic Solutions.
- 🔬 **RRF & Token Budget Explainability:** Transparent score breakdown explaining exactly why an item won the `< 800` token context injection.
- 🪞 **Repo Truth Diff (Tab 3):** Real-time diff inspector comparing in-memory state against live files on disk to catch drift immediately.

### 2. Standalone HTML5 Dashboard (`assets/dashboard.html`)

For teams sharing state reports or running on headless CI machines, CoreNGN exports a zero-dependency HTML5 dashboard:

<div align="center">
  <img src="assets/html5-dashboard-preview.svg" alt="CoreNGN HTML5 Dashboard Preview" width="100%" />
</div>

> Open `assets/dashboard.html` in any browser to inspect telemetry, budget usage, and declarative facts with zero server processes.

---

## 🤝 Working with Hindsight-compatible Agents

CoreNGN can provide memory to **Hindsight-compatible agents**, including planner–executor workflows:

- **Cloud Planner (e.g. Gemini 4 Argon / Gemini 3.8 Flash):** High-level architectural reasoning, decomposing projects into micro-tasks.
- **Local Executor (e.g. Qwen 3.8 27B / LLaMA 3.1 8B via llama-swap / Ollama):** Fast, local code writing on your GPU.
- **CoreNGN (The Bridge):**
  1. Trims the context before it reaches the local model to **under 800 tokens** using RLM peek/search.
  2. Blocks syntax errors, dangerous `eval`/`os.system` calls, and `# TODO` placeholders via the 5-layer sandbox.
  3. Caches validated solutions with RRF ($k=60$) so future sub-tasks build on past work deterministically.

### Hindsight Adapter Configuration

Copy [`adapters/hindsight/config.sample.yml`](adapters/hindsight/config.sample.yml) into your agent’s configuration and point its Hindsight provider at the daemon:

```yaml
memory:
  provider: hindsight
  endpoint: http://127.0.0.1:8765   # corengn serve
  auto_retain: true                 # ingest every N turns via POST /retain
  retain_frequency_turns: 3
  token_ceiling: 299                # strict < 300-token recall budget
  mental_models:                    # mental-model taxonomy mapping
    - user-preferences
    - project-conventions
    - project-decisions
```

Every `POST /retain` carries a System-1 gatekeeper verdict; every `GET /recall` honours the strict `< 300 token` ceiling enforced by the response model.

---

## 🧩 Pi Integration (Code Graph Extension)

[`integrations/pi/`](integrations/pi/) ships a maintained Pi coding-agent extension that exposes project-aware Code Graph tools (`project_resolve`, `graph_search`, `graph_neighbors`, `graph_path`, `graph_impact`, `graph_context`) backed by the CoreNGN project registry — Pi never keeps a second registry:

```sh
ext="$HOME/.pi/agent/extensions/codegraph"
install -d "$ext"
install -m 644 integrations/pi/codegraph.ts "$ext/index.ts"
install -m 644 integrations/pi/project-scope.ts "$ext/project-scope.ts"
```

When the indexed graph returns zero hits (or the project is unindexed/stale), `graph_search` falls back to a bounded literal `rg` search strictly inside the verified project root. Requires Pi 1.8.0, a running CoreNGN daemon with the `/projects` API, and `rg`. Full behavior contract: [`integrations/pi/README.md`](integrations/pi/README.md).

---

## 🔒 Zero-VRAM Guarantee

CoreNGN is **CPU-only by construction**: embeddings run as float32 CPU vectors, retrieval is FTS5 BM25 + RRF, and no CUDA/ROCm runtime is ever loaded. The invariant is verified at three levels:

1. **Daemon health:** `GET /health` reports `"vram_bytes_used": 0` on every response.
2. **Host probe:** the E2E harness reads sysfs GPU counters (AMD) or `nvidia-smi` (NVIDIA) and confirms no device memory was allocated to the daemon process.
3. **Live E2E suite:** `engine/tests/test_phase_e_e2e_integration.py` spawns a real daemon, runs full pipelines + Time Travel intercept/resume against it, and re-checks the invariant end-to-end.

---

## 🧪 Testing & Verification

CoreNGN ships with an exhaustive, zero-mock test suite:

```bash
# Python engine — 125 tests (unit + project registry + live E2E daemon harness)
.venv/bin/python -m pytest

# .NET desktop client — 81 xUnit tests
dotnet test ui-desktop/CoreNGN.UI.sln -c Release
```

The Phase E E2E harness (`engine/tests/test_phase_e_e2e_integration.py`) spawns the *real* `corengn serve` daemon on an ephemeral port with an isolated SQLite WAL database and verifies: retain/recall under the 300-token ceiling, live `/ws/tracer` WebSocket + `/telemetry/stream` SSE frames for every macro-FSM node transition, Time Travel intercept → resume (human-in-the-loop), the Zero-VRAM invariant, graceful SIGTERM shutdown, and `PRAGMA integrity_check` on the WAL database.

Every single component—from cross-platform `sqlite-vec` loading (macOS ARM64, Linux x86_64), AST sandboxing, RRF ranking math, Git branch isolation, to 4-node LangGraph FSM convergence—is deterministically verified on every commit.

---

## 📜 License

CoreNGN is open-source software licensed under the **[MIT License](LICENSE)**.
Created for developers who believe local AI should be fast, private, and deterministic.
