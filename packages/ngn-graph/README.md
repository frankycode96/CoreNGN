# ngn-graph

Neutral, dependency-free SQLite + FTS5 knowledge graph store and recursive-CTE query library.

## Core Design

- **Zero mandatory dependencies**: core (`store`, `query`, `context`, `models`) relies strictly on the Python standard library (`sqlite3`, `dataclasses`, `hashlib`, `json`, `re`).
- **Connection-neutral**: functions accept any caller-managed `sqlite3.Connection` so applications can keep their own pooling and transaction boundaries.
- **Optional code adapter (`ngn-graph[code]`)**: integrates `graphifyy` (tree-sitter multi-language AST graph extraction) behind a process lock and external cache directory without polluting indexed repositories.
