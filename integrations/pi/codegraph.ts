import { Type } from "typebox";
import { defineTool, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { existsSync, realpathSync } from "node:fs";
import { dirname, isAbsolute, join, relative, resolve, sep } from "node:path";
import { indexedScope, legacyIndexedProject, projectGraphScope, resolveProject, searchProjectFiles } from "./project-scope.ts";

const CORENGN_URL = (
  process.env.CORENGN_URL ||
  process.env.HINDSIGHT_API_URL ||
  "http://127.0.0.1:8766"
).replace(/\/+$/, "");

function buildHeaders(hasJsonBody: boolean): Record<string, string> {
  const headers: Record<string, string> = {};
  if (hasJsonBody) {
    headers["Content-Type"] = "application/json";
  }
  const token = (process.env.CORENGN_AUTH_TOKEN || "").trim();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

async function graphFetch(
  path: string,
  method: "GET" | "POST" | "DELETE" = "GET",
  body?: unknown,
  timeoutMs = 10000
): Promise<any> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${CORENGN_URL}${path}`, {
      method,
      headers: buildHeaders(body !== undefined),
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    const text = await res.text();
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${text}`);
    }
    return text ? JSON.parse(text) : {};
  } finally {
    clearTimeout(timer);
  }
}

function findGitRoot(startDir: string): string | null {
  let current = resolve(startDir);
  for (let i = 0; i < 12; i++) {
    if (existsSync(join(current, ".git"))) {
      return current;
    }
    const parent = dirname(current);
    if (parent === current) {
      break;
    }
    current = parent;
  }
  return null;
}

function isWithinAllowlist(targetPath: string, roots: string[]): boolean {
  return roots.some((root) => {
    const fromRoot = relative(root, targetPath);
    return !isAbsolute(fromRoot) && fromRoot !== ".." && !fromRoot.startsWith(`..${sep}`);
  });
}

const projectResolveTool = defineTool({
  name: "project_resolve",
  label: "Resolve CoreNGN Project",
  description: "Resolve the explicitly named CoreNGN project before searching, regardless of cwd. Before editing an existing file, pass its project-relative path to verify the real path. Never scan HOME or guess a copy for unresolved projects.",
  parameters: Type.Object({
    selector: Type.String({ description: "Exact registered project name, ID, or root" }),
    file: Type.Optional(Type.String({ description: "Existing project-relative file to verify before editing" })),
  }),
  async execute(_id, params) {
    try {
      const data = await resolveProject(graphFetch, params.selector, params.file);
      return { content: [{ type: "text", text: JSON.stringify(data) }], details: data };
    } catch (err: any) {
      return { content: [{ type: "text", text: `project_resolve error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

const graphSearchTool = defineTool({
  name: "graph_search",
  label: "Code Graph Search",
  description:
    "Search indexed symbols before reading source. If the graph has no hits, use a bounded literal search only inside a verified project root.",
  parameters: Type.Object({
    query: Type.String({ description: "Symbol name, path fragment, or keyword" }),
    repo: Type.Optional(Type.String({ description: "Legacy repository path or 12-char scope ID; omit if project is set" })),
    project: Type.Optional(Type.String({ description: "Exact CoreNGN project name, ID, or root; takes precedence over cwd" })),
    kind: Type.Optional(Type.String({ description: "Optional node kind filter" })),
    limit: Type.Optional(Type.Number({ description: "Max hits (default 20)" })),
  }),
  async execute(_id, params, signal) {
    try {
      const project = await projectGraphScope(graphFetch, params.project, params.repo);
      const filesystemSearch = async (target: NonNullable<typeof project>) => {
        const hits = await searchProjectFiles(target, params.query, params.limit ?? 20, signal);
        const lines = hits.map(hit => hit.line === null ? hit.file : `${hit.file}:${hit.line}: ${hit.text}`);
        return {
          content: [{ type: "text" as const, text: lines.join("\n") || "No literal matches inside the project root." }],
          details: { source: "filesystem", root: target.root, hits },
        };
      };
      if (project && (project.graph_state === "unindexed" || project.graph_state === "stale")) {
        return await filesystemSearch(project);
      }
      const qs = new URLSearchParams({ q: params.query });
      if (project) qs.set("repo", indexedScope(project));
      else if (params.repo) qs.set("repo", params.repo);
      if (params.kind) qs.set("kind", params.kind);
      if (params.limit) qs.set("limit", String(params.limit));
      const data = await graphFetch(`/graph/search?${qs.toString()}`);
      if (!Array.isArray(data.nodes)) throw new Error("Invalid graph search response.");
      const nodes = data.nodes;
      if (nodes.length === 0) {
        if (project) {
          const current = await projectGraphScope(graphFetch, project.id);
          if (!current || current.id !== project.id || current.root !== project.root || indexedScope(current) !== indexedScope(project)) {
            throw new Error("Project graph or root changed during search; retry explicitly.");
          }
          return await filesystemSearch(current);
        }
        const legacy = await legacyIndexedProject(graphFetch, () => graphFetch("/projects"), params.repo);
        if (legacy) return await filesystemSearch(legacy);
        return { content: [{ type: "text", text: `No graph nodes matched '${params.query}'.` }], details: data };
      }
      const lines = nodes.map(
        (n: any, i: number) =>
          `${i + 1}. ${n.label} [${n.kind}] @ ${n.location || n.source_key || "-"} (id=${n.node_id})`
      );
      return { content: [{ type: "text", text: lines.join("\n") }], details: data };
    } catch (err: any) {
      return { content: [{ type: "text", text: `graph_search error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

const graphNeighborsTool = defineTool({
  name: "graph_neighbors",
  label: "Code Graph Neighbors",
  description: "Inspect callers, callees, imports, and k-hop neighbors of a symbol in CoreNGN Code Graph.",
  parameters: Type.Object({
    node: Type.String({ description: "Exact node_id or symbol name" }),
    repo: Type.Optional(Type.String({ description: "Legacy repository path or scope ID; omit if project is set" })),
    project: Type.Optional(Type.String({ description: "Exact CoreNGN project name, ID, or root; takes precedence over cwd" })),
    depth: Type.Optional(Type.Number({ description: "Hop depth 1..6 (default 1)" })),
    direction: Type.Optional(Type.String({ description: "'out', 'in', or 'both' (default 'both')" })),
    relations: Type.Optional(Type.String({ description: "Comma-separated edge relations filter" })),
  }),
  async execute(_id, params) {
    try {
      const qs = new URLSearchParams({
        node: params.node,
        depth: String(params.depth ?? 1),
        direction: params.direction ?? "both",
      });
      const project = await projectGraphScope(graphFetch, params.project, params.repo);
      if (project) qs.set("repo", indexedScope(project));
      else if (params.repo) qs.set("repo", params.repo);
      if (params.relations) qs.set("relations", params.relations);
      const data = await graphFetch(`/graph/neighbors?${qs.toString()}`);
      const edges = Array.isArray(data.edges) ? data.edges : [];
      const nodes = Array.isArray(data.nodes) ? data.nodes : [];
      const summary = [
        `Root: ${data.node?.label || params.node} (${data.node?.node_id || "-"})`,
        `Neighbors (${nodes.length}):`,
        ...nodes.slice(0, 30).map((n: any) => `  - ${n.label} [${n.kind}] @ ${n.location || n.source_key || "-"} (id=${n.node_id})`),
        `Edges (${edges.length}):`,
        ...edges.slice(0, 30).map((e: any) => `  - ${e.src} --[${e.relation}|${e.confidence}]--> ${e.dst}`),
      ].join("\n");
      return { content: [{ type: "text", text: summary }], details: data };
    } catch (err: any) {
      return { content: [{ type: "text", text: `graph_neighbors error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

const graphPathTool = defineTool({
  name: "graph_path",
  label: "Code Graph Path",
  description: "Find shortest dependency/call path between two symbols in CoreNGN Code Graph.",
  parameters: Type.Object({
    from: Type.String({ description: "Source symbol or node_id" }),
    to: Type.String({ description: "Target symbol or node_id" }),
    repo: Type.Optional(Type.String({ description: "Legacy repository path or scope ID; omit if project is set" })),
    project: Type.Optional(Type.String({ description: "Exact CoreNGN project name, ID, or root; takes precedence over cwd" })),
    max_depth: Type.Optional(Type.Number({ description: "Max BFS depth (default 6)" })),
  }),
  async execute(_id, params) {
    try {
      const qs = new URLSearchParams({
        from: params.from,
        to: params.to,
        max_depth: String(params.max_depth ?? 6),
      });
      const project = await projectGraphScope(graphFetch, params.project, params.repo);
      if (project) qs.set("repo", indexedScope(project));
      else if (params.repo) qs.set("repo", params.repo);
      const data = await graphFetch(`/graph/path?${qs.toString()}`);
      if (!data.found) {
        return { content: [{ type: "text", text: `No path found between '${params.from}' and '${params.to}'.` }], details: data };
      }
      const steps = (data.edges || []).map(
        (e: any) => `${e.src} --[${e.relation}]--> ${e.dst}`
      );
      return {
        content: [{ type: "text", text: `Path (depth=${data.depth}):\n${steps.join("\n")}` }],
        details: data,
      };
    } catch (err: any) {
      return { content: [{ type: "text", text: `graph_path error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

const graphImpactTool = defineTool({
  name: "graph_impact",
  label: "Code Graph Impact",
  description: "Compute reverse blast radius: callers, importers, subclasses, and references depending on a symbol.",
  parameters: Type.Object({
    node: Type.String({ description: "Target symbol or node_id" }),
    repo: Type.Optional(Type.String({ description: "Legacy repository path or scope ID; omit if project is set" })),
    project: Type.Optional(Type.String({ description: "Exact CoreNGN project name, ID, or root; takes precedence over cwd" })),
    depth: Type.Optional(Type.Number({ description: "Reverse traversal depth (default 4)" })),
  }),
  async execute(_id, params) {
    try {
      const qs = new URLSearchParams({
        node: params.node,
        depth: String(params.depth ?? 4),
      });
      const project = await projectGraphScope(graphFetch, params.project, params.repo);
      if (project) qs.set("repo", indexedScope(project));
      else if (params.repo) qs.set("repo", params.repo);
      const data = await graphFetch(`/graph/impact?${qs.toString()}`);
      const items = Array.isArray(data.items) ? data.items : [];
      if (items.length === 0) {
        return { content: [{ type: "text", text: `No downstream dependents found for '${params.node}'.` }], details: data };
      }
      const lines = items.slice(0, 40).map(
        (it: any) =>
          `- [depth=${it.depth} via ${it.via_relation}] ${it.node?.label} @ ${it.node?.location || it.node?.source_key || "-"} (${it.node?.node_id})`
      );
      return {
        content: [{ type: "text", text: `Impact for ${data.target?.label || params.node} (${data.total} total):\n${lines.join("\n")}` }],
        details: data,
      };
    } catch (err: any) {
      return { content: [{ type: "text", text: `graph_impact error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

const graphContextTool = defineTool({
  name: "graph_context",
  label: "Code Graph Context",
  description: "Fetch a token-budgeted symbol + neighbor + impact summary block before opening source files.",
  parameters: Type.Object({
    query: Type.String({ description: "Topic, class, function, or file path to summarize" }),
    repo: Type.Optional(Type.String({ description: "Legacy repository path or scope ID; omit if project is set" })),
    project: Type.Optional(Type.String({ description: "Exact CoreNGN project name, ID, or root; takes precedence over cwd" })),
    budget: Type.Optional(Type.Number({ description: "Character budget (default 6000)" })),
  }),
  async execute(_id, params) {
    try {
      const qs = new URLSearchParams({
        q: params.query,
        budget: String(params.budget ?? 6000),
      });
      const project = await projectGraphScope(graphFetch, params.project, params.repo);
      if (project) qs.set("repo", indexedScope(project));
      else if (params.repo) qs.set("repo", params.repo);
      const data = await graphFetch(`/graph/context?${qs.toString()}`);
      return { content: [{ type: "text", text: data.text || "No context available." }], details: data };
    } catch (err: any) {
      return { content: [{ type: "text", text: `graph_context error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

const graphIndexTool = defineTool({
  name: "graph_index",
  label: "Code Graph Index",
  description: "Schedule incremental AST indexing for a repository inside the CORENGN_GRAPH_ROOTS allowlist.",
  parameters: Type.Object({
    repo_path: Type.String({ description: "Repository path inside a root configured in the daemon's CORENGN_GRAPH_ROOTS" }),
    force: Type.Optional(Type.Boolean({ description: "Force full re-index (default false)" })),
  }),
  async execute(_id, params) {
    try {
      const data = await graphFetch("/graph/index", "POST", {
        repo_path: params.repo_path,
        force: params.force ?? false,
      });
      return {
        content: [{ type: "text", text: `Scheduled code graph index job ${data.job_id} (scope=${data.scope}, status=${data.status}).` }],
        details: data,
      };
    } catch (err: any) {
      return { content: [{ type: "text", text: `graph_index error: ${err.message}` }], details: undefined, isError: true };
    }
  },
});

export default function (pi: ExtensionAPI) {
  pi.registerTool(projectResolveTool);
  pi.registerTool(graphSearchTool);
  pi.registerTool(graphNeighborsTool);
  pi.registerTool(graphPathTool);
  pi.registerTool(graphImpactTool);
  pi.registerTool(graphContextTool);
  pi.registerTool(graphIndexTool);

  let debounceTimer: ReturnType<typeof setTimeout> | null = null;
  let dirtyRepoRoot: string | null = null;

  async function triggerIncrementalIndex(repoRoot: string): Promise<void> {
    try {
      const target = realpathSync(repoRoot);
      const { allowlist } = await graphFetch("/graph/status", "GET", undefined, 2500);
      if (!Array.isArray(allowlist) || !isWithinAllowlist(target, allowlist)) return;
      await graphFetch("/graph/index", "POST", { repo_path: target, force: false }, 2500);
    } catch {
      // Non-blocking: silently ignore when corengn-daemon is offline.
    }
  }

  function scheduleReindex(repoRoot: string): void {
    dirtyRepoRoot = repoRoot;
    if (debounceTimer) clearTimeout(debounceTimer);
    debounceTimer = setTimeout(() => {
      const target = dirtyRepoRoot;
      dirtyRepoRoot = null;
      debounceTimer = null;
      if (target) void triggerIncrementalIndex(target);
    }, 3000);
  }

  async function flushReindex(): Promise<void> {
    if (debounceTimer) {
      clearTimeout(debounceTimer);
      debounceTimer = null;
    }
    const target = dirtyRepoRoot;
    dirtyRepoRoot = null;
    if (target) {
      await triggerIncrementalIndex(target);
    }
  }

  pi.on("session_start", async () => {
    const gitRoot = findGitRoot(process.cwd());
    if (gitRoot) {
      await triggerIncrementalIndex(gitRoot);
    }
  });

  pi.on("tool_result", async (event, ctx) => {
    if (event.isError) return undefined;
    const cwd = ctx?.cwd || process.cwd();
    const isFileEdit = event.toolName === "write" || event.toolName === "edit";
    const isMutatingGit =
      event.toolName === "bash" &&
      typeof event.input?.command === "string" &&
      /\bgit\s+(checkout|pull|merge|rebase|cherry-pick|mv|rm)\b/.test(event.input.command);

    if (!isFileEdit && !isMutatingGit) return undefined;

    const hintPath =
      isFileEdit && typeof event.input?.path === "string"
        ? dirname(resolve(cwd, event.input.path))
        : cwd;
    const gitRoot = findGitRoot(hintPath) ?? findGitRoot(cwd);
    if (gitRoot) {
      scheduleReindex(gitRoot);
    }
    return undefined;
  });

  pi.on("agent_settled", async () => {
    await flushReindex();
  });

  pi.on("session_shutdown", async () => {
    await flushReindex();
  });
}
