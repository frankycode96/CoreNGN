import { execFile, spawn } from "node:child_process";
import { realpathSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { isAbsolute, relative, resolve, sep } from "node:path";
import { promisify } from "node:util";

interface Project {
  id: string;
  root: string;
  graph_state: "indexed" | "unindexed" | "stale";
  graph_scope: string | null;
}

export type ProjectResolution =
  | { status: "resolved"; project: Project; file?: string }
  | { status: "unknown" | "ambiguous" | "unavailable"; candidates?: { id: string; name: string }[] };

type FetchResolution = (path: string) => Promise<ProjectResolution>;
const run = promisify(execFile);

export async function resolveProject(fetchResolution: FetchResolution, selector: string, file?: string): Promise<ProjectResolution> {
  if (!selector.trim()) throw new Error("An exact project selector is required.");
  const query = new URLSearchParams({ selector });
  const result = await fetchResolution(`/projects/resolve?${query}`);
  if (result.status !== "resolved") {
    if (!["unknown", "ambiguous", "unavailable"].includes(result.status)) throw new Error("Invalid project resolver response.");
    return result;
  }
  const { root } = result.project;
  verifyRoot(root);
  return file === undefined ? result : { ...result, file: verifiedFile(root, file) };
}

function verifyRoot(root: string) {
  if (!isAbsolute(root) || realpathSync(root) !== root || !statSync(root).isDirectory()
      || root === sep || root === realpathSync(homedir())) {
    throw new Error("Project is not a verified, bounded local root.");
  }
}

export async function legacyIndexedProject(
  fetchResolution: FetchResolution, fetchProjects: () => Promise<Project[]>, scope?: string,
): Promise<Project | undefined> {
  // Only an explicit graph scope can authorize legacy fallback, never cwd or a basename.
  if (!scope || !/^[0-9a-f]{12}$/.test(scope)) return undefined;
  const projects = await fetchProjects();
  if (!Array.isArray(projects)) throw new Error("Invalid project registry response.");
  const matches = projects.filter(p => p.graph_state === "indexed" && p.graph_scope === scope);
  if (matches.length !== 1) return undefined;
  const resolved = await resolveProject(fetchResolution, matches[0].id);
  if (resolved.status !== "resolved") return undefined;
  const project = resolved.project;
  return project.id === matches[0].id && project.root === matches[0].root
    && project.graph_state === "indexed" && project.graph_scope === scope ? project : undefined;
}

function verifiedFile(root: string, file: string): string {
  if (!file || isAbsolute(file) || file.split(/[\\/]/).includes("..")) {
    throw new Error("Expected a relative file path inside the project.");
  }
  const target = realpathSync(resolve(root, file));
  const fromRoot = relative(root, target);
  if (!fromRoot || fromRoot === ".." || fromRoot.startsWith(`..${sep}`) || isAbsolute(fromRoot) || !statSync(target).isFile()) {
    throw new Error("File does not resolve inside the registered project root.");
  }
  return target;
}

export async function projectGraphScope(fetchResolution: FetchResolution, project?: string, repo?: string): Promise<Project | undefined> {
  if (project === undefined) return undefined;
  if (repo !== undefined) throw new Error("Use either project or repo, not both.");
  const result = await resolveProject(fetchResolution, project);
  if (result.status !== "resolved") throw new Error(`Project '${project}' is ${result.status}; no search performed.`);
  return result.project;
}

export function indexedScope(project: Project): string {
  if (project.graph_state !== "indexed" || !project.graph_scope || !/^[0-9a-f]{12}$/.test(project.graph_scope)) {
    throw new Error("Project has no current graph index. Resolve a file or use project-scoped graph_search.");
  }
  return project.graph_scope;
}

async function scopedRipgrep(root: string, args: string[], signal?: AbortSignal): Promise<string> {
  try {
    const { stdout } = await run("rg", args, { cwd: root, signal, encoding: "utf8", timeout: 5000, maxBuffer: 256 * 1024 });
    return stdout;
  } catch (error) {
    if ((error as { code?: unknown }).code === 1) return "";
    throw new Error("Scoped filesystem search failed or exceeded its time/output budget.");
  }
}

function enumerateMatchingFiles(root: string, fragment: string, limit: number, signal?: AbortSignal): Promise<string[]> {
  return new Promise((resolveMatches, reject) => {
    const child = spawn("rg", ["--no-config", "--files", "--null", "--", "."], {
      cwd: root, signal, timeout: 5000, killSignal: "SIGKILL", stdio: ["ignore", "pipe", "ignore"],
    });
    const matches: string[] = [];
    let pending = "";
    let failed = false;
    child.on("error", () => { failed = true; });
    child.stdout.setEncoding("utf8");
    child.stdout.on("error", () => { failed = true; child.kill("SIGKILL"); });
    child.stdout.on("data", (chunk: string) => {
      if (failed || matches.length >= limit) return;
      const available = pending + chunk;
      let start = 0;
      for (let end = available.indexOf("\0"); end !== -1; end = available.indexOf("\0", start)) {
        const path = available.slice(start, end);
        start = end + 1;
        if (!path.replace(/^\.\//, "").includes(fragment)) continue;
        try { matches.push(verifiedFile(root, path)); }
        catch { continue; } // Never return a vanished file or a path outside the root.
        if (matches.length >= limit) {
          child.kill("SIGKILL");
          return;
        }
      }
      pending = available.slice(start);
      if (pending.length > 16 * 1024) {
        failed = true;
        child.kill("SIGKILL");
      }
    });
    child.once("close", code => {
      if (failed || signal?.aborted || (matches.length < limit && (pending || (code !== 0 && code !== 1)))) {
        reject(new Error("Scoped filename search failed or exceeded its time/path budget."));
      } else {
        resolveMatches(matches);
      }
    });
  });
}

export async function searchProjectFiles(project: Project, query: string, limit: number, signal?: AbortSignal) {
  if (!query.trim() || /[\r\n\0]/.test(query)) throw new Error("Filesystem search requires one non-empty literal query.");
  const maxHits = Math.max(1, Math.min(40, Math.trunc(limit)));
  const args = ["--no-config", "--json", "--fixed-strings", "--max-count", "2", "--", query, "."];
  verifyRoot(project.root);
  const stdout = await scopedRipgrep(project.root, args, signal);
  const hits: { file: string; line: number | null; text: string }[] = [];
  for (const raw of stdout.trim().split("\n")) {
    if (!raw) continue;
    const item = JSON.parse(raw);
    if (item.type !== "match" || !item.data.path.text) continue;
    let target: string;
    try { target = verifiedFile(project.root, item.data.path.text); }
    catch { continue; } // A relocated, removed or escaping target is not usable.
    hits.push({ file: target, line: item.data.line_number, text: (item.data.lines.text || "").trim().slice(0, 300) });
    if (hits.length >= maxHits) break;
  }
  if (hits.length) return hits;

  const fragment = query.trim().replaceAll("\\", "/").replace(/^\.\//, "");
  if (!fragment) return hits;
  verifyRoot(project.root);
  const files = await enumerateMatchingFiles(project.root, fragment, maxHits, signal);
  return files.map(file => ({ file, line: null, text: "" }));
}
