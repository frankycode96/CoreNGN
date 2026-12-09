# CoreNGN Code Graph for Pi

`codegraph.ts` is the maintained copy of the Pi extension. It uses CoreNGN's
project registry directly; Pi does not maintain a second registry. This copy is
not installed automatically. It requires Pi 1.8.0, CoreNGN with the `/projects`
API, and `rg` for the scoped literal-search fallback.

- When the task names a project, pass its exact `project` selector to the graph
  tools, regardless of the session's current directory. For availability, or
  to verify an existing project-relative file before an edit, use
  `project_resolve`. Do not substitute a different checkout after an error.
- `graph_search` uses an indexed project's current scope first. On zero graph
  hits, or if the project is unindexed or stale, it searches literally inside
  the verified root, then tries a filename/path fragment if no contents match.
  Filesystem hits are not AST nodes and do not have a node kind. Other graph
  operations require a current index. An unknown, ambiguous, or unavailable
  project never triggers a filesystem search. Project lookup does not index folders.
- An explicit legacy 12-character graph scope can also fall back on zero hits
  if it maps to exactly one verified registry root with that current scope.
  Implicit graph selection or an unmapped scope does not authorize a filesystem
  search. Other legacy behavior is unchanged. Do not mix `repo` and `project`
  on a call. `project_resolve(file=…)`
  verifies a file on demand, not a global interceptor of built-in edit tools.

## Install in Pi

From the CoreNGN checkout, put the entry point and its helper in a dedicated
extension directory. Pi discovers `index.ts` there, and the relative helper
import remains intact:

```sh
ext="$HOME/.pi/agent/extensions/codegraph"
install -d "$ext"
install -m 644 integrations/pi/codegraph.ts "$ext/index.ts"
install -m 644 integrations/pi/project-scope.ts "$ext/project-scope.ts"
```

If you already have `~/.pi/agent/extensions/codegraph.ts`, back it up and move
it outside the extensions directory before reloading Pi. Keep only one Code
Graph entry point. Do not copy `project-scope.ts` or `project-probe.ts` directly
into `~/.pi/agent/extensions/`: Pi would try to load them as standalone
extensions. `project-scope.ts` is an imported helper, not an extension factory;
`project-probe.ts` is for testing only. Run `/reload` or restart Pi after the
change.

## Isolated test

Run from the checkout with CoreNGN's Python environment, setting `PI_TEST_CLI`
to the installed Pi package's `dist/bundle/cli.js` entry point:

```sh
export PI_TEST_CLI=/path/to/pi-coding-agent/dist/bundle/cli.js
PYTHONPATH="$PWD/engine/src" python -B -m pytest -q -s -p no:cacheprovider \
  integrations/pi/test_project_consumer.py
```

The fixture starts a loopback daemon with temporary databases and uses a new
Pi profile in offline JSON mode. A scripted provider invokes the real Pi tool dispatcher,
including schema validation, without a network or local model call. The test
records CoreNGN HTTP requests and the filesystem search cwd.

For a real-model smoke test, use a temporary profile, the candidate extension,
and an isolated daemon from a deliberately unrelated cwd. Allow only the
resolver, graph search and read tools; cap the run at 30 seconds. On Linux,
launch Pi with `start_new_session=True`, terminate its process group in a
`finally` block (SIGTERM, then SIGKILL after a short grace period), and reap it.
Inspect the JSON tool trace for the exact project, filesystem-fallback source,
and verified file. Do not start a GPU runner as part of this test.
