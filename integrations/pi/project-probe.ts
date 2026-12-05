// Test fixture: a deterministic provider calls a probe tool; Pi dispatches and validates nested calls.
import { createAssistantMessageEventStream } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { writeFileSync } from "node:fs";
import { Type } from "typebox";
import register from "./codegraph.ts";

export default function probe(pi: ExtensionAPI) {
  register(pi);
  pi.registerTool({
    name: "project_probe",
    label: "Project integration probe",
    description: "Dispatch the fixture calls through Pi.",
    reachesTools: () => "all",
    parameters: Type.Object({}),
    async execute(_id, _params, signal, _onUpdate, ctx) {
      const trace = [];
      for (const [name, params] of JSON.parse(process.env.PROJECT_PROBE_CASES!)) {
        const outcome = await ctx.executeTool(name, params, { signal });
        trace.push([name, params, { ...outcome.result, isError: outcome.isError, ran: outcome.durationMs !== undefined }]);
      }
      writeFileSync(process.env.PROJECT_PROBE_TRACE!, JSON.stringify({ cwd: ctx.cwd, trace }));
      return { content: [{ type: "text", text: "Probe complete" }], details: {} };
    },
  });
  let issued = false;
  const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  pi.registerProvider("project-probe", {
    baseUrl: "http://127.0.0.1",
    apiKey: "fixture",
    api: "project-probe-fixture",
    models: [{ id: "fixture", name: "Fixture", reasoning: false, input: ["text"], cost, contextWindow: 16384, maxTokens: 512 }],
    streamSimple(model) {
      const stream = createAssistantMessageEventStream();
      const reason = issued ? "stop" : "toolUse";
      const content = issued
        ? [{ type: "text" as const, text: "Done" }]
        : [{ type: "toolCall" as const, id: "probe-call", name: "project_probe", arguments: {} }];
      issued = true;
      stream.push({ type: "done", reason, message: {
        role: "assistant", content, api: model.api, provider: model.provider, model: model.id,
        usage: { ...cost, totalTokens: 0, cost: { ...cost, total: 0 } }, stopReason: reason, timestamp: Date.now(),
      } });
      return stream;
    },
  });
}
