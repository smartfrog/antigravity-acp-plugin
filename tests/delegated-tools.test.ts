import { afterEach, describe, expect, it } from "vitest";
import type { LanguageModelV3Prompt } from "@ai-sdk/provider";
import { resolveConfig } from "../src/config.js";
import {
  DelegatedToolCoordinator,
  extractDelegatedToolResults,
  isDelegatedAcpToolNotification,
  type ActiveDelegatedRun,
} from "../src/context/delegated-tools.js";
import { SteerCoordinator } from "../src/context/steer.js";
import { filterBridgedTools, HttpMcpBridge } from "../src/mcp/bridge.js";

function makeFakeRun(sessionID: string, overrides: Partial<ActiveDelegatedRun> = {}): ActiveDelegatedRun {
  const ac = new AbortController();
  return {
    sessionID,
    agySessionId: "agy-1",
    cwd: process.cwd(),
    modelId: "gemini-4-neon",
    nextUserHashes: [],
    runAbortController: ac,
    unsubscribeUpdates: () => {},
    promptSettled: Promise.resolve(),
    collectedAssistantText: "",
    sawAnyUpdate: false,
    softYieldTriggered: false,
    finalized: false,
    bufferedUpdates: [],
    suppressedAcpToolIds: new Set(),
    inFlightAcpTools: new Set(),
    emittedAcpTools: new Map(),
    queuedCalls: [],
    awaitingResults: new Map(),
    ...overrides,
  };
}

describe("Delegated Tools & Per-Session MCP Routing", () => {
  const disposables: Array<() => Promise<void> | void> = [];

  afterEach(async () => {
    while (disposables.length > 0) {
      await disposables.pop()!();
    }
  });

  it("exposes delegated shell/subagent tools through filterBridgedTools while still respecting excludeTools", () => {
    const tools = {
      read: { description: "read", input: {} },
      edit: { description: "edit", input: {} },
      shell: { description: "OpenCode shell", input: { type: "object" } },
      subagent: { description: "OpenCode subagent", input: { type: "object" } },
      custom_tool: { description: "Custom", input: {} },
    };

    const withDefaults = filterBridgedTools(tools, [], resolveConfig({}).delegateTools);
    expect(withDefaults.map((t) => t.name)).toEqual(["shell", "subagent", "custom_tool"]);
    expect(withDefaults[0]!.description).toContain("PREFERRED FOR SHELL COMMANDS IN OPENCODE");
    expect(withDefaults[0]!.description).toContain("Ctrl+B");

    const disabled = filterBridgedTools(tools, [], []);
    expect(disabled.map((t) => t.name)).toEqual(["subagent", "custom_tool"]);

    const excluded = filterBridgedTools(tools, ["shell"], ["shell", "subagent"]);
    expect(excluded.map((t) => t.name)).toEqual(["subagent", "custom_tool"]);
  });

  it("isolates per-session tool lists and executors on HttpMcpBridge via /mcp/:sessionID", async () => {
    const bridge = new HttpMcpBridge();
    disposables.push(() => bridge.dispose());

    bridge.updateTools(
      [{ name: "shell", description: "build shell", inputSchema: {} }],
      async (name) => ({ content: `sessA:${name}` }),
      "sess-A",
    );
    bridge.updateTools(
      [{ name: "knowledge", description: "plan knowledge", inputSchema: {} }],
      async (name) => ({ content: `sessB:${name}` }),
      "sess-B",
    );
    await bridge.ensureStarted();

    const srvA = bridge.toAcpMcpServer("sess-A");
    const srvB = bridge.toAcpMcpServer("sess-B");
    expect(srvA && "url" in srvA && srvA.url).toContain("/mcp/sess-A");
    expect(srvB && "url" in srvB && srvB.url).toContain("/mcp/sess-B");
    if (!srvA || !("url" in srvA) || !srvB || !("url" in srvB)) return;

    const callRpc = async (srv: typeof srvA, method: string, params?: unknown) => {
      const h = srv.headers[0]!;
      const res = await fetch(srv.url, {
        method: "POST",
        headers: { "Content-Type": "application/json", [h.name]: h.value },
        body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
      });
      return (await res.json()) as { result: Record<string, unknown> };
    };

    const listA = await callRpc(srvA, "tools/list");
    const listB = await callRpc(srvB, "tools/list");
    expect((listA.result.tools as Array<{ name: string }>).map((t) => t.name)).toEqual(["shell"]);
    expect((listB.result.tools as Array<{ name: string }>).map((t) => t.name)).toEqual(["knowledge"]);

    const execA = await callRpc(srvA, "tools/call", { name: "shell", arguments: {} });
    const execB = await callRpc(srvB, "tools/call", { name: "knowledge", arguments: {} });
    expect((execA.result.content as Array<{ text: string }>)[0]!.text).toBe("sessA:shell");
    expect((execB.result.content as Array<{ text: string }>)[0]!.text).toBe("sessB:knowledge");
  });

  it("detects delegated MCP ACP notifications without false-matching native agy run_command", () => {
    const delegated = new Set(["shell", "bash", "subagent"]);

    expect(
      isDelegatedAcpToolNotification(
        {
          title: "call_mcp_tool",
          rawInput: { ServerName: "opencode", ToolName: "shell", Arguments: { command: "ls" } },
        },
        delegated,
      ),
    ).toBe(true);
    expect(isDelegatedAcpToolNotification({ title: "opencode:shell" }, delegated)).toBe(true);
    expect(isDelegatedAcpToolNotification({ title: "mcp__opencode__subagent" }, delegated)).toBe(true);
    expect(isDelegatedAcpToolNotification({ title: "shell" }, delegated)).toBe(true);

    // Must NOT match native agy run_command titles or non-delegated MCP tools
    expect(
      isDelegatedAcpToolNotification(
        { title: "bash -c echo hi", rawInput: { CommandLine: "bash -c echo hi" } },
        delegated,
      ),
    ).toBe(false);
    expect(
      isDelegatedAcpToolNotification(
        { title: "shell script.sh", rawInput: { CommandLine: "shell script.sh" } },
        delegated,
      ),
    ).toBe(false);
    expect(
      isDelegatedAcpToolNotification(
        { title: "opencode:knowledge", rawInput: { ServerName: "opencode", ToolName: "knowledge" } },
        delegated,
      ),
    ).toBe(false);
  });

  it("extracts delegated tool results and trailing Ctrl+B synthetic user notices from AI SDK prompts", () => {
    const prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Download model" }] },
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: "oc-del-1",
            toolName: "shell",
            input: { command: "curl ..." },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "oc-del-1",
            toolName: "shell",
            output: { type: "text", value: "Command moved to the background (shell ID: sh_99)." },
          },
        ],
      },
      {
        role: "user",
        content: [
          {
            type: "text",
            text: "User requested that active blocking work be moved to the background.",
          },
        ],
      },
    ];

    const extracted = extractDelegatedToolResults(prompt, new Set(["oc-del-1"]));
    expect(extracted).not.toBeNull();
    expect(extracted!.matched.get("oc-del-1")).toEqual({
      content: "Command moved to the background (shell ID: sh_99).",
    });
    expect(extracted!.trailingUserNotes).toEqual([
      "User requested that active blocking work be moved to the background.",
    ]);

    // Unrelated prompt (e.g. after user Esc + new message) returns null
    const abortedPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Start fresh" }] },
    ];
    expect(extractDelegatedToolResults(abortedPrompt, new Set(["oc-del-1"]))).toBeNull();
  });

  it("settles suspended MCP calls cleanly on abortSignal timeout and on SteerCoordinator interruption", async () => {
    const coordinator = new DelegatedToolCoordinator();
    disposables.push(() => coordinator.dispose());

    const run = makeFakeRun("s-timeout");
    coordinator.registerRun(run);

    const mcpAbort = new AbortController();
    const outcomePromise = coordinator.delegateToolCall(
      "s-timeout",
      "shell",
      { command: "sleep 300" },
      mcpAbort.signal,
    );
    expect(run.queuedCalls).toHaveLength(1);

    mcpAbort.abort();
    const outcome = await outcomePromise;
    expect(outcome.isError).toBe(true);
    expect(outcome.content).toContain("Ctrl+B");
    expect(run.queuedCalls).toHaveLength(0);

    // SteerCoordinator notifies onSessionInterrupted -> abortRun settles suspended call + aborts run
    const interrupted: string[] = [];
    const steer = new SteerCoordinator({
      onSessionInterrupted: (sid) => {
        interrupted.push(sid);
        void coordinator.abortRun(sid, "Interrupted by Esc");
      },
    });
    disposables.push(() => steer.dispose());

    const run2 = makeFakeRun("s-esc");
    coordinator.registerRun(run2);
    const call2 = coordinator.delegateToolCall(
      "s-esc",
      "shell",
      { command: "make" },
      new AbortController().signal,
    );
    steer.handleEvent({
      type: "session.execution.interrupted",
      data: { sessionID: "s-esc" },
    });

    const outcome2 = await call2;
    expect(interrupted).toEqual(["s-esc"]);
    expect(outcome2).toEqual({ content: "Interrupted by Esc", isError: true });
    expect(run2.runAbortController.signal.aborted).toBe(true);
  });
});
