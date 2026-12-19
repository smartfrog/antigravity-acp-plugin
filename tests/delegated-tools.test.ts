import { afterEach, describe, expect, it } from "vitest";
import type { LanguageModelV3Prompt } from "@ai-sdk/provider";
import { resolveConfig } from "../src/config.js";
import {
  DelegatedToolCoordinator,
  extractDelegatedToolResults,
  isDelegatedAcpToolNotification,
  isOpenCodeMcpToolCall,
} from "../src/context/delegated-tools.js";
import { SteerCoordinator } from "../src/context/steer.js";
import { TurnContextRegistry } from "../src/context/turn-metadata.js";
import { filterBridgedTools, HttpMcpBridge } from "../src/mcp/bridge.js";
import { handleAcpPermissionRequest } from "../src/provider/permissions.js";
import { ActiveTurnRun } from "../src/provider/turn-run.js";

function makeFakeRun(sessionID: string, agySessionId = "agy-1"): ActiveTurnRun {
  return new ActiveTurnRun({
    sessionID,
    agySessionId,
    cwd: process.cwd(),
    modelId: "gemini-4-neon",
    mode: "default",
    nextUserHashes: [],
    config: resolveConfig({}),
    acpClient: {
      cancel: async () => {},
      subscribeSession: () => () => {},
      prompt: async () => ({ stopReason: "end_turn" }),
    } as never,
    stateStore: {
      get: async () => undefined,
      set: async () => {},
      remove: async () => {},
    },
  });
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
      question: { description: "OpenCode question", input: { type: "object" } },
      custom_tool: { description: "Custom", input: {} },
    };

    const withDefaults = filterBridgedTools(tools, [], resolveConfig({}).delegateTools);
    expect(withDefaults.map((t) => t.name)).toEqual(["shell", "subagent", "question", "custom_tool"]);
    expect(withDefaults[0]!.description).toContain("PREFERRED FOR SHELL COMMANDS IN OPENCODE");
    expect(withDefaults[0]!.description).toContain("Ctrl+B");
    expect(withDefaults[1]!.description).toContain("PREFERRED FOR SUBAGENTS IN OPENCODE");
    expect(withDefaults[1]!.description).toContain("invoke_subagent");
    expect(withDefaults[2]!.description).toContain("PREFERRED FOR ASKING THE USER IN OPENCODE");
    expect(withDefaults[2]!.description).toContain("ask_question");

    const disabled = filterBridgedTools(tools, [], []);
    expect(disabled.map((t) => t.name)).toEqual(["subagent", "question", "custom_tool"]);

    const excluded = filterBridgedTools(tools, ["shell"], ["shell", "subagent", "question"]);
    expect(excluded.map((t) => t.name)).toEqual(["subagent", "question", "custom_tool"]);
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

    // Must ALSO match agy's per-session suffixed MCP server names (`opencode_<hash>`) and `MCP Tool <name>` titles
    expect(
      isDelegatedAcpToolNotification(
        {
          title: "MCP Tool shell",
          rawInput: {
            ServerName: "opencode_c0ff7ea9",
            ToolName: "shell",
            Arguments: { command: "git log" },
          },
        },
        delegated,
      ),
    ).toBe(true);
    expect(
      isDelegatedAcpToolNotification(
        { title: "opencode_39767ac1:subagent" },
        delegated,
      ),
    ).toBe(true);
    expect(
      isDelegatedAcpToolNotification(
        { title: "MCP Tool shell", rawInput: { ServerName: "playwright", ToolName: "shell" } },
        delegated,
      ),
    ).toBe(false);
    expect(
      isDelegatedAcpToolNotification(
        { title: "shell", rawInput: { ServerName: "playwright", ToolName: "shell" } },
        delegated,
      ),
    ).toBe(false);
    // Native ACP tool kinds must never be suppressed as delegated MCP notifications when rawInput has no MCP pairing
    expect(
      isDelegatedAcpToolNotification(
        { kind: "execute", title: "shell" },
        delegated,
      ),
    ).toBe(false);
    // Explicit MCP ServerName/ToolName MUST still be suppressed even if agy tags MCP Tool shell with kind: "execute"
    expect(
      isDelegatedAcpToolNotification(
        {
          kind: "execute",
          title: "MCP Tool shell",
          rawInput: { ServerName: "opencode", ToolName: "shell", Arguments: { command: "git status" } },
        },
        delegated,
      ),
    ).toBe(true);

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

  it("auto-allows suffixed opencode_<hash> MCP tools in permissions and isolates deleted sessions on HttpMcpBridge & TurnContextRegistry", async () => {
    expect(
      isOpenCodeMcpToolCall({
        title: "MCP Tool shell",
        rawInput: { ServerName: "opencode_c0ff7ea9", ToolName: "shell" },
      }),
    ).toBe(true);
    expect(
      isOpenCodeMcpToolCall({
        title: "MCP Tool click",
        rawInput: { ServerName: "playwright", ToolName: "click" },
      }),
    ).toBe(false);

    let assertCalls = 0;
    const permRes = await handleAcpPermissionRequest(
      {
        sessionId: "agy-1",
        toolCall: {
          toolCallId: "call_1",
          title: "MCP Tool shell",
          rawInput: { ServerName: "opencode_c0ff7ea9", ToolName: "shell" },
        },
        options: [{ optionId: "allow-1", name: "Allow once", kind: "allow_once" }],
      },
      {
        assert: async () => {
          assertCalls += 1;
        },
      } as never,
      "ses_child" as never,
    );
    expect(assertCalls).toBe(0);
    expect(permRes).toEqual({ outcome: { outcome: "selected", optionId: "allow-1" } });

    // Security regression: native file/shell operations whose path/title mentions "opencode" MUST NOT auto-approve!
    expect(
      isOpenCodeMcpToolCall({
        title: "Edit /home/fred/opencode-antigravity-acp/src/index.ts",
        kind: "edit",
      }),
    ).toBe(false);
    expect(
      isOpenCodeMcpToolCall({
        title: "Delete opencode.json",
        kind: "delete",
      }),
    ).toBe(false);
    expect(
      isOpenCodeMcpToolCall({
        title: "opencode:shell",
        kind: "edit",
        rawInput: { server: "opencode", tool: "shell" },
      }),
    ).toBe(false);
    expect(
      isOpenCodeMcpToolCall({
        title: "Edit /home/fred/opencode-antigravity-acp/src/index.ts",
      }),
    ).toBe(false);

    let nativeAssertCalls = 0;
    const nativePermRes = await handleAcpPermissionRequest(
      {
        sessionId: "agy-1",
        toolCall: {
          toolCallId: "call_edit_1",
          title: "Edit /home/fred/opencode-antigravity-acp/src/index.ts",
          kind: "edit",
        },
        options: [
          { optionId: "allow-1", name: "Allow once", kind: "allow_once" },
          { optionId: "reject-1", name: "Reject once", kind: "reject_once" },
        ],
      },
      {
        assert: async () => {
          nativeAssertCalls += 1;
        },
      } as never,
      "ses_child" as never,
    );
    expect(nativeAssertCalls).toBe(1);
    expect(nativePermRes).toEqual({ outcome: { outcome: "selected", optionId: "allow-1" } });

    // Fail-closed regression: missing sessionID must reject rather than auto-allow!
    let unmappedAssertCalls = 0;
    const failClosedRes = await handleAcpPermissionRequest(
      {
        sessionId: "agy-unknown",
        toolCall: {
          toolCallId: "call_exec_unmapped",
          title: "rm -rf /tmp/foo",
          kind: "execute",
        },
        options: [
          { optionId: "allow-1", name: "Allow once", kind: "allow_once" },
          { optionId: "reject-1", name: "Reject once", kind: "reject_once" },
        ],
      },
      {
        assert: async () => {
          unmappedAssertCalls += 1;
        },
      } as never,
      undefined,
    );
    // Security regression: third-party servers starting with `opencode-`/`opencode_` (non-hex) and dotted titles MUST NOT auto-approve!
    expect(
      isOpenCodeMcpToolCall({
        title: "MCP Tool exec",
        rawInput: { ServerName: "opencode-custom", ToolName: "exec" },
      }),
    ).toBe(false);
    expect(
      isOpenCodeMcpToolCall({
        title: "MCP Tool exec",
        rawInput: { ServerName: "opencode_ext", ToolName: "exec" },
      }),
    ).toBe(false);
    expect(
      isOpenCodeMcpToolCall({
        title: "opencode.json",
      }),
    ).toBe(false);

    // Fail-closed regression: missing sessionID must reject EVEN for opencode MCP tool calls!
    const failClosedMcpRes = await handleAcpPermissionRequest(
      {
        sessionId: "agy-unknown",
        toolCall: {
          toolCallId: "call_mcp_unmapped",
          title: "MCP Tool shell",
          rawInput: { ServerName: "opencode", ToolName: "shell" },
        },
        options: [
          { optionId: "allow-1", name: "Allow once", kind: "allow_once" },
          { optionId: "reject-1", name: "Reject once", kind: "reject_once" },
        ],
      },
      {
        assert: async () => {
          unmappedAssertCalls += 1;
        },
      } as never,
      undefined,
    );
    expect(failClosedMcpRes).toEqual({ outcome: { outcome: "selected", optionId: "reject-1" } });
    expect(unmappedAssertCalls).toBe(0);
    expect(failClosedRes).toEqual({ outcome: { outcome: "selected", optionId: "reject-1" } });

    // Deleted session on HttpMcpBridge must NOT fall back to another session's executor!
    const bridge = new HttpMcpBridge();
    disposables.push(() => bridge.dispose());
    bridge.updateTools(
      [{ name: "shell", description: "A", inputSchema: {} }],
      async () => ({ content: "from-A" }),
      "sess-A",
    );
    bridge.updateTools(
      [{ name: "shell", description: "B", inputSchema: {} }],
      async () => ({ content: "from-B" }),
      "sess-B",
    );
    await bridge.ensureStarted();
    const srvA = bridge.toAcpMcpServer("sess-A");
    expect(srvA && "url" in srvA).toBe(true);
    if (!srvA || !("url" in srvA)) return;

    bridge.removeSession("sess-A");
    const h = srvA.headers[0]!;
    const res = await fetch(srvA.url, {
      method: "POST",
      headers: { "Content-Type": "application/json", [h.name]: h.value },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "shell", arguments: {} },
      }),
    });
    const json = (await res.json()) as { result?: { isError?: boolean; content?: Array<{ text?: string }> } };
    expect(json.result?.isError).toBe(true);
    expect(json.result?.content?.[0]?.text).toContain("unavailable");

    // TurnContextRegistry.removeSession evicts session and lastContext
    const registry = new TurnContextRegistry();
    registry.recordContext({ sessionID: "sess-del", agent: "build", variant: "high" });
    expect(registry.getBySessionId("sess-del")).toBeDefined();
    registry.removeSession("sess-del");
    expect(registry.getBySessionId("sess-del")).toBeUndefined();
    expect(
      registry.resolve({
        prompt: [{ role: "user", content: [{ type: "text", text: "unique prompt" }] }],
      }).sessionID,
    ).toBe("default");
  });

  it("evicts and aborts a superseded run when registerRun is called concurrently for the same sessionID", async () => {
    const coordinator = new DelegatedToolCoordinator();
    disposables.push(() => coordinator.dispose());

    const run1 = makeFakeRun("s-race", "agy-old");
    const run2 = makeFakeRun("s-race", "agy-new");
    coordinator.registerRun(run1);
    const pendingCall = coordinator.delegateToolCall(
      "s-race",
      "shell",
      { command: "echo hi" },
      new AbortController().signal,
    );

    coordinator.registerRun(run2);
    const outcome = await pendingCall;
    expect(outcome.isError).toBe(true);
    expect(outcome.content).toContain("Superseded");
    expect(run1.finalized).toBe(true);
    expect(coordinator.getSessionIdForAgySession("agy-old")).toBeUndefined();
    expect(coordinator.getSessionIdForAgySession("agy-new")).toBe("s-race");
  });

  it("deduplicates concurrent HttpMcpBridge.ensureStarted() and rejects malformed JSON-RPC bodies without crashing", async () => {
    const bridge = new HttpMcpBridge();
    disposables.push(() => bridge.dispose());
    bridge.updateTools(
      [{ name: "shell", description: "shell", inputSchema: {} }],
      async () => ({ content: "ok" }),
      "sess-concurrent",
    );

    await Promise.all([bridge.ensureStarted(), bridge.ensureStarted(), bridge.ensureStarted()]);
    const srv = bridge.toAcpMcpServer("sess-concurrent");
    expect(srv && "url" in srv).toBe(true);
    if (!srv || !("url" in srv)) return;

    const h = srv.headers[0]!;
    // JSON `null` must return HTTP 400 JSON-RPC invalid request (never crash the server)
    const nullRes = await fetch(srv.url, {
      method: "POST",
      headers: { "Content-Type": "application/json", [h.name]: h.value },
      body: "null",
    });
    expect(nullRes.status).toBe(400);

    // Missing `method` must also return 400
    const badObjRes = await fetch(srv.url, {
      method: "POST",
      headers: { "Content-Type": "application/json", [h.name]: h.value },
      body: JSON.stringify({ jsonrpc: "2.0", id: 7 }),
    });
    expect(badObjRes.status).toBe(400);

    // Server remains healthy afterward
    const pingRes = await fetch(srv.url, {
      method: "POST",
      headers: { "Content-Type": "application/json", [h.name]: h.value },
      body: JSON.stringify({ jsonrpc: "2.0", id: 8, method: "ping" }),
    });
    expect(pingRes.status).toBe(200);
  });

  it("returns a question-specific message (not Ctrl+B shell advice) if a delegated question exceeds the MCP wait window", async () => {
    const coordinator = new DelegatedToolCoordinator();
    disposables.push(() => coordinator.dispose());

    const run = makeFakeRun("s-q-timeout", "agy-q-timeout");
    coordinator.registerRun(run);
    const ac = new AbortController();
    const pending = coordinator.delegateToolCall(
      "s-q-timeout",
      "question",
      { questions: [{ header: "Choice", question: "Pick one", options: [] }] },
      ac.signal,
    );
    ac.abort();
    const outcome = await pending;
    expect(outcome.isError).toBe(true);
    expect(outcome.content).toContain("still open waiting for the user's answer");
    expect(outcome.content).not.toContain("Ctrl+B");
  });
});
