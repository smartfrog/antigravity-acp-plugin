import { resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider";
import { AcpClientManager } from "../src/acp/client.js";
import { discoverModelsFromAgy } from "../src/acp/models.js";
import { resolveConfig } from "../src/config.js";
import { TempAttachmentStore } from "../src/context/serializer.js";
import { DelegatedToolCoordinator } from "../src/context/delegated-tools.js";
import { SteerCoordinator } from "../src/context/steer.js";
import { TURN_OPTIONS_KEY, TurnContextRegistry } from "../src/context/turn-metadata.js";
import type { SyncedSessionState } from "../src/context/sync.js";
import { filterBridgedTools, HttpMcpBridge } from "../src/mcp/bridge.js";
import {
  AntigravityLanguageModel,
  type SessionStateStore,
} from "../src/provider/language-model.js";
import { extractUsage } from "../src/provider/usage.js";
import { mapAcpToolToPermissionAction } from "../src/provider/permissions.js";

const FAKE_AGY = resolve(process.cwd(), "tests/fixtures/fake-agy.ts");
const TSX_BIN = resolve(process.cwd(), "node_modules/.bin/tsx");

function createMemoryStore(): SessionStateStore {
  const map = new Map<string, SyncedSessionState>();
  return {
    async get(id) {
      return map.get(id);
    },
    async set(id, state) {
      map.set(id, state);
    },
    async remove(id) {
      map.delete(id);
    },
  };
}

async function collectStream(stream: ReadableStream<LanguageModelV3StreamPart>) {
  const parts: LanguageModelV3StreamPart[] = [];
  const reader = stream.getReader();
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    parts.push(value);
  }
  return parts;
}

describe("ACP Integration (fake-agy stdio)", () => {
  const disposables: Array<() => Promise<void> | void> = [];

  afterEach(async () => {
    while (disposables.length > 0) {
      const fn = disposables.pop()!;
      await fn();
    }
  });

  function createTestClient(modelsFilter: "all" | "gemini" = "all") {
    const config = resolveConfig({
      command: TSX_BIN,
      args: [FAKE_AGY],
      models: modelsFilter,
      disableTelemetry: false,
      idleTimeout: 0,
    });
    // Override spawn args trick: AcpClientManager prepends "acp", so we pass fake-agy as command via node/tsx wrapper:
    // Actually `tsx acp fake-agy.ts` would try to run file `acp`. Instead, pass `node` with `--import tsx`?
    // Even simpler: use `npx tsx`? No, `tsx` treats first positional arg as script, so let's pass `--`?
    // Let's check: AcpClientManager spawns `command` with `["acp", ...args]`.
    // In `fake-agy`, we can run `command: "node"`, `args: [...]`? No, `acp` is first arg!
    // So in tests we pass a tiny wrapper or test with `bash -c 'exec tsx fake-agy.ts "$@"'`!
    const bashConfig = resolveConfig({
      command: "bash",
      args: ["-c", `"${TSX_BIN}" "${FAKE_AGY}"`, "--"],
      models: modelsFilter,
      disableTelemetry: false,
      idleTimeout: 0,
    });
    // Wait: `bash acp -c ...` would still see `acp` as arg 1.
    // Let's use `env`? No, `env` also sees `acp`.
    // Let's just use `config` where we test `AcpClientManager` with a real executable script in tests/fixtures/fake-agy-bin.sh!
    void config;
    void bashConfig;
    return createExecutableClient(modelsFilter);
  }

  function createExecutableClient(modelsFilter: "all" | "gemini" = "all") {
    const fakeBin = resolve(process.cwd(), "tests/fixtures/fake-agy-bin.mjs");
    const config = resolveConfig({
      command: fakeBin,
      args: [],
      models: modelsFilter,
      disableTelemetry: false,
      idleTimeout: 0,
    });
    const client = new AcpClientManager(config);
    disposables.push(() => client.dispose());
    return { client, config };
  }

  it("discovers all models and thinking variants from ACP", async () => {
    const { client, config } = createTestClient("all");
    const models = await discoverModelsFromAgy(client, process.cwd(), config);
    expect(models.map((m) => m.id)).toEqual(["gemini-4-neon", "claude-opus-5-5"]);
    expect(models[0]!.variants).toEqual(["low", "medium", "high", "xhigh"]);
    expect(models[1]!.variants).toEqual(["medium", "high"]);
  });

  it("filters to gemini-only models when models='gemini'", async () => {
    const { client, config } = createTestClient("gemini");
    const models = await discoverModelsFromAgy(client, process.cwd(), config);
    expect(models.map((m) => m.id)).toEqual(["gemini-4-neon"]);
  });

  it("streams reasoning, tool calls, text, and maintains context across mid-session switch & round-trip", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => tempStore.cleanup());

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({
        sessionID: "oc-sess-42",
        variant: "medium",
        cwd: process.cwd(),
      }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    // 1. Mid-session switch TO Antigravity (Turn 1 happened on another model!)
    const turn1Prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Secret token is BANANA-99" }] },
      { role: "assistant", content: [{ type: "text", text: "Understood, BANANA-99." }] },
      { role: "user", content: [{ type: "text", text: "Antigravity, repeat the token!" }] },
    ];

    const res1 = await model.doStream({ prompt: turn1Prompt });
    const parts1 = await collectStream(res1.stream);

    const reasoning1 = parts1
      .filter((p) => p.type === "reasoning-delta")
      .map((p) => p.delta)
      .join("");
    const text1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const toolCalls1 = parts1.filter((p) => p.type === "tool-call");
    const toolResults1 = parts1.filter((p) => p.type === "tool-result");
    const finish1 = parts1.find((p) => p.type === "finish");

    expect(reasoning1).toContain("Thinking about the request");
    expect(toolCalls1).toHaveLength(1);
    expect(toolResults1).toHaveLength(1);
    expect(toolCalls1[0]?.type === "tool-call" && toolCalls1[0].providerMetadata).toEqual({
      antigravity: { acpTool: true },
    });
    expect(toolResults1[0]?.type === "tool-result" && toolResults1[0].providerMetadata).toEqual({
      antigravity: { acpTool: true },
    });
    expect(finish1?.type === "finish" && finish1.usage.inputTokens.total).toBe(120);
    // Must contain full handoff of prior turn!
    expect(text1).toContain("<opencode_conversation_history>");
    expect(text1).toContain("BANANA-99");
    expect(text1).toContain("Antigravity, repeat the token!");

    // 2. Consecutive Antigravity turn → ZERO handoff re-injection!
    const turn2Prompt: LanguageModelV3Prompt = [
      ...turn1Prompt,
      { role: "assistant", content: [{ type: "text", text: text1 }] },
      { role: "user", content: [{ type: "text", text: "Consecutive follow-up" }] },
    ];
    const res2 = await model.doStream({ prompt: turn2Prompt });
    const parts2 = await collectStream(res2.stream);
    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");

    expect(text2).toContain("turns=2");
    expect(text2).not.toContain("<opencode_conversation_history>");
    expect(text2).not.toContain("<opencode_intervening_turns>");
    expect(text2).toContain("Consecutive follow-up");

    // 3. Round-trip: Another model ran a turn in between, then back to Antigravity!
    const turn3Prompt: LanguageModelV3Prompt = [
      ...turn2Prompt,
      { role: "assistant", content: [{ type: "text", text: text2 }] },
      { role: "user", content: [{ type: "text", text: "Other model: switch DB to SQLite" }] },
      { role: "assistant", content: [{ type: "text", text: "Other model: switched to SQLite" }] },
      { role: "user", content: [{ type: "text", text: "Antigravity, which DB are we using?" }] },
    ];
    const res3 = await model.doStream({ prompt: turn3Prompt });
    const parts3 = await collectStream(res3.stream);
    const text3 = parts3
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");

    expect(text3).toContain("turns=3"); // Same agy session resumed!
    expect(text3).toContain("<opencode_intervening_turns>");
    expect(text3).toContain("SQLite");
    expect(text3).not.toContain("BANANA-99"); // Not duplicated!
  });

  it("serves OpenCode tools over local HTTP MCP bridge with bearer auth and glob exclusions", async () => {
    const bridge = new HttpMcpBridge();
    disposables.push(() => bridge.dispose());

    const filtered = filterBridgedTools(
      {
        read: { description: "native read", input: {} },
        bash: { description: "native bash", input: {} },
        custom_search: { description: "Search docs", input: { type: "object" } },
        review_pr: { description: "Review PR", input: { type: "object" } },
      },
      ["review_*"],
    );
    expect(filtered.map((t) => t.name)).toEqual(["custom_search"]);

    bridge.updateTools(
      filtered,
      async (name, args) => ({
        content: `ran ${name} with ${JSON.stringify(args)}`,
      }),
      "test-mcp-sess",
    );
    await bridge.ensureStarted();

    const mcpServer = bridge.toAcpMcpServer("test-mcp-sess");
    expect(mcpServer && "type" in mcpServer && mcpServer.type).toBe("http");
    if (!mcpServer || !("type" in mcpServer) || mcpServer.type !== "http") return;

    // Unauthorized request must be rejected with 401
    const unauth = await fetch(mcpServer.url, { method: "POST", body: "{}" });
    expect(unauth.status).toBe(401);

    const authHeader = mcpServer.headers[0]!;
    const listRes = await fetch(mcpServer.url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        [authHeader.name]: authHeader.value,
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method: "tools/list" }),
    });
    const listJson = (await listRes.json()) as { result: { tools: Array<{ name: string }> } };
    expect(listJson.result.tools.map((t) => t.name)).toEqual(["custom_search"]);

    const callRes = await fetch(mcpServer.url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        [authHeader.name]: authHeader.value,
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 2,
        method: "tools/call",
        params: { name: "custom_search", arguments: { q: "acp" } },
      }),
    });
    const callJson = (await callRes.json()) as {
      result: { content: Array<{ text: string }> };
    };
    expect(callJson.result.content[0]!.text).toBe('ran custom_search with {"q":"acp"}');
  });

  it("maps ACP tool kinds to OpenCode permission actions", () => {
    expect(mapAcpToolToPermissionAction("execute", "bash")).toBe("shell");
    expect(mapAcpToolToPermissionAction("edit", "write_file")).toBe("edit");
    expect(mapAcpToolToPermissionAction("read", "read_file")).toBe("read");
    expect(mapAcpToolToPermissionAction("search", "grep")).toBe("grep");
    expect(mapAcpToolToPermissionAction("fetch", "http")).toBe("webfetch");
    expect(mapAcpToolToPermissionAction("other", "custom")).toBe("antigravity");
  });

  it("reports real context window from usage_update instead of cumulative multi-step PromptResponse.usage", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => tempStore.cleanup());

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      contextLimit: 1_048_576,
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({
        sessionID: "oc-sess-usage",
        variant: "xhigh",
        cwd: process.cwd(),
      }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "MULTI_STEP_USAGE" }] }],
    });
    const parts = await collectStream(res.stream);
    const finish = parts.find((p) => p.type === "finish");
    expect(finish?.type).toBe("finish");
    if (finish?.type !== "finish") return;

    const { total, noCache, cacheRead, cacheWrite } = finish.usage.inputTokens;
    expect(total).toBe(180_000);
    expect((noCache ?? 0) + (cacheRead ?? 0) + (cacheWrite ?? 0)).toBe(180_000);
    expect(noCache).toBeGreaterThan(0);
    expect(cacheRead).toBeGreaterThan(0);
    expect(finish.usage.outputTokens.total).toBe(49_684);
    expect(finish.usage.outputTokens.reasoning).toBe(37_638);
  });

  it("reconciles exclusive agy usage and multi-step overflow in extractUsage", () => {
    // 1. Live agy 2-step turn: exclusive inputTokens + cachedReadTokens summed across steps
    const twoStep = extractUsage(
      {
        inputTokens: 11_805,
        cachedReadTokens: 7_136,
        cachedWriteTokens: 0,
        outputTokens: 42,
        thoughtTokens: 0,
        totalTokens: 18_983,
      },
      { used: 9_762, size: 1_048_576 },
    );
    expect(twoStep.inputTokens.total).toBe(9_762);
    expect(
      (twoStep.inputTokens.noCache ?? 0) +
        (twoStep.inputTokens.cacheRead ?? 0) +
        (twoStep.inputTokens.cacheWrite ?? 0),
    ).toBe(9_762);
    expect(twoStep.inputTokens.noCache).toBeGreaterThan(0);
    expect(twoStep.inputTokens.cacheRead).toBeGreaterThan(0);

    // 2. Single-step cached agy turn: inputTokens excludes cachedReadTokens (must NOT clamp noCache to 0)
    const singleStep = extractUsage(
      {
        inputTokens: 2_500,
        cachedReadTokens: 350_000,
        cachedWriteTokens: 0,
        outputTokens: 500,
        thoughtTokens: 200,
        totalTokens: 353_000,
      },
      { used: 353_000, size: 1_048_576 },
    );
    expect(singleStep.inputTokens.total).toBe(352_500);
    expect(singleStep.inputTokens.noCache).toBe(2_500);
    expect(singleStep.inputTokens.cacheRead).toBe(350_000);

    // 3. Fallback without usage_update when cumulative inputTokens exceeds context window limit
    const overflowNoUpdate = extractUsage(
      {
        inputTokens: 200_000,
        cachedReadTokens: 9_685_056,
        cachedWriteTokens: 0,
        outputTokens: 49_684,
        thoughtTokens: 37_638,
        totalTokens: 9_934_740,
      },
      { size: 1_048_576 },
    );
    expect(overflowNoUpdate.inputTokens.total).toBeUndefined();
    expect(overflowNoUpdate.inputTokens.cacheRead).toBeUndefined();
    expect(overflowNoUpdate.outputTokens.total).toBe(49_684);

    // 4. usage_update alone when PromptResponse.usage is absent
    const updateOnly = extractUsage(undefined, { used: 42_000, size: 1_048_576 });
    expect(updateOnly.inputTokens.total).toBe(42_000);
    expect(updateOnly.inputTokens.noCache).toBe(42_000);
  });

  it("recovers cleanly if ensureStarted is called after dispose (e.g. cached model across plugin reload)", async () => {
    const { client, config } = createTestClient("all");
    await client.ensureStarted();
    expect(client.isRunning).toBe(true);

    await client.dispose();
    expect(client.isRunning).toBe(false);

    // Must transparently restart instead of throwing "AcpClientManager has been closed."
    const models = await discoverModelsFromAgy(client, process.cwd(), config);
    expect(models.length).toBeGreaterThan(0);
    expect(client.isRunning).toBe(true);
  });

  it("delivers large handoff (>250KB) via systemPromptAppend on session/new without bloating session/prompt", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => tempStore.cleanup());

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      contextLimit: 1_048_576,
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({
        sessionID: "oc-sess-large-handoff",
        variant: "xhigh",
        cwd: process.cwd(),
      }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => "BASE_SYSTEM_NOTE",
    });

    const bigPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "GOAL: CANARY_HEAD_001" }] },
      { role: "assistant", content: [{ type: "text", text: "A".repeat(130_000) }] },
      { role: "user", content: [{ type: "text", text: "STEP 2: CANARY_MID_002" }] },
      { role: "assistant", content: [{ type: "text", text: "B".repeat(130_000) }] },
      { role: "user", content: [{ type: "text", text: "Latest short request" }] },
    ];

    const res = await model.doStream({ prompt: bigPrompt });
    const parts = await collectStream(res.stream);
    const text = parts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");

    // User prompt block must stay tiny (ONLY "Latest short request", not the 260KB history!)
    expect(text).toContain("promptLen=20]");
    // Full 260KB+ handoff delivered intact through systemPromptAppend!
    expect(text).toContain("[SYS_APPEND_LEN=");
    expect(text).toContain("BASE_SYSTEM_NOTE");
    expect(text).toContain("CANARY_HEAD_001");
    expect(text).toContain("CANARY_MID_002");
  });

  it("soft-yields cleanly at tool boundary on steer (never killing in-flight tool) and resumes same agy session", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());

    const sessionID = "oc-sess-steer-boundary";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      getTurnMetadata: () => ({
        sessionID,
        variant: "high",
        cwd: process.cwd(),
      }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const turn1Prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "LONG_TOOL_LOOP" }] },
    ];
    const res1 = await model.doStream({ prompt: turn1Prompt });

    // Read stream incrementally so we inject the steer message WHILE `tc-slow-1` is in-flight!
    const parts1: LanguageModelV3StreamPart[] = [];
    const reader = res1.stream.getReader();
    let steered = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts1.push(value);
      if (!steered && value.type === "tool-call" && value.toolCallId === "tc-slow-1") {
        steered = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID,
            inboxID: "msg-steer-1",
            item: { type: "user", delivery: "steer" },
          },
        });
      }
    }

    expect(steered).toBe(true);
    const toolCalls1 = parts1.filter((p) => p.type === "tool-call");
    const toolResults1 = parts1.filter((p) => p.type === "tool-result");
    const text1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const finish1 = parts1.find((p) => p.type === "finish");

    // In-flight tool MUST complete cleanly (never killed!) and step 2 MUST NOT run!
    expect(toolCalls1.map((t) => t.toolCallId)).toEqual(["tc-slow-1"]);
    expect(toolResults1[0]?.type === "tool-result" && toolResults1[0].result).toBe("build succeeded");
    expect(text1).toContain("YIELDED_AT_BOUNDARY");
    expect(text1).not.toContain("CANCELLED_DURING_TOOL");
    expect(text1).not.toContain("COMPLETED_ALL_STEPS");
    expect(finish1?.type === "finish" && finish1.finishReason).toEqual({
      unified: "stop",
      raw: "steer_yield",
    });

    // Watermark must already be persisted before finish!
    const savedState = await stateStore.get(sessionID);
    expect(savedState?.agySessionId).toBeTruthy();

    // OpenCode delivers the steer item and starts Turn 2 immediately -> resume-clean on SAME agy session!
    steerCoordinator.handleEvent({
      type: "session.inbox.delivered",
      data: { sessionID, inboxID: "msg-steer-1" },
    });
    const turn2Prompt: LanguageModelV3Prompt = [
      ...turn1Prompt,
      { role: "assistant", content: [{ type: "text", text: text1 }] },
      { role: "user", content: [{ type: "text", text: "ALors ?" }] },
    ];
    const res2 = await model.doStream({ prompt: turn2Prompt });
    const parts2 = await collectStream(res2.stream);
    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");

    expect(text2).toContain(`session=${savedState!.agySessionId}`);
    expect(text2).toContain("turns=2");
    expect(text2).toContain("ALors ?");
    expect(text2).not.toContain("<opencode_conversation_history>");
  });

  it("does NOT yield for delivery='queue' items and lets multi-step loop finish naturally", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());

    const sessionID = "oc-sess-queue-only";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "LONG_TOOL_LOOP" }] }],
    });

    const parts: LanguageModelV3StreamPart[] = [];
    const reader = res.stream.getReader();
    let queued = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      if (!queued && value.type === "tool-call") {
        queued = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID,
            inboxID: "msg-queue-1",
            item: { type: "user", delivery: "queue" },
          },
        });
      }
    }

    const text = parts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const finish = parts.find((p) => p.type === "finish");
    expect(text).toContain("COMPLETED_ALL_STEPS");
    expect(finish?.type === "finish" && finish.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    });
  });

  it("soft-yields immediately when no tool is in flight and handles -32800 cancel errors cleanly", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());

    const sessionID = "oc-sess-thinking-cancel-err";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      getTurnMetadata: () => ({ sessionID, variant: "xhigh", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const turn1Prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "CANCEL_REJECT_ERROR" }] },
    ];
    const res1 = await model.doStream({ prompt: turn1Prompt });
    const parts1: LanguageModelV3StreamPart[] = [];
    const reader = res1.stream.getReader();
    let steered = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts1.push(value);
      if (!steered && value.type === "reasoning-delta") {
        steered = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID,
            inboxID: "msg-steer-thinking",
            item: { type: "user", delivery: "steer" },
          },
        });
      }
    }

    const finish1 = parts1.find((p) => p.type === "finish");
    const error1 = parts1.find((p) => p.type === "error");
    expect(error1).toBeUndefined();
    expect(finish1?.type === "finish" && finish1.finishReason).toEqual({
      unified: "stop",
      raw: "steer_yield",
    });

    // Follow-up turn immediately resumes the same agy session without concurrent prompt collision
    steerCoordinator.handleEvent({
      type: "session.inbox.delivered",
      data: { sessionID, inboxID: "msg-steer-thinking" },
    });
    const res2 = await model.doStream({
      prompt: [
        ...turn1Prompt,
        { role: "assistant", content: [{ type: "text", text: "" }] },
        { role: "user", content: [{ type: "text", text: "Follow-up after cancel error" }] },
      ],
    });
    const parts2 = await collectStream(res2.stream);
    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(text2).toContain("turns=2");
    expect(text2).toContain("Follow-up after cancel error");
  });

  it("honors optional steerToolGraceMs to cancel a slow tool after the grace period", async () => {
    const fakeBin = resolve(process.cwd(), "tests/fixtures/fake-agy-bin.mjs");
    const config = resolveConfig({
      command: fakeBin,
      args: [],
      disableTelemetry: false,
      idleTimeout: 0,
      steer: true,
      steerToolGraceMs: 40,
    });
    const client = new AcpClientManager(config);
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    disposables.push(() => client.dispose());
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());

    const sessionID = "oc-sess-grace";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "LONG_TOOL_LOOP" }] }],
    });
    const parts: LanguageModelV3StreamPart[] = [];
    const reader = res.stream.getReader();
    let steered = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      if (!steered && value.type === "tool-call" && value.toolCallId === "tc-slow-1") {
        steered = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID,
            inboxID: "msg-grace-1",
            item: { type: "user", delivery: "steer" },
          },
        });
      }
    }

    const text = parts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const finish = parts.find((p) => p.type === "finish");
    expect(text).toContain("CANCELLED_DURING_TOOL");
    expect(finish?.type === "finish" && finish.finishReason).toEqual({
      unified: "stop",
      raw: "steer_yield",
    });
  });

  it("serializes overlapping prompt calls per agy sessionId so rapid cancel+resume never collides", async () => {
    const { client } = createTestClient("all");
    const created = await client.newSession({ cwd: process.cwd() });
    const sid = created.sessionId;

    const ac1 = new AbortController();
    const p1 = client.prompt(sid, [{ type: "text", text: "LONG_THINKING" }], ac1.signal);

    // Give p1 a moment to start in fake-agy, then abort p1 and IMMEDIATELY enqueue p2
    await new Promise((r) => setTimeout(r, 40));
    ac1.abort();
    const p2 = client.prompt(sid, [{ type: "text", text: "After abort" }]);

    const [r1, r2] = await Promise.all([p1, p2]);
    expect(r1.stopReason).toBe("cancelled");
    expect(r2.stopReason).toBe("end_turn");
  });

  it("delegates opencode:shell to OpenCode (providerExecuted: false), supports Ctrl+B backgrounding, and resumes seamlessly", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());
    disposables.push(() => mcpBridge.dispose());

    const sessionID = "oc-sess-ctrl-b";
    mcpBridge.updateTools(
      [{ name: "shell", description: "OpenCode shell", inputSchema: { type: "object" } }],
      async (toolName, args, signal) =>
        delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal),
      sessionID,
    );
    await mcpBridge.ensureStarted();

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      delegatedBatchMs: 0,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async (sid) => {
        const srv = mcpBridge.toAcpMcpServer(sid);
        return srv ? [srv] : [];
      },
      getSystemPromptAppend: () => undefined,
    });

    // Hop 1: agy calls MCP `shell` -> plugin suppresses duplicate ACP notif and yields a client-executed tool-call
    const hop1Prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "DELEGATE_MCP_SHELL" }] },
    ];
    const res1 = await model.doStream({ prompt: hop1Prompt });
    const parts1 = await collectStream(res1.stream);

    const toolCalls1 = parts1.filter((p) => p.type === "tool-call");
    const finish1 = parts1.find((p) => p.type === "finish");
    // Only ONE tool-call emitted (duplicate agy-mcp-dup-1 suppressed!) and providerExecuted === false!
    expect(toolCalls1).toHaveLength(1);
    expect(toolCalls1[0]!.toolName).toBe("shell");
    expect(toolCalls1[0]!.providerExecuted).toBe(false);
    expect(JSON.parse(toolCalls1[0]!.input)).toEqual({
      command: "curl -O https://example.com/model.fitq",
    });
    expect(finish1?.type === "finish" && finish1.finishReason).toEqual({
      unified: "tool-calls",
      raw: "delegated_tool",
    });

    const delegatedCallId = toolCalls1[0]!.toolCallId;

    // Hop 2: OpenCode runs `shell`, user hits Ctrl+B -> OpenCode sends role="tool" + synthetic background notice
    const hop2Prompt: LanguageModelV3Prompt = [
      ...hop1Prompt,
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: delegatedCallId,
            toolName: "shell",
            input: { command: "curl -O https://example.com/model.fitq" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: delegatedCallId,
            toolName: "shell",
            output: {
              type: "text",
              value: "Command moved to the background (shell ID: sh_fitq_42).",
            },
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
    const res2 = await model.doStream({ prompt: hop2Prompt });
    const parts2 = await collectStream(res2.stream);

    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const finish2 = parts2.find((p) => p.type === "finish");

    expect(text2).toContain("turns=1");
    expect(text2).toContain("MCP_RESULT:");
    expect(text2).toContain("sh_fitq_42");
    expect(text2).toContain("User requested that active blocking work be moved to the background.");
    expect(finish2?.type === "finish" && finish2.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    });

    // Turn 2: User immediately chats while sh_fitq_42 runs in OpenCode background -> clean resume on same agy session!
    const turn2Prompt: LanguageModelV3Prompt = [
      ...hop2Prompt,
      { role: "assistant", content: [{ type: "text", text: text2 }] },
      { role: "user", content: [{ type: "text", text: "List models in /mnt" }] },
    ];
    const res3 = await model.doStream({ prompt: turn2Prompt });
    const parts3 = await collectStream(res3.stream);
    const text3 = parts3
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");

    expect(text3).toContain("turns=2");
    expect(text3).toContain("List models in /mnt");
    expect(text3).not.toContain("<opencode_intervening_turns>");
  });

  it("cleans up an orphaned suspended delegated turn if OpenCode starts a fresh prompt instead of returning tool-result", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());
    disposables.push(() => mcpBridge.dispose());

    const sessionID = "oc-sess-orphan-del";
    mcpBridge.updateTools(
      [{ name: "shell", description: "OpenCode shell", inputSchema: { type: "object" } }],
      async (toolName, args, signal) =>
        delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal),
      sessionID,
    );
    await mcpBridge.ensureStarted();

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      delegatedBatchMs: 0,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async (sid) => {
        const srv = mcpBridge.toAcpMcpServer(sid);
        return srv ? [srv] : [];
      },
      getSystemPromptAppend: () => undefined,
    });

    const res1 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "DELEGATE_MCP_SHELL" }] }],
    });
    const parts1 = await collectStream(res1.stream);
    expect(parts1.some((p) => p.type === "tool-call" && p.providerExecuted === false)).toBe(true);
    expect(delegatedCoordinator.hasActiveRun(sessionID)).toBe(true);

    // User hit Esc and sent an unrelated prompt without returning the tool-result
    const res2 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Actually, never mind." }] }],
    });
    const parts2 = await collectStream(res2.stream);
    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(text2).toContain("Actually, never mind.");
    expect(delegatedCoordinator.hasActiveRun(sessionID)).toBe(false);
  });

  it("does NOT kill an agy backgrounded run_command on synthetic or default steer (avoiding agy kill_background_tasks=true)", async () => {
    const fakeBin = resolve(process.cwd(), "tests/fixtures/fake-agy-bin.mjs");
    const config = resolveConfig({
      command: fakeBin,
      args: [],
      models: "all",
      idleTimeout: 0,
      disableTelemetry: false,
      steer: true,
      // Even with a short user grace timeout configured, synthetic reminders must NEVER cancel a running tool.
      steerToolGraceMs: 50,
    });
    const client = new AcpClientManager(config);
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    disposables.push(() => client.dispose());
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());

    const sessionID = "oc-sess-bg-run-cmd";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      getTurnMetadata: () => ({ sessionID, variant: "xhigh", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "BACKGROUND_RUN_COMMAND" }] }],
    });

    const parts: LanguageModelV3StreamPart[] = [];
    const reader = res.stream.getReader();
    let steered = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      // Synthetic periodic check (like orchestrator-loop) arrives after agy emitted text while
      // tc-bg-download is still running as an agy background task.
      if (!steered && value.type === "text-delta") {
        steered = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID,
            inboxID: "msg-orch-loop-1",
            item: { type: "synthetic", delivery: "steer" },
          },
        });
      }
    }

    expect(steered).toBe(true);
    // The backgrounded tool must have been allowed to complete without being killed mid-flight!
    const completedResult = parts.find(
      (p) => p.type === "tool-result" && p.toolCallId === "tc-bg-download",
    );
    expect(completedResult?.type === "tool-result" && completedResult.result).toContain(
      "Download finished",
    );
  });

  it("injects a one-time <opencode_runtime_update> on session/resume when systemPromptAppend changes", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => tempStore.cleanup());

    const sessionID = "oc-sess-resume-prompt-update";
    let currentPromptAppend = "Legacy prompt: use built-in run_command.";

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => currentPromptAppend,
    });

    // Turn 1: fresh session receives legacy prompt via session/new systemPrompt.append
    const p1: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Turn one" }] },
    ];
    const r1 = await model.doStream({ prompt: p1 });
    const parts1 = await collectStream(r1.stream);
    const t1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t1).toContain("turns=1");
    expect(t1).not.toContain("<opencode_runtime_update>");

    // Simulate plugin upgrade / plan->build transition changing baseSystemPromptAppend
    currentPromptAppend = "Updated prompt: ALWAYS use opencode shell via call_mcp_tool.";

    // Turn 2: resumed session sees one-time <opencode_runtime_update>
    const p2: LanguageModelV3Prompt = [
      ...p1,
      { role: "assistant", content: [{ type: "text", text: t1 }] },
      { role: "user", content: [{ type: "text", text: "Turn two" }] },
    ];
    const r2 = await model.doStream({ prompt: p2 });
    const parts2 = await collectStream(r2.stream);
    const t2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t2).toContain("turns=2");
    expect(t2).toContain("<opencode_runtime_update>");
    expect(t2).toContain("ALWAYS use opencode shell via call_mcp_tool.");

    // Turn 3: same systemPromptAppend -> no repeated runtime update!
    const p3: LanguageModelV3Prompt = [
      ...p2,
      { role: "assistant", content: [{ type: "text", text: t2 }] },
      { role: "user", content: [{ type: "text", text: "Turn three" }] },
    ];
    const r3 = await model.doStream({ prompt: p3 });
    const parts3 = await collectStream(r3.stream);
    const t3 = parts3
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t3).toContain("turns=3");
    expect(t3).not.toContain("<opencode_runtime_update>");
  });

  it("forwards OpenCode system prompts end-to-end when forwardSystemPrompt=true and updates once on agent change", async () => {
    const fakeBin = resolve(process.cwd(), "tests/fixtures/fake-agy-bin.mjs");
    const config = resolveConfig({
      command: fakeBin,
      args: [],
      disableTelemetry: false,
      idleTimeout: 0,
      forwardSystemPrompt: true,
    });
    const client = new AcpClientManager(config);
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => client.dispose());
    disposables.push(() => tempStore.cleanup());

    const sessionID = "oc-sess-forward-sys";
    const acpToolNote = "ACP_TOOL_NOTE: Prefer opencode:shell via call_mcp_tool.";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => acpToolNote,
    });

    // Turn 1: fresh session forwards <opencode_system_prompt> BEFORE the plugin's ACP tool note
    const p1: LanguageModelV3Prompt = [
      { role: "system", content: "You are the ego agent." },
      { role: "user", content: [{ type: "text", text: "Hello ego" }] },
    ];
    const r1 = await model.doStream({ prompt: p1 });
    const parts1 = await collectStream(r1.stream);
    const t1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t1).toContain("turns=1");
    expect(t1).toContain("<opencode_system_prompt>\nYou are the ego agent.\n</opencode_system_prompt>");
    expect(t1).toContain(acpToolNote);
    expect(t1.indexOf("<opencode_system_prompt>")).toBeLessThan(t1.indexOf(acpToolNote));

    // Turn 2: unchanged system prompt -> clean resume, no <opencode_runtime_update>
    const p2: LanguageModelV3Prompt = [
      ...p1,
      { role: "assistant", content: [{ type: "text", text: t1 }] },
      { role: "user", content: [{ type: "text", text: "Second turn" }] },
    ];
    const r2 = await model.doStream({ prompt: p2 });
    const parts2 = await collectStream(r2.stream);
    const t2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t2).toContain("turns=2");
    expect(t2).not.toContain("<opencode_runtime_update>");

    // Turn 3: agent switch changes OpenCode system prompt -> one-time <opencode_runtime_update>
    const p3: LanguageModelV3Prompt = [
      { role: "system", content: "You are the reviewer agent." },
      ...p2.slice(1),
      { role: "assistant", content: [{ type: "text", text: t2 }] },
      { role: "user", content: [{ type: "text", text: "Review this" }] },
    ];
    const r3 = await model.doStream({ prompt: p3 });
    const parts3 = await collectStream(r3.stream);
    const t3 = parts3
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t3).toContain("turns=3");
    expect(t3).toContain("<opencode_runtime_update>");
    expect(t3).toContain("<opencode_system_prompt>\nYou are the reviewer agent.\n</opencode_system_prompt>");
    expect(t3.indexOf("<opencode_system_prompt>")).toBeLessThan(t3.indexOf(acpToolNote));
  });

  it("isolates concurrent parent + subagent sessions (tqLLM + memory-manager regression) so steering still yields parent", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    const delegatedCoordinator = new DelegatedToolCoordinator();
    const turnRegistry = new TurnContextRegistry();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());
    disposables.push(() => delegatedCoordinator.dispose());

    const parentSid = "ses_parent_tqllm";
    const subSid = "ses_sub_memory_manager";

    const parentPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "LONG_TOOL_LOOP" }] },
    ];
    const subPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Update memory task ds41-perf-profiling" }] },
    ];

    // Simulate OpenCode's `session.hook("context")` firing in quick succession for both sessions
    turnRegistry.recordContext({ sessionID: parentSid, agent: "build", variant: "xhigh" });
    turnRegistry.recordContext({
      sessionID: subSid,
      agent: "memory-manager",
      variant: "xhigh",
    });

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      delegatedCoordinator,
      getTurnMetadata: (callOptions) => {
        const delegatedHint = delegatedCoordinator.findSessionByAwaitingToolResults(
          callOptions.prompt,
        );
        const resolved = turnRegistry.resolve(callOptions, delegatedHint);
        return {
          sessionID: resolved.sessionID,
          agent: resolved.agent,
          variant: resolved.variant,
          cwd: process.cwd(),
        };
      },
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    // Launch BOTH parent and subagent concurrently, with OpenCode-style nested providerOptions
    // (and even without direct `providerOptions.antigravity.sessionID`)
    const [parentRes, subRes] = await Promise.all([
      model.doStream({
        prompt: parentPrompt,
        providerOptions: {
          "aisdk:opencode-antigravity-acp": {
            [TURN_OPTIONS_KEY]: { sessionID: parentSid, agent: "build", thoughtLevel: "xhigh" },
          },
        },
      }),
      model.doStream({
        prompt: subPrompt,
        providerOptions: {
          "aisdk:opencode-antigravity-acp": {
            [TURN_OPTIONS_KEY]: {
              sessionID: subSid,
              agent: "memory-manager",
              thoughtLevel: "xhigh",
            },
          },
        },
      }),
    ]);

    const subPromise = collectStream(subRes.stream);

    // Enqueue a user steer message on parent while subagent is running in parallel
    const parentParts: LanguageModelV3StreamPart[] = [];
    const reader = parentRes.stream.getReader();
    let steered = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parentParts.push(value);
      if (!steered && value.type === "tool-call" && value.toolCallId === "tc-slow-1") {
        steered = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID: parentSid,
            inboxID: "msg-user-steer-parent",
            item: { type: "user", delivery: "steer" },
          },
        });
      }
    }

    const subParts = await subPromise;
    const parentFinish = parentParts.find((p) => p.type === "finish");
    const subFinish = subParts.find((p) => p.type === "finish");

    // Parent must have yielded cleanly on steer (never clobbered by subagent's turn registration!)
    expect(steered).toBe(true);
    expect(parentFinish?.type === "finish" && parentFinish.finishReason).toEqual({
      unified: "stop",
      raw: "steer_yield",
    });

    // Subagent must have completed cleanly on its OWN distinct agySessionId!
    expect(subFinish?.type === "finish" && subFinish.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    });

    const parentState = await stateStore.get(parentSid);
    const subState = await stateStore.get(subSid);
    expect(parentState?.agySessionId).toBeTruthy();
    expect(subState?.agySessionId).toBeTruthy();
    expect(parentState!.agySessionId).not.toBe(subState!.agySessionId);
  });

  it("closes an attached ReadableStream cleanly with error when delegatedCoordinator.dispose() runs mid-stream (plugin reload regression)", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());

    const sessionID = "oc-sess-dispose-midstream";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "LONG_THINKING" }] }],
    });

    const parts: LanguageModelV3StreamPart[] = [];
    const reader = res.stream.getReader();
    let disposedMidStream = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      if (!disposedMidStream && value.type === "reasoning-delta") {
        disposedMidStream = true;
        // Simulate OpenCode plugin reload shutdown order: delegatedCoordinator.dispose() BEFORE acpClient.dispose()
        void delegatedCoordinator.dispose().then(() => client.dispose());
      }
    }

    expect(disposedMidStream).toBe(true);
    // Stream MUST have closed reasoning cleanly, emitted an error, and terminated (never hung forever!)
    expect(parts.some((p) => p.type === "reasoning-end")).toBe(true);
    const errPart = parts.find((p) => p.type === "error");
    expect(errPart).toBeDefined();
  });

  it("suppresses suffixed opencode_<hash> MCP duplicates and keeps tool-call/tool-result paired within each hop (child subagent regression)", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());
    disposables.push(() => mcpBridge.dispose());

    const sessionID = "oc-child-subagent-suffixed";
    mcpBridge.updateTools(
      [{ name: "shell", description: "OpenCode shell", inputSchema: { type: "object" } }],
      async (toolName, args, signal) =>
        delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal),
      sessionID,
    );
    await mcpBridge.ensureStarted();

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      delegatedBatchMs: 0,
      getTurnMetadata: () => ({ sessionID, variant: "xhigh", cwd: process.cwd() }),
      getMcpServers: async (sid) => {
        const srv = mcpBridge.toAcpMcpServer(sid);
        return srv ? [srv] : [];
      },
      getSystemPromptAppend: () => undefined,
    });

    const assertEveryToolResultHasPriorCallInSameHop = (hopParts: LanguageModelV3StreamPart[]) => {
      const seenCalls = new Set<string>();
      for (const p of hopParts) {
        if (p.type === "tool-call") {
          seenCalls.add(p.toolCallId);
        } else if (p.type === "tool-result") {
          expect(seenCalls.has(p.toolCallId)).toBe(true);
        }
      }
      // Every providerExecuted tool-call in this hop must also be closed with a tool-result
      const providerCalls = hopParts.filter(
        (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
          p.type === "tool-call" && Boolean(p.providerExecuted),
      );
      const resultIds = new Set(
        hopParts
          .filter(
            (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-result" }> =>
              p.type === "tool-result",
          )
          .map((p) => p.toolCallId),
      );
      for (const pc of providerCalls) {
        expect(resultIds.has(pc.toolCallId)).toBe(true);
      }
    };

    const hop1Prompt: LanguageModelV3Prompt = [
      {
        role: "user",
        content: [{ type: "text", text: "DELEGATE_MCP_SHELL_SUFFIXED_AND_PARALLEL" }],
      },
    ];
    const res1 = await model.doStream({ prompt: hop1Prompt });
    const parts1 = await collectStream(res1.stream);
    assertEveryToolResultHasPriorCallInSameHop(parts1);

    // Duplicate `agy-mcp-dup-1` (`ServerName: "opencode_c0ff7ea9"`, `title: "MCP Tool shell"`) MUST be suppressed
    expect(parts1.some((p) => "toolCallId" in p && p.toolCallId === "agy-mcp-dup-1")).toBe(false);
    const delegatedCall = parts1.find(
      (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
        p.type === "tool-call" && p.providerExecuted === false,
    );
    expect(delegatedCall).toBeDefined();

    // Hop 2: return delegated shell result -> parallel tool completes cleanly with paired call+result in Hop 2
    const hop2Prompt: LanguageModelV3Prompt = [
      ...hop1Prompt,
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: delegatedCall!.toolCallId,
            toolName: "shell",
            input: { command: "curl -O https://example.com/model.fitq" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: delegatedCall!.toolCallId,
            toolName: "shell",
            output: { type: "text", value: "git log output ok" },
          },
        ],
      },
    ];
    const res2 = await model.doStream({ prompt: hop2Prompt });
    const parts2 = await collectStream(res2.stream);
    assertEveryToolResultHasPriorCallInSameHop(parts2);

    // Duplicate `agy-mcp-dup-1` stays suppressed in Hop 2 as well, while parallel read completed cleanly
    expect(parts2.some((p) => "toolCallId" in p && p.toolCallId === "agy-mcp-dup-1")).toBe(false);
    expect(
      parts2.some(
        (p) =>
          p.type === "tool-result" &&
          p.toolCallId === "agy-parallel-read-1" &&
          String(p.result).includes("file contents ok"),
      ),
    ).toBe(true);
  });

  it("resets ACP mode from plan back to default when leaving Plan mode and keeps permission lifecycle active across delegated hops", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());
    disposables.push(() => mcpBridge.dispose());

    const sessionID = "oc-plan-to-build-and-perms";
    let currentAgent = "plan";

    mcpBridge.updateTools(
      [{ name: "shell", description: "OpenCode shell", inputSchema: { type: "object" } }],
      async (toolName, args, signal) =>
        delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal),
      sessionID,
    );
    await mcpBridge.ensureStarted();

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      delegatedBatchMs: 0,
      getTurnMetadata: () => ({ sessionID, agent: currentAgent, variant: "high", cwd: process.cwd() }),
      getMcpServers: async (sid) => {
        const srv = mcpBridge.toAcpMcpServer(sid);
        return srv ? [srv] : [];
      },
      getSystemPromptAppend: () => undefined,
    });

    // Turn 1 in Plan mode -> mode=plan
    const p1: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Plan this feature" }] },
    ];
    const parts1 = await collectStream((await model.doStream({ prompt: p1 })).stream);
    const t1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t1).toContain("mode=plan");
    const savedAfterTurn1 = await stateStore.get(sessionID);
    expect(savedAfterTurn1?.agySessionId).toBeTruthy();
    expect(delegatedCoordinator.getSessionIdForAgySession(savedAfterTurn1!.agySessionId)).toBeUndefined();

    // Turn 2 switches back to Build mode -> mode MUST reset to default!
    currentAgent = "build";
    const p2: LanguageModelV3Prompt = [
      ...p1,
      { role: "assistant", content: [{ type: "text", text: t1 }] },
      { role: "user", content: [{ type: "text", text: "DELEGATE_MCP_SHELL" }] },
    ];
    const parts2Hop1 = await collectStream((await model.doStream({ prompt: p2 })).stream);
    const delegatedCall = parts2Hop1.find(
      (p): p is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
        p.type === "tool-call" && p.providerExecuted === false,
    );
    expect(delegatedCall).toBeDefined();
    // Permission routing (agySessionId -> sessionID) MUST stay registered while agy is suspended between Hop 1 and Hop 2!
    expect(delegatedCoordinator.getSessionIdForAgySession(savedAfterTurn1!.agySessionId)).toBe(sessionID);

    const p2Hop2: LanguageModelV3Prompt = [
      ...p2,
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: delegatedCall!.toolCallId,
            toolName: "shell",
            input: { command: "curl -O https://example.com/model.fitq" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: delegatedCall!.toolCallId,
            toolName: "shell",
            output: { type: "text", value: "ok" },
          },
        ],
      },
    ];
    await collectStream((await model.doStream({ prompt: p2Hop2 })).stream);
    // Cleaned up once the full ACP run finishes
    expect(delegatedCoordinator.getSessionIdForAgySession(savedAfterTurn1!.agySessionId)).toBeUndefined();

    // Turn 3 confirms the resumed session now runs in mode=default
    const saved = await stateStore.get(sessionID);
    expect(saved?.lastMode).toBe("default");
    const p3: LanguageModelV3Prompt = [
      ...p2Hop2,
      { role: "assistant", content: [{ type: "text", text: "done" }] },
      { role: "user", content: [{ type: "text", text: "Check mode" }] },
    ];
    const parts3 = await collectStream((await model.doStream({ prompt: p3 })).stream);
    const t3 = parts3
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t3).toContain("mode=default");
    expect(t3).toContain("turns=3");
  });

  it("keeps Turn 3 serialized behind Turn 1 when queued middle Turn 2 is aborted (sessionPromptChains regression)", async () => {
    const { client } = createTestClient("all");
    const created = await client.newSession({ cwd: process.cwd() });
    const sid = created.sessionId;

    const ac2 = new AbortController();
    // Turn 1 occupies the session for ~150ms (LONG_TOOL_LOOP runs two steps if not cancelled; LONG_THINKING runs until cancelled)
    const ac1 = new AbortController();
    const p1 = client.prompt(sid, [{ type: "text", text: "LONG_THINKING" }], ac1.signal);
    const p2 = client.prompt(sid, [{ type: "text", text: "Queued middle turn" }], ac2.signal);
    const p3 = client.prompt(sid, [{ type: "text", text: "Third turn after aborted middle" }]);

    // Abort middle Turn 2 while Turn 1 is still active; Turn 3 MUST still wait for Turn 1 to finish!
    await new Promise((r) => setTimeout(r, 30));
    ac2.abort();
    await expect(p2).rejects.toThrow(/aborted/i);

    // Wait a moment before cancelling Turn 1 — if Turn 3 had bypassed Turn 1, fake-agy would reject it with Concurrent session/prompt!
    await new Promise((r) => setTimeout(r, 40));
    ac1.abort();

    const [r1, r3] = await Promise.all([p1, p3]);
    expect(r1.stopReason).toBe("cancelled");
    expect(r3.stopReason).toBe("end_turn");
  });

  it("produces zero unhandled rejections if reader.cancel() races with slow stateStore.set() during finalizeRun", async () => {
    const { client, config } = createTestClient("all");
    const tempStore = new TempAttachmentStore();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());

    let releaseSet!: () => void;
    let setStarted!: () => void;
    const setStartedPromise = new Promise<void>((r) => {
      setStarted = r;
    });
    const slowStore: SessionStateStore = {
      async get() {
        return undefined;
      },
      async set() {
        setStarted();
        await new Promise<void>((r) => {
          releaseSet = r;
        });
      },
      async remove() {},
    };

    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => unhandled.push(reason);
    process.on("unhandledRejection", onUnhandled);
    disposables.push(() => {
      process.off("unhandledRejection", onUnhandled);
    });

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore: slowStore,
      tempStore,
      delegatedCoordinator,
      getTurnMetadata: () => ({ sessionID: "oc-cancel-race", variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Quick reply" }] }],
    });
    const reader = res.stream.getReader();

    // Wait until finalizeRun is paused inside slowStore.set()
    await setStartedPromise;
    await reader.cancel();
    releaseSet();

    // Let microtasks flush and verify zero unhandled rejections
    await new Promise((r) => setTimeout(r, 40));
    expect(unhandled).toEqual([]);
  });

  it("cancels queued delegated tool calls instead of yielding them if Soft-Yield triggers during delegatedBatchMs", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());
    disposables.push(() => delegatedCoordinator.dispose());
    disposables.push(() => mcpBridge.dispose());

    const sessionID = "oc-steer-vs-batch";
    mcpBridge.updateTools(
      [{ name: "shell", description: "OpenCode shell", inputSchema: { type: "object" } }],
      async (toolName, args, signal) => {
        // Trigger steer right after the delegated call is queued, while delegatedBatchMs (120ms) is pending!
        const p = delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal);
        setTimeout(() => {
          steerCoordinator.handleEvent({
            type: "session.inbox.enqueued",
            data: {
              sessionID,
              inboxID: "u-steer-during-batch",
              item: { type: "user", delivery: "steer" },
            },
          });
        }, 15);
        return p;
      },
      sessionID,
    );
    await mcpBridge.ensureStarted();

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      delegatedCoordinator,
      delegatedBatchMs: 120,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async (sid) => {
        const srv = mcpBridge.toAcpMcpServer(sid);
        return srv ? [srv] : [];
      },
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "DELEGATE_MCP_SHELL" }] }],
    });
    const parts = await collectStream(res.stream);
    const finish = parts.find((p) => p.type === "finish");

    // Must have yielded for steering — NOT emitted a delegated client-executed tool-call!
    expect(parts.some((p) => p.type === "tool-call" && p.providerExecuted === false)).toBe(false);
    expect(finish?.type === "finish" && finish.finishReason).toEqual({
      unified: "stop",
      raw: "steer_yield",
    });
  });

  it("isolates auxiliary turns (compaction/generate) from primary session state and active runs", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());

    const primarySid = "ses-primary";
    let mcpCalls = 0;

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      getTurnMetadata: (callOptions) => {
        const isAux = Boolean(
          (callOptions.providerOptions?.antigravity as Record<string, unknown> | undefined)?.auxiliary,
        );
        return {
          sessionID: primarySid,
          agent: "build",
          variant: "high",
          auxiliary: isAux,
          cwd: process.cwd(),
        };
      },
      getMcpServers: async () => {
        mcpCalls += 1;
        return [];
      },
      getSystemPromptAppend: () => "PRIMARY_ACP_NOTE",
    });

    // Primary turn 1 establishes stateStore watermark
    const primaryRes1 = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "Primary turn 1" }] }],
    });
    await collectStream(primaryRes1.stream);
    const savedBefore = await stateStore.get(primarySid);
    expect(savedBefore?.agySessionId).toBeTruthy();
    expect(mcpCalls).toBe(1);

    // Auxiliary turn (e.g. compaction/generate) runs on same sessionID -> isolated ephemeral session,
    // no MCP server lookup, receives OpenCode system prompt even with forwardSystemPrompt=false,
    // and leaves primary stateStore untouched!
    const auxRes = await model.doStream({
      prompt: [
        { role: "system", content: "Summarize this conversation concisely." },
        { role: "user", content: [{ type: "text", text: "Compact now" }] },
      ],
      providerOptions: { antigravity: { auxiliary: true } },
    });
    const auxParts = await collectStream(auxRes.stream);
    const auxText = auxParts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(auxText).toContain("Summarize this conversation concisely.");
    expect(auxText).not.toContain("PRIMARY_ACP_NOTE");
    expect(mcpCalls).toBe(1);

    const savedAfter = await stateStore.get(primarySid);
    expect(savedAfter).toEqual(savedBefore);
  });

  it("preserves newline boundaries in lastAssistantSignature across multi-block tool turns (no false self-delta)", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => tempStore.cleanup());

    const sessionID = "oc-multi-block-sig";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    // Turn 1 emits short text ("Let me check.") -> tool call -> text ("Found the bug and fixed it.")
    const p1: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "MULTI_BLOCK_TEXT" }] },
    ];
    await collectStream((await model.doStream({ prompt: p1 })).stream);

    const saved = await stateStore.get(sessionID);
    expect(saved?.lastAssistantSignature).toBe("Let me check. Found the bug and fixed it.");

    // Turn 2 replays assistant message as two separate text parts (as OpenCode persists them) -> MUST be resume-clean!
    const p2: LanguageModelV3Prompt = [
      ...p1,
      {
        role: "assistant",
        content: [
          { type: "text", text: "Let me check." },
          { type: "text", text: "Found the bug and fixed it." },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Thanks!" }] },
    ];
    const parts2 = await collectStream((await model.doStream({ prompt: p2 })).stream);
    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(text2).toContain("turns=2");
    expect(text2).not.toContain("<opencode_intervening_turns>");
  });

  it("sanitizes invalid rawUsage numbers, uses contextUsed when inputTokens=0, and avoids double-counting small inclusive caches", () => {
    const sanitized = extractUsage(
      {
        inputTokens: Number.NaN,
        cachedReadTokens: -50,
        outputTokens: Number.POSITIVE_INFINITY,
        thoughtTokens: -10,
      },
      { used: 12_000, size: 1_000_000 },
    );
    expect(sanitized.inputTokens.total).toBe(12_000);
    expect(sanitized.inputTokens.noCache).toBe(12_000);
    expect(sanitized.inputTokens.cacheRead).toBeUndefined();
    expect(sanitized.outputTokens.total).toBeUndefined();

    // Cancelled turn with inputTokens=0 but real contextUsed from usage_update
    const zeroInput = extractUsage({ inputTokens: 0, outputTokens: 0 }, { used: 42_000 });
    expect(zeroInput.inputTokens.total).toBe(42_000);
    expect(zeroInput.inputTokens.noCache).toBe(42_000);

    // Inclusive inputTokens=100, cache=3, output=20, total=120 -> MUST stay inclusive (100), not exclusive (103)!
    const smallCacheInclusive = extractUsage({
      inputTokens: 100,
      cachedReadTokens: 3,
      outputTokens: 20,
      totalTokens: 120,
    });
    expect(smallCacheInclusive.inputTokens.total).toBe(100);
    expect(smallCacheInclusive.inputTokens.noCache).toBe(97);
    expect(smallCacheInclusive.inputTokens.cacheRead).toBe(3);
  });

  it("does NOT cancel a turn on steer after agy launched native invoke_subagent (anti-kill shield)", async () => {
    const fakeBin = resolve(process.cwd(), "tests/fixtures/fake-agy-bin.mjs");
    const config = resolveConfig({
      command: fakeBin,
      args: [],
      models: "all",
      idleTimeout: 0,
      disableTelemetry: false,
      steer: true,
      // Even with a short steerToolGraceMs, native async subagents must NEVER be killed by steer!
      steerToolGraceMs: 25,
    });
    const client = new AcpClientManager(config);
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const steerCoordinator = new SteerCoordinator({ debounceMs: 0 });
    disposables.push(() => client.dispose());
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => steerCoordinator.dispose());

    const sessionID = "oc-sess-native-subagent-shield";
    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      steerCoordinator,
      getTurnMetadata: () => ({ sessionID, variant: "xhigh", cwd: process.cwd() }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    const res = await model.doStream({
      prompt: [{ role: "user", content: [{ type: "text", text: "NATIVE_SUBAGENT_WAIT" }] }],
    });

    const parts: LanguageModelV3StreamPart[] = [];
    const reader = res.stream.getReader();
    let steered = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      parts.push(value);
      // User sends a follow-up steer message AFTER invoke_subagent completed and while agy waits for report
      if (!steered && value.type === "text-delta") {
        steered = true;
        steerCoordinator.handleEvent({
          type: "session.inbox.enqueued",
          data: {
            sessionID,
            inboxID: "msg-user-followup-while-subagent-runs",
            item: { type: "user", delivery: "steer" },
          },
        });
      }
    }

    expect(steered).toBe(true);
    const text = parts
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const finish = parts.find((p) => p.type === "finish");
    // Turn MUST finish naturally with the subagent report (NOT steer_yield / cancelled)!
    expect(text).toContain("Subagent report received!");
    expect(finish?.type === "finish" && finish.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    });
  });

  it("restores mode=plan, thought_level, and model on session/resume after agy restarts and resets live configOptions", async () => {
    const fakeBin = resolve(process.cwd(), "tests/fixtures/fake-agy-bin.mjs");
    const config = resolveConfig({
      command: fakeBin,
      args: ["--reset-on-resume"],
      disableTelemetry: false,
      idleTimeout: 0,
    });
    const client = new AcpClientManager(config);
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => client.dispose());
    disposables.push(() => tempStore.cleanup());

    const sessionID = "oc-sess-plan-restart";
    const model = new AntigravityLanguageModel({
      modelId: "claude-opus-5-5",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      getTurnMetadata: () => ({
        sessionID,
        agent: "plan",
        variant: "medium",
        cwd: process.cwd(),
      }),
      getMcpServers: async () => [],
      getSystemPromptAppend: () => undefined,
    });

    // Turn 1: fresh session sets model=claude-opus-5-5, thought_level=medium, mode=plan
    const p1: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Plan step 1" }] },
    ];
    const parts1 = await collectStream((await model.doStream({ prompt: p1 })).stream);
    const t1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t1).toContain("model=claude-opus-5-5/medium");
    expect(t1).toContain("mode=plan");

    // Turn 2: session/resume resets server configOptions to defaults (gemini-4-neon/high, mode=default),
    // while stateStore STILL has lastModelId/lastThoughtLevel/lastMode from Turn 1.
    // Plugin must reconcile against LIVE configOptions and restore all three!
    const p2: LanguageModelV3Prompt = [
      ...p1,
      { role: "assistant", content: [{ type: "text", text: t1 }] },
      { role: "user", content: [{ type: "text", text: "Plan step 2 after idle restart" }] },
    ];
    const parts2 = await collectStream((await model.doStream({ prompt: p2 })).stream);
    const t2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t2).toContain("turns=2");
    expect(t2).toContain("model=claude-opus-5-5/medium");
    expect(t2).toContain("mode=plan");
  });

  it("re-applies thought_level after switching model mid-session when agy resets thought_level", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    disposables.push(() => tempStore.cleanup());

    const sessionID = "oc-sess-model-switch-thought";
    const mkModel = (modelId: string) =>
      new AntigravityLanguageModel({
        modelId,
        config,
        acpClient: client,
        stateStore,
        tempStore,
        getTurnMetadata: () => ({
          sessionID,
          agent: "build",
          variant: "medium",
          cwd: process.cwd(),
        }),
        getMcpServers: async () => [],
        getSystemPromptAppend: () => undefined,
      });

    // Turn 1: gemini-4-neon with variant=medium
    const p1: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Turn 1 neon medium" }] },
    ];
    const parts1 = await collectStream((await mkModel("gemini-4-neon").doStream({ prompt: p1 })).stream);
    const t1 = parts1
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t1).toContain("model=gemini-4-neon/medium");

    // Turn 2: switch to claude-opus-5-5 with SAME variant=medium.
    // Switching model resets thought_level to "high" in agy; plugin must re-apply "medium"!
    const p2: LanguageModelV3Prompt = [
      ...p1,
      { role: "assistant", content: [{ type: "text", text: t1 }] },
      { role: "user", content: [{ type: "text", text: "Turn 2 opus medium" }] },
    ];
    const parts2 = await collectStream((await mkModel("claude-opus-5-5").doStream({ prompt: p2 })).stream);
    const t2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    expect(t2).toContain("turns=2");
    expect(t2).toContain("model=claude-opus-5-5/medium");
  });

  it("delegates opencode:question to OpenCode (providerExecuted: false), suppresses duplicate MCP widget, and returns user selection", async () => {
    const { client, config } = createTestClient("all");
    const stateStore = createMemoryStore();
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const delegatedCoordinator = new DelegatedToolCoordinator();
    disposables.push(() => tempStore.cleanup());
    disposables.push(() => delegatedCoordinator.dispose());
    disposables.push(() => mcpBridge.dispose());

    const sessionID = "oc-sess-question-del";
    mcpBridge.updateTools(
      [{ name: "question", description: "OpenCode question", inputSchema: { type: "object" } }],
      async (toolName, args, signal) =>
        delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal),
      sessionID,
    );
    await mcpBridge.ensureStarted();

    const model = new AntigravityLanguageModel({
      modelId: "gemini-4-neon",
      config,
      acpClient: client,
      stateStore,
      tempStore,
      delegatedCoordinator,
      delegatedBatchMs: 0,
      getTurnMetadata: () => ({ sessionID, variant: "high", cwd: process.cwd() }),
      getMcpServers: async (sid) => {
        const srv = mcpBridge.toAcpMcpServer(sid);
        return srv ? [srv] : [];
      },
      getSystemPromptAppend: () => undefined,
    });

    const hop1Prompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "DELEGATE_MCP_QUESTION" }] },
    ];
    const parts1 = await collectStream((await model.doStream({ prompt: hop1Prompt })).stream);
    const toolCalls1 = parts1.filter((p) => p.type === "tool-call");
    const finish1 = parts1.find((p) => p.type === "finish");
    expect(toolCalls1).toHaveLength(1);
    expect(toolCalls1[0]!.toolName).toBe("question");
    expect(toolCalls1[0]!.providerExecuted).toBe(false);
    expect(JSON.parse(toolCalls1[0]!.input)).toMatchObject({
      questions: [{ header: "Next step", question: "Which option should we run?" }],
    });
    expect(finish1?.type === "finish" && finish1.finishReason).toEqual({
      unified: "tool-calls",
      raw: "delegated_tool",
    });

    const callId = toolCalls1[0]!.toolCallId;
    const hop2Prompt: LanguageModelV3Prompt = [
      ...hop1Prompt,
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: callId,
            toolName: "question",
            input: JSON.parse(toolCalls1[0]!.input),
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: callId,
            toolName: "question",
            output: {
              type: "text",
              value: 'User has answered your questions: "Which option should we run?"="Option A (Recommended)".',
            },
          },
        ],
      },
    ];
    const parts2 = await collectStream((await model.doStream({ prompt: hop2Prompt })).stream);
    const text2 = parts2
      .filter((p) => p.type === "text-delta")
      .map((p) => p.delta)
      .join("");
    const finish2 = parts2.find((p) => p.type === "finish");
    expect(text2).toContain("MCP_RESULT:");
    expect(text2).toContain("Option A (Recommended)");
    expect(finish2?.type === "finish" && finish2.finishReason).toEqual({
      unified: "stop",
      raw: "end_turn",
    });
  });
});
