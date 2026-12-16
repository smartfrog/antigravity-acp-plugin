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
  extractUsage,
  type SessionStateStore,
} from "../src/provider/language-model.js";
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

    bridge.updateTools(filtered, async (name, args) => ({
      content: `ran ${name} with ${JSON.stringify(args)}`,
    }));
    await bridge.ensureStarted();

    const mcpServer = bridge.toAcpMcpServer();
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
    turnRegistry.recordContext(
      { sessionID: parentSid, agent: "build", variant: "xhigh", tools: {} },
      parentPrompt,
    );
    turnRegistry.recordContext(
      { sessionID: subSid, agent: "memory-manager", variant: "xhigh", tools: {} },
      subPrompt,
    );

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
        // Intentionally omit providerOptions on subagent to also exercise prompt-fingerprint isolation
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
});
