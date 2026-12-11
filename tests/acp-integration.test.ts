import { resolve } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider";
import { AcpClientManager } from "../src/acp/client.js";
import { discoverModelsFromAgy } from "../src/acp/models.js";
import { resolveConfig } from "../src/config.js";
import { TempAttachmentStore } from "../src/context/serializer.js";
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
});
