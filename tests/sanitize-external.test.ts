import { describe, expect, it } from "vitest";
import { Effect } from "effect";
import {
  ChatCompletions,
  Converse,
  Gemini,
  Interactions,
  Messages as AnthropicMessagesApi,
} from "@opencode/ai/apis";
import {
  sanitizeMessagesForExternalProvider,
  type ExternalHookMessage,
} from "../src/context/sanitize-external.js";

interface RuntimeApiWithProtocol {
  readonly protocol: {
    readonly body: {
      readonly from: (request: unknown) => Effect.Effect<unknown, Error>;
    };
  };
}

function lowerWithApi(api: unknown, request: unknown): Effect.Effect<unknown, Error> {
  return (api as RuntimeApiWithProtocol).protocol.body.from(request);
}

function makeProtocolRequest(
  messages: ExternalHookMessage[],
  provider: string,
  modelId: string,
  api: unknown,
) {
  return {
    model: {
      id: modelId,
      provider,
      api,
    },
    system: [],
    messages,
    tools: [],
  };
}

describe("sanitizeMessagesForExternalProvider", () => {
  it("is a no-op when targeting antigravity itself", () => {
    const messages: ExternalHookMessage[] = [
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "call_1",
            name: "read_file",
            input: { Path: "/tmp/a.ts" },
            providerExecuted: true,
            providerMetadata: { antigravity: { acpTool: true } },
          },
          {
            type: "tool-result",
            id: "call_1",
            name: "read_file",
            result: { type: "content", value: [{ type: "text", text: "hello" }] },
            providerExecuted: true,
            providerMetadata: { antigravity: { acpTool: true } },
          },
        ],
      },
    ];

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "antigravity",
    });

    expect(changed).toBe(false);
    expect(messages[0]!.content).toHaveLength(2);
    expect(messages[0]!.content[0]!.type).toBe("tool-call");
    expect(messages[0]!.content[1]!.type).toBe("tool-result");
  });

  it("folds both legacy untagged and tagged Antigravity tool parts into text while preserving reasoning and text", () => {
    const messages: ExternalHookMessage[] = [
      { role: "user", content: [{ type: "text", text: "Explain KLD calculation" }] },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "Let me inspect tqkld.cpp" },
          {
            type: "tool-call",
            id: "call_8084685856699458215",
            name: 'grep -rn -C 15 "kld\\|kl_" /home/fred/projects/tqllm/pr-fitq-mtp/tools/tqkld.cpp | head -n 80',
            input: { CommandLine: 'grep -rn "kld" tqkld.cpp' },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: "call_8084685856699458215",
            name: 'grep -rn -C 15 "kld\\|kl_" /home/fred/projects/tqllm/pr-fitq-mtp/tools/tqkld.cpp | head -n 80',
            result: {
              type: "content",
              value: [{ type: "text", text: "Command exited with code 0.\nkl_sum += p * log(p/q);" }],
            },
            providerExecuted: true,
          },
          {
            type: "tool-call",
            id: "call_tagged",
            name: "File tools/tqkld.cpp",
            input: { Path: "/home/fred/tqkld.cpp", StartLine: 140, EndLine: 260 },
            providerExecuted: true,
            providerMetadata: { antigravity: { acpTool: true } },
          },
          {
            type: "tool-result",
            id: "call_tagged",
            name: "File tools/tqkld.cpp",
            result: { type: "text", value: "Showing lines 140-260" },
            providerExecuted: true,
            providerMetadata: { antigravity: { acpTool: true } },
            cache: { type: "ephemeral" },
          },
          { type: "text", text: "Mean KLD is computed via teacher forcing." },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Now continue with Google AI Plan" }] },
    ];

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "google-ai-plan",
    });

    expect(changed).toBe(true);
    const assistantParts = messages[1]!.content;
    expect(assistantParts.map((p) => p.type)).toEqual(["reasoning", "text", "text"]);
    expect(assistantParts[0]!.text).toBe("Let me inspect tqkld.cpp");
    expect(assistantParts[1]!.text).toContain("[Antigravity tool: grep -rn -C 15");
    expect(assistantParts[1]!.text).toContain("kl_sum += p * log(p/q);");
    expect(assistantParts[1]!.text).toContain("[Antigravity tool: File tools/tqkld.cpp]");
    expect(assistantParts[1]!.text).toContain("Showing lines 140-260");
    expect(assistantParts[1]!.cache).toEqual({ type: "ephemeral" });
    expect(assistantParts[2]!.text).toBe("Mean KLD is computed via teacher forcing.");
  });

  it("handles batched parallel tool calls, orphan interrupted calls, and error/json results", () => {
    const messages: ExternalHookMessage[] = [
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "c1",
            name: "cmd_a",
            input: { a: 1 },
            providerExecuted: true,
          },
          {
            type: "tool-call",
            id: "c2",
            name: "cmd_b",
            input: { b: 2 },
            providerExecuted: true,
          },
          {
            type: "tool-call",
            id: "c3_interrupted",
            name: "long_running_build",
            input: { cmd: "cmake --build ." },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: "c1",
            name: "cmd_a",
            result: { type: "json", value: { ok: true } },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: "c2",
            name: "cmd_b",
            result: { type: "error", value: "exit status 1" },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: "c4_orphan",
            name: "orphan_res",
            result: { type: "text", value: "orphan output" },
            providerExecuted: true,
          },
        ],
      },
    ];

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "google-ai-plan",
    });

    expect(changed).toBe(true);
    expect(messages[0]!.content).toHaveLength(1);
    const text = messages[0]!.content[0]!.text ?? "";
    expect(text).toContain("[Antigravity tool: cmd_a]");
    expect(text).toContain('{"ok":true}');
    expect(text).toContain("[Antigravity tool: cmd_b]");
    expect(text).toContain("Error:\nexit status 1");
    expect(text).toContain("[Antigravity tool: long_running_build]");
    expect(text).toContain("interrupted / no output recorded");
    expect(text).toContain("[Antigravity tool: orphan_res]");
    expect(text).toContain("orphan output");
  });

  it("never touches normal client-executed tools or native hosted tools from Anthropic/OpenAI", () => {
    const messages: ExternalHookMessage[] = [
      // Normal client-executed tool call + tool role response
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "client_1",
            name: "read",
            input: { path: "README.md" },
            providerExecuted: false,
            native: {},
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            id: "client_1",
            name: "read",
            result: { type: "text", value: "# README" },
          },
        ],
      },
      // Anthropic native web_search server tool
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "srvtoolu_1",
            name: "web_search",
            input: { query: "opencode" },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: "srvtoolu_1",
            name: "web_search",
            result: { type: "json", value: [{ title: "OpenCode" }] },
            providerExecuted: true,
            native: {
              anthropic: { blockType: "web_search_tool_result", result: [{ title: "OpenCode" }] },
            },
          },
        ],
      },
      // OpenAI Responses hosted tool
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "ws_123",
            name: "web_search",
            input: {},
            providerExecuted: true,
            native: { openai: { itemId: "ws_123" } },
          },
          {
            type: "tool-result",
            id: "ws_123",
            name: "web_search",
            result: { type: "json", value: { type: "web_search_call", id: "ws_123" } },
            providerExecuted: true,
            native: { openai: { itemId: "ws_123" } },
          },
        ],
      },
    ];

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "anthropic",
    });

    expect(changed).toBe(false);
    expect(messages[0]!.content[0]!.type).toBe("tool-call");
    expect(messages[1]!.role).toBe("tool");
    expect(messages[2]!.content.map((p) => p.type)).toEqual(["tool-call", "tool-result"]);
    expect(messages[3]!.content.map((p) => p.type)).toEqual(["tool-call", "tool-result"]);
  });

  it("applies backward character budget so recent tools stay detailed and older tools collapse compactly", () => {
    const messages: ExternalHookMessage[] = [];
    for (let i = 0; i < 10; i++) {
      messages.push({ role: "user", content: [{ type: "text", text: `turn ${i}` }] });
      messages.push({
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: `call_${i}_a`,
            name: `tool_${i}_a`,
            input: { step: i },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: `call_${i}_a`,
            name: `tool_${i}_a`,
            result: { type: "text", value: `OUTPUT_${i}_` + "x".repeat(400) },
            providerExecuted: true,
          },
          {
            type: "tool-call",
            id: `call_${i}_b`,
            name: `tool_${i}_b`,
            input: { step: i },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: `call_${i}_b`,
            name: `tool_${i}_b`,
            result: { type: "text", value: `OUTPUT_${i}_B_` + "y".repeat(400) },
            providerExecuted: true,
          },
          { type: "text", text: `Reply ${i}` },
        ],
      });
    }

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "google-ai-plan",
      maxTotalFoldedChars: 1_500,
    });

    expect(changed).toBe(true);
    // Most recent turn (i = 9) fits inside 1,500 chars and retains detailed output.
    const latestAssistant = messages[messages.length - 1]!;
    expect(latestAssistant.content[0]!.text).toContain("OUTPUT_9_");
    expect(latestAssistant.content[0]!.text).toContain("OUTPUT_9_B_");

    // Earliest turn (i = 0) overflows the backward budget and collapses to a 1-line summary.
    const earliestAssistant = messages[1]!;
    expect(earliestAssistant.content[0]!.text).toBe(
      "[Antigravity executed 2 tools: tool_0_a, tool_0_b]",
    );
  });

  it("fixes compilation across real @opencode/ai protocols (google-interactions, gemini, anthropic, openai-chat, bedrock)", async () => {
    const buildHistory = (): ExternalHookMessage[] => [
      { role: "user", content: [{ type: "text", text: "Check git status and explain KLD" }] },
      {
        role: "assistant",
        content: [
          { type: "reasoning", text: "Inspecting repository and KLD code." },
          {
            type: "tool-call",
            id: "call_8084685856699458215",
            name: 'grep -rn -C 15 "kld\\|kl_" /home/fred/projects/tqllm/pr-fitq-mtp/tools/tqkld.cpp | head -n 80',
            input: { CommandLine: 'grep -rn "kld" tqkld.cpp' },
            providerExecuted: true,
          },
          {
            type: "tool-result",
            id: "call_8084685856699458215",
            name: 'grep -rn -C 15 "kld\\|kl_" /home/fred/projects/tqllm/pr-fitq-mtp/tools/tqkld.cpp | head -n 80',
            result: {
              type: "content",
              value: [{ type: "text", text: "Command exited with code 0.\nMean KLD = sum(p*log(p/q))" }],
            },
            providerExecuted: true,
          },
          { type: "text", text: "Mean KLD uses teacher forcing." },
        ],
      },
      { role: "user", content: [{ type: "text", text: "Continue on another provider" }] },
    ];

    // 1. Reproduce the exact reported failure BEFORE sanitization on Google Interactions!
    const unsanitized = buildHistory();
    const rawExit = await Effect.runPromiseExit(
      lowerWithApi(Interactions, makeProtocolRequest(unsanitized, "google-ai-plan", "gemini-3-pro", Interactions)),
    );
    expect(rawExit._tag).toBe("Failure");
    expect(String(rawExit)).toContain(
      "google-interactions assistant messages only support text, media, reasoning, and tool-call content for now",
    );

    // 2. Verify every major protocol fails unsanitized and compiles cleanly AFTER sanitization!
    const targets = [
      { name: "google-interactions", api: Interactions, provider: "google-ai-plan", model: "gemini-3-pro" },
      { name: "gemini", api: Gemini, provider: "google", model: "gemini-2.5-pro" },
      { name: "anthropic-messages", api: AnthropicMessagesApi, provider: "anthropic", model: "claude-sonnet-4-5" },
      { name: "openai-chat", api: ChatCompletions, provider: "openai", model: "gpt-4.1" },
      { name: "bedrock-converse", api: Converse, provider: "amazon-bedrock", model: "anthropic.claude-3-7-sonnet" },
    ] as const;

    for (const target of targets) {
      const unsanitizedTarget = buildHistory();
      const beforeExit = await Effect.runPromiseExit(
        lowerWithApi(
          target.api,
          makeProtocolRequest(unsanitizedTarget, target.provider, target.model, target.api),
        ),
      );
      expect(beforeExit._tag, `expected ${target.name} to fail unsanitized`).toBe("Failure");

      const history = buildHistory();
      const changed = sanitizeMessagesForExternalProvider(history, {
        targetProviderID: target.provider,
      });
      expect(changed).toBe(true);

      const exit = await Effect.runPromiseExit(
        lowerWithApi(
          target.api,
          makeProtocolRequest(history, target.provider, target.model, target.api),
        ),
      );
      expect(exit._tag, `protocol ${target.name} failed: ${String(exit)}`).toBe("Success");
    }
  });

  it("folds Antigravity tool parts stored with flattened native: { acpTool: true } metadata", () => {
    const messages: ExternalHookMessage[] = [
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "call_flat_1",
            name: "File src/index.ts",
            input: { Path: "/tmp/index.ts" },
            providerExecuted: true,
            native: { acpTool: true },
          },
          {
            type: "tool-result",
            id: "call_flat_1",
            name: "File src/index.ts",
            result: { type: "text", value: "export default plugin;" },
            providerExecuted: true,
            native: { acpTool: true },
          },
        ],
      },
    ];

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "google-ai-plan",
    });

    expect(changed).toBe(true);
    expect(messages[0]!.content).toHaveLength(1);
    expect(messages[0]!.content[0]!.type).toBe("text");
    expect(messages[0]!.content[0]!.text).toContain("[Antigravity tool: File src/index.ts]");
    expect(messages[0]!.content[0]!.text).toContain("export default plugin;");
  });

  it("folds Antigravity tool parts arriving with flattened providerMetadata: { acpTool: true } (hook alias)", () => {
    const messages: ExternalHookMessage[] = [
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            id: "call_flat_pm_1",
            name: "File src/provider/turn-run.ts",
            input: { Path: "/tmp/turn-run.ts" },
            providerExecuted: true,
            providerMetadata: { acpTool: true },
          },
          {
            type: "tool-result",
            id: "call_flat_pm_1",
            name: "File src/provider/turn-run.ts",
            result: { type: "text", value: "export class ActiveTurnRun {}" },
            providerExecuted: true,
            providerMetadata: { acpTool: true },
          },
        ],
      },
    ];

    const changed = sanitizeMessagesForExternalProvider(messages, {
      targetProviderID: "google-ai-plan",
    });

    expect(changed).toBe(true);
    expect(messages[0]!.content).toHaveLength(1);
    expect(messages[0]!.content[0]!.type).toBe("text");
    expect(messages[0]!.content[0]!.text).toContain("[Antigravity tool: File src/provider/turn-run.ts]");
    expect(messages[0]!.content[0]!.text).toContain("export class ActiveTurnRun {}");
  });
});
