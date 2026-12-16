import { describe, expect, it } from "vitest";
import type { LanguageModelV3CallOptions, LanguageModelV3Prompt } from "@ai-sdk/provider";
import {
  TURN_OPTIONS_KEY,
  TurnContextRegistry,
  computeMessagesFingerprint,
  extractTurnProviderOptions,
} from "../src/context/turn-metadata.js";

describe("turn-metadata", () => {
  it("extracts sessionID from direct, double-nested, and custom-namespace providerOptions", () => {
    expect(
      extractTurnProviderOptions({
        antigravity: { sessionID: "ses_direct", agent: "build", thoughtLevel: "xhigh" },
      }),
    ).toEqual({ sessionID: "ses_direct", agent: "build", thoughtLevel: "xhigh" });

    // OpenCode wraps `event.options` inside `providerOptions[providerKey]`
    expect(
      extractTurnProviderOptions({
        antigravity: {
          antigravity: { sessionID: "ses_double", agent: "orchestrator", thoughtLevel: "high" },
        },
      }),
    ).toEqual({ sessionID: "ses_double", agent: "orchestrator", thoughtLevel: "high" });

    // Custom package namespace key (e.g. `aisdk:opencode-antigravity-acp`)
    expect(
      extractTurnProviderOptions({
        "aisdk:opencode-antigravity-acp": {
          [TURN_OPTIONS_KEY]: {
            sessionID: "ses_pkg_ns",
            agent: "memory-manager",
            thoughtLevel: "medium",
          },
        },
      }),
    ).toEqual({ sessionID: "ses_pkg_ns", agent: "memory-manager", thoughtLevel: "medium" });
  });

  it("produces identical fingerprints for OpenCode hook messages and AI SDK v3 prompts", () => {
    const hookMessages = [
      { role: "system", content: "You are a helpful assistant." },
      { role: "user", content: [{ type: "text", text: "First question about tqLLM" }] },
      { role: "assistant", content: [{ type: "text", text: "Answer" }] },
      {
        role: "tool",
        content: [{ type: "tool-result", id: "oc-del-818-abc", name: "subagent", output: "ok" }],
      },
    ];
    const aiSdkPrompt: LanguageModelV3Prompt = [
      { role: "system", content: "You are a helpful assistant." },
      { role: "user", content: [{ type: "text", text: "First question about tqLLM" }] },
      { role: "assistant", content: [{ type: "text", text: "Answer" }] },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "oc-del-818-abc",
            toolName: "subagent",
            output: { type: "text", value: "ok" },
          },
        ],
      },
    ];

    const fpHook = computeMessagesFingerprint(hookMessages);
    const fpSdk = computeMessagesFingerprint(aiSdkPrompt);
    expect(fpHook).toBeDefined();
    expect(fpHook).toBe(fpSdk);
  });

  it("isolates concurrent parent + subagent sessions even when providerOptions are stripped", () => {
    const registry = new TurnContextRegistry();

    const parentPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Optimize DeepSeek-V4.1 EXL3" }] },
      { role: "assistant", content: [{ type: "text", text: "Starting subagent." }] },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "oc-del-818",
            toolName: "subagent",
            output: { type: "text", value: "Subagent started" },
          },
        ],
      },
    ];
    const subagentPrompt: LanguageModelV3Prompt = [
      {
        role: "user",
        content: [
          {
            type: "text",
            text: "You are a subagent spawned by another session. Update task ds41-perf-profiling.",
          },
        ],
      },
    ];

    // Reproduce exact race: subagent records context first, then parent records context 1ms later
    // (overwriting `lastContext`), then subagent calls `doStream()` WITHOUT providerOptions!
    registry.recordContext(
      { sessionID: "ses_subagent", agent: "memory-manager", variant: "xhigh", tools: {} },
      subagentPrompt,
    );
    registry.recordContext(
      {
        sessionID: "ses_parent",
        agent: "build",
        variant: "xhigh",
        tools: { shell: { description: "shell", input: {} } },
      },
      parentPrompt,
    );

    // Subagent must STILL resolve to `ses_subagent` via prompt fingerprint (never `ses_parent`!)
    const resolvedSub = registry.resolve({ prompt: subagentPrompt } as LanguageModelV3CallOptions);
    expect(resolvedSub.sessionID).toBe("ses_subagent");
    expect(resolvedSub.agent).toBe("memory-manager");

    // Parent resolves to `ses_parent` via fingerprint or delegated hint
    const resolvedParent = registry.resolve(
      { prompt: parentPrompt } as LanguageModelV3CallOptions,
      "ses_parent",
    );
    expect(resolvedParent.sessionID).toBe("ses_parent");
    expect(resolvedParent.agent).toBe("build");
  });
});
