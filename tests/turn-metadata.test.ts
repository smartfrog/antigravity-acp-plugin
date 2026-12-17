import { describe, expect, it } from "vitest";
import type { LanguageModelV3CallOptions, LanguageModelV3Prompt } from "@ai-sdk/provider";
import {
  TURN_OPTIONS_KEY,
  TurnContextRegistry,
  extractTurnProviderOptions,
} from "../src/context/turn-metadata.js";

describe("turn-metadata", () => {
  it("extracts sessionID from direct, nested, and custom-namespace providerOptions", () => {
    expect(
      extractTurnProviderOptions({
        antigravity: { sessionID: "ses_direct", agent: "build", thoughtLevel: "xhigh" },
      }),
    ).toEqual({ sessionID: "ses_direct", agent: "build", thoughtLevel: "xhigh" });

    // Top-level TURN_OPTIONS_KEY
    expect(
      extractTurnProviderOptions({
        [TURN_OPTIONS_KEY]: { sessionID: "ses_top", agent: "orchestrator", thoughtLevel: "high" },
      }),
    ).toEqual({ sessionID: "ses_top", agent: "orchestrator", thoughtLevel: "high" });

    // OpenCode wraps `event.options` inside `providerOptions[providerKey]`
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

  it("isolates concurrent parent + subagent sessions via providerOptions and delegatedSessionHint, and evicts on removeSession", () => {
    const registry = new TurnContextRegistry();

    const parentPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Optimize DeepSeek-V4.1 EXL3" }] },
    ];
    const subagentPrompt: LanguageModelV3Prompt = [
      { role: "user", content: [{ type: "text", text: "Update task ds41-perf-profiling." }] },
    ];

    registry.recordContext({
      sessionID: "ses_subagent",
      agent: "memory-manager",
      variant: "xhigh",
    });
    registry.recordContext({
      sessionID: "ses_parent",
      agent: "build",
      variant: "xhigh",
    });

    // Subagent resolves cleanly to `ses_subagent` via providerOptions without invoking lazy hint
    let hintCalls = 0;
    const resolvedSub = registry.resolve(
      {
        prompt: subagentPrompt,
        providerOptions: {
          "aisdk:opencode-antigravity-acp": {
            [TURN_OPTIONS_KEY]: {
              sessionID: "ses_subagent",
              agent: "memory-manager",
              thoughtLevel: "xhigh",
            },
          },
        },
      } as LanguageModelV3CallOptions,
      () => {
        hintCalls += 1;
        return "ses_wrong";
      },
    );
    expect(hintCalls).toBe(0);
    expect(resolvedSub.sessionID).toBe("ses_subagent");
    expect(resolvedSub.agent).toBe("memory-manager");
    expect(resolvedSub.variant).toBe("xhigh");

    // Auxiliary flag is preserved from providerOptions
    const resolvedAux = registry.resolve({
      prompt: parentPrompt,
      providerOptions: {
        antigravity: {
          [TURN_OPTIONS_KEY]: {
            sessionID: "ses_parent",
            agent: "build",
            auxiliary: true,
          },
        },
      },
    } as LanguageModelV3CallOptions);
    expect(resolvedAux.auxiliary).toBe(true);
    expect(resolvedAux.sessionID).toBe("ses_parent");

    // Parent resolves to `ses_parent` via delegatedSessionHint even without providerOptions
    const resolvedParent = registry.resolve(
      { prompt: parentPrompt } as LanguageModelV3CallOptions,
      "ses_parent",
    );
    expect(resolvedParent.sessionID).toBe("ses_parent");
    expect(resolvedParent.agent).toBe("build");

    // Removing ses_parent clears both bySessionId and lastContext
    registry.removeSession("ses_parent");
    expect(registry.getBySessionId("ses_parent")).toBeUndefined();
    expect(registry.resolve({ prompt: parentPrompt } as LanguageModelV3CallOptions).sessionID).toBe(
      "default",
    );
  });
});
