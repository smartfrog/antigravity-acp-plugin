import { describe, expect, it } from "vitest";
import type { LanguageModelV3Message, LanguageModelV3Prompt } from "@ai-sdk/provider";
import {
  computeAssistantSignature,
  hashUserMessage,
  planContextSync,
  type SyncedSessionState,
} from "../src/context/sync.js";
import {
  buildAcpPromptBlocks,
  serializeHistoryForAgy,
  TempAttachmentStore,
} from "../src/context/serializer.js";

function userMsg(text: string): LanguageModelV3Message {
  return { role: "user", content: [{ type: "text", text }] };
}

function assistantMsg(text: string): LanguageModelV3Message {
  return { role: "assistant", content: [{ type: "text", text }] };
}

describe("Context Sync Engine (planContextSync)", () => {
  it("returns clean-new on turn 1 with no prior messages", () => {
    const prompt: LanguageModelV3Prompt = [
      { role: "system", content: "You are OpenCode." },
      userMsg("Hello Antigravity!"),
    ];

    const plan = planContextSync(prompt, undefined, 600_000);
    expect(plan.kind).toBe("clean-new");
    expect(plan.nextUserHashes).toHaveLength(1);
  });

  it("returns handoff-new with full prior history on mid-session switch from another model", () => {
    const prompt: LanguageModelV3Prompt = [
      { role: "system", content: "System instructions" },
      userMsg("The secret project codename is ORION-42."),
      assistantMsg("Got it, I will remember ORION-42."),
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: "tc-1",
            toolName: "read",
            input: { path: "src/app.ts" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc-1",
            toolName: "read",
            output: { type: "text", value: "export const codename = 'ORION-42';" },
          },
        ],
      },
      userMsg("Now switch to Antigravity: what is the codename?"),
    ];

    const plan = planContextSync(prompt, undefined, 600_000);
    expect(plan.kind).toBe("handoff-new");
    if (plan.kind === "handoff-new") {
      expect(plan.reason).toBe("mid-session-switch");
      expect(plan.contextPrefix).toContain("<opencode_conversation_history>");
      expect(plan.contextPrefix).toContain("ORION-42");
      expect(plan.contextPrefix).toContain("export const codename = 'ORION-42';");
      expect(plan.contextPrefix).not.toContain("what is the codename?");
    }
    expect(plan.nextUserHashes).toHaveLength(2);
  });

  it("returns resume-clean on consecutive Antigravity turns (zero overhead)", () => {
    const u1 = userMsg("First question");
    const a1 = assistantMsg("First answer from Antigravity");
    const u2 = userMsg("Follow-up question");

    const existingState: SyncedSessionState = {
      agySessionId: "agy-sess-1",
      cwd: "/repo",
      syncedUserHashes: [hashUserMessage(u1)],
      lastAssistantSignature: computeAssistantSignature("First answer from Antigravity"),
      lastUpdatedAt: Date.now(),
    };

    const plan = planContextSync([u1, a1, u2], existingState, 600_000);
    expect(plan.kind).toBe("resume-clean");
    if (plan.kind === "resume-clean") {
      expect(plan.agySessionId).toBe("agy-sess-1");
    }
    expect(plan.nextUserHashes).toHaveLength(2);
  });

  it("returns resume-delta with ONLY intervening turns on round-trip switch (Antigravity -> Other -> Antigravity)", () => {
    const u1 = userMsg("Turn 1 on Antigravity");
    const a1 = assistantMsg("Reply 1 from Antigravity");
    const u2 = userMsg("Turn 2 on Claude: let's pick PostgreSQL");
    const a2 = assistantMsg("Reply 2 from Claude: PostgreSQL chosen");
    const u3 = userMsg("Turn 3 back to Antigravity: write the schema");

    const existingState: SyncedSessionState = {
      agySessionId: "agy-sess-1",
      cwd: "/repo",
      syncedUserHashes: [hashUserMessage(u1)],
      lastAssistantSignature: computeAssistantSignature("Reply 1 from Antigravity"),
      lastUpdatedAt: Date.now(),
    };

    const plan = planContextSync([u1, a1, u2, a2, u3], existingState, 600_000);
    expect(plan.kind).toBe("resume-delta");
    if (plan.kind === "resume-delta") {
      expect(plan.agySessionId).toBe("agy-sess-1");
      expect(plan.contextPrefix).toContain("<opencode_intervening_turns>");
      expect(plan.contextPrefix).toContain("PostgreSQL");
      // Must NOT duplicate Turn 1 which agy already has natively!
      expect(plan.contextPrefix).not.toContain("Turn 1 on Antigravity");
      expect(plan.contextPrefix).not.toContain("Reply 1 from Antigravity");
    }
    expect(plan.nextUserHashes).toHaveLength(3);
  });

  it("detects history divergence (revert/edit/compaction) and rebuilds with handoff-new", () => {
    const u1Old = userMsg("Original turn 1");
    const u1Edited = userMsg("Edited turn 1 with different goal");
    const a1New = assistantMsg("New reply 1");
    const u2 = userMsg("Turn 2");

    const existingState: SyncedSessionState = {
      agySessionId: "agy-sess-old",
      cwd: "/repo",
      syncedUserHashes: [hashUserMessage(u1Old)],
      lastUpdatedAt: Date.now(),
    };

    const plan = planContextSync([u1Edited, a1New, u2], existingState, 600_000);
    expect(plan.kind).toBe("handoff-new");
    if (plan.kind === "handoff-new") {
      expect(plan.reason).toBe("history-diverged");
      expect(plan.previousAgySessionId).toBe("agy-sess-old");
      expect(plan.contextPrefix).toContain("Edited turn 1 with different goal");
    }
  });

  it("respects maxChars budget by preserving the most recent turns", () => {
    const messages: LanguageModelV3Message[] = [];
    for (let i = 1; i <= 20; i++) {
      messages.push(userMsg(`Turn ${i}: ` + "x".repeat(400)));
      messages.push(assistantMsg(`Answer ${i}: ` + "y".repeat(400)));
    }

    const serialized = serializeHistoryForAgy(messages, {
      maxChars: 3000,
      mode: "handoff",
    });

    expect(serialized.length).toBeLessThanOrEqual(3200);
    expect(serialized).toContain("Turn 20:");
    expect(serialized).toContain("Answer 20:");
    expect(serialized).toContain("omitted to stay within context handoff budget");
  });

  it("places current user message FIRST in buildAcpPromptBlocks ahead of handoff history", () => {
    const tempStore = new TempAttachmentStore();
    try {
      const messages: LanguageModelV3Message[] = [];
      for (let i = 1; i <= 15; i++) {
        messages.push(userMsg(`Turn ${i}: ` + "a".repeat(300)));
        messages.push(assistantMsg(`Reply ${i}: ` + "b".repeat(300)));
      }

      const serialized = serializeHistoryForAgy(messages, {
        maxChars: 3_000,
        mode: "handoff",
      });

      expect(serialized.length).toBeLessThanOrEqual(3_500);
      expect(serialized).toContain("Turn 15:");
      expect(serialized).toContain("Reply 15:");

      const blocks = buildAcpPromptBlocks(userMsg("My latest question!"), serialized, tempStore);
      expect(blocks[0]?.type).toBe("text");
      if (blocks[0]?.type === "text") {
        expect(blocks[0].text).toBe("My latest question!");
      }
      expect(blocks[1]?.type).toBe("text");
      if (blocks[1]?.type === "text") {
        expect(blocks[1].text).toContain("<opencode_conversation_history>");
      }
    } finally {
      tempStore.cleanup();
    }
  });

  it("preserves BOTH head (initial goal/compaction) and tail (most recent turns) when history exceeds budget", () => {
    const messages: LanguageModelV3Message[] = [
      userMsg("INITIAL OBJECTIVE: Build FITQ 1.0 kernel with strict accuracy gate."),
      assistantMsg("Acknowledged initial objective."),
    ];
    for (let i = 2; i <= 20; i++) {
      messages.push(userMsg(`Middle/recent turn ${i}: ` + "x".repeat(400)));
      messages.push(assistantMsg(`Answer ${i}: ` + "y".repeat(400)));
    }

    const serialized = serializeHistoryForAgy(messages, {
      maxChars: 3500,
      mode: "handoff",
    });

    expect(serialized.length).toBeLessThanOrEqual(3700);
    // Head preserved!
    expect(serialized).toContain("INITIAL OBJECTIVE: Build FITQ 1.0 kernel");
    // Tail preserved!
    expect(serialized).toContain("Middle/recent turn 20:");
    expect(serialized).toContain("Answer 20:");
    // Middle omitted!
    expect(serialized).not.toContain("Middle/recent turn 5:");
  });

  it("does NOT drop trailing assistant/tool messages after the last user message in splitPrompt", () => {
    const prompt: LanguageModelV3Prompt = [
      userMsg("Run tests and inspect result"),
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: "tc-99",
            toolName: "shell",
            input: { command: "ctest" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc-99",
            toolName: "shell",
            output: { type: "text", value: "FAILED: fitq_kernels test #220" },
          },
        ],
      },
    ];

    const plan = planContextSync(prompt, undefined, 600_000);
    expect(plan.kind).toBe("handoff-new");
    if (plan.kind === "handoff-new") {
      expect(plan.contextPrefix).toContain("Run tests and inspect result");
      expect(plan.contextPrefix).toContain("ctest");
    }
    expect(plan.currentMessage.role).toBe("tool");
  });

  it("upgrades oversized resume-delta (> inlineMaxChars) to handoff-new so nothing is truncated at agy's prompt limit", () => {
    const u1 = userMsg("Turn 1 on Antigravity");
    const a1 = assistantMsg("Reply 1 from Antigravity");
    const u2 = userMsg("Turn 2 on Other: big analysis");
    const a2 = assistantMsg("HUGE_DELTA_CONTENT " + "z".repeat(25_000));
    const u3 = userMsg("Back to Antigravity");

    const existingState: SyncedSessionState = {
      agySessionId: "agy-sess-1",
      cwd: "/repo",
      syncedUserHashes: [hashUserMessage(u1)],
      lastAssistantSignature: computeAssistantSignature("Reply 1 from Antigravity"),
      lastUpdatedAt: Date.now(),
    };

    const plan = planContextSync([u1, a1, u2, a2, u3], existingState, {
      maxChars: 100_000,
      inlineMaxChars: 10_000,
    });

    expect(plan.kind).toBe("handoff-new");
    if (plan.kind === "handoff-new") {
      expect(plan.previousAgySessionId).toBe("agy-sess-1");
      expect(plan.contextPrefix).toContain("Turn 1 on Antigravity");
      expect(plan.contextPrefix).toContain("HUGE_DELTA_CONTENT");
      expect(plan.contextPrefix.length).toBeGreaterThan(25_000);
    }
  });

  it("decodes parameterized RFC 2397 data URLs cleanly in buildAcpPromptBlocks", () => {
    const tempStore = new TempAttachmentStore();
    try {
      const payload = Buffer.from("hello-parameterized-data-url", "utf8").toString("base64");
      const msg: LanguageModelV3Message = {
        role: "user",
        content: [
          {
            type: "file",
            filename: "note.txt",
            mediaType: "text/plain",
            data: `data:text/plain;charset=utf-8;base64,${payload}`,
          },
        ],
      };

      const blocks = buildAcpPromptBlocks(msg, "", tempStore);
      expect(blocks).toHaveLength(1);
      expect(blocks[0]?.type).toBe("text");
      if (blocks[0]?.type === "text") {
        expect(blocks[0].text).toBe("File: note.txt\nhello-parameterized-data-url");
      }

      // Non-base64 RFC 2397 data URL (`data:text/plain,hello%20world`) must also decode cleanly
      const plainMsg: LanguageModelV3Message = {
        role: "user",
        content: [
          {
            type: "file",
            filename: "plain.txt",
            mediaType: "text/plain",
            data: "data:text/plain,hello%20world",
          },
        ],
      };
      const plainBlocks = buildAcpPromptBlocks(plainMsg, "", tempStore);
      expect(plainBlocks).toHaveLength(1);
      expect(plainBlocks[0]?.type).toBe("text");
      if (plainBlocks[0]?.type === "text") {
        expect(plainBlocks[0].text).toBe("File: plain.txt\nhello world");
      }
    } finally {
      tempStore.cleanup();
    }
  });

  it("detects replaced assistant reply even when previous lastAssistantSignature was empty", () => {
    const u1 = userMsg("Turn 1");
    const a1Replaced = assistantMsg("Replacement reply from another model");
    const u2 = userMsg("Turn 2");

    const existingState: SyncedSessionState = {
      agySessionId: "agy-sess-empty-sig",
      cwd: "/repo",
      syncedUserHashes: [hashUserMessage(u1)],
      lastAssistantSignature: "",
      lastUpdatedAt: Date.now(),
    };

    const plan = planContextSync([u1, a1Replaced, u2], existingState, 600_000);
    expect(plan.kind).toBe("resume-delta");
    if (plan.kind === "resume-delta") {
      expect(plan.contextPrefix).toContain("Replacement reply from another model");
    }
  });
});
