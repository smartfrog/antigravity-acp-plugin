import { describe, expect, it } from "vitest";
import { extractOpenCodeSystemPrompt } from "../src/provider/language-model.js";
import { resolveConfig } from "../src/config.js";

describe("forwardSystemPrompt", () => {
  it("is off by default", () => {
    expect(resolveConfig({}).forwardSystemPrompt).toBe(false);
  });

  it("wraps every OpenCode system message, in order, and ignores the rest", () => {
    const out = extractOpenCodeSystemPrompt([
      { role: "system", content: "You are the ego agent." },
      { role: "user", content: [{ type: "text", text: "hello" }] },
      { role: "system", content: "  Never write.  " },
    ] as never);
    expect(out).toBe("<opencode_system_prompt>\nYou are the ego agent.\n\nNever write.\n</opencode_system_prompt>");
  });

  it("returns undefined when there is no system message", () => {
    expect(extractOpenCodeSystemPrompt([{ role: "user", content: [{ type: "text", text: "hi" }] }] as never)).toBeUndefined();
  });
});
