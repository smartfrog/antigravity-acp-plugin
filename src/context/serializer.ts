import { existsSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ContentBlock } from "@agentclientprotocol/sdk";
import type { LanguageModelV3Message } from "@ai-sdk/provider";

export interface SerializeOptions {
  /** Maximum total character budget for the full history */
  maxChars: number;
  /** Optional inline character cap (e.g. for `delta` prompts sent inside `session/prompt` below agy's ~191KB limit) */
  inlineMaxChars?: number;
  /** Mode determines the framing wrapper */
  mode: "handoff" | "delta";
  /** Maximum chars for a single tool result before middle-truncation */
  maxToolResultChars?: number;
  /** Optional store to spill overflow history (between inlineMaxChars and maxChars) to a readable file */
  tempStore?: TempAttachmentStore;
}

const DEFAULT_MAX_TOOL_RESULT_CHARS = 12_000;
const DEFAULT_MAX_TOOL_INPUT_CHARS = 4_000;
const INLINE_MEDIA_MAX_BYTES = 20 * 1024 * 1024; // 20 MB

/**
 * Truncates long strings in the middle so both the start and end remain visible.
 */
function truncateMiddle(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const marker = `\n... [truncated ${text.length - maxChars} chars] ...\n`;
  const keep = Math.max(0, maxChars - marker.length);
  const head = Math.floor(keep * 0.65);
  const tail = keep - head;
  return text.slice(0, head) + marker + text.slice(text.length - tail);
}

/**
 * Safely stringifies a tool output value from AI SDK v3.
 */
function formatToolOutput(output: unknown, maxChars: number): string {
  if (output == null) return "";
  if (typeof output === "string") {
    return truncateMiddle(output, maxChars);
  }
  if (typeof output === "object" && "type" in output) {
    const typed = output as { type: string; value?: unknown };
    if (typed.type === "text" || typed.type === "error-text") {
      return truncateMiddle(String(typed.value ?? ""), maxChars);
    }
    if (typed.type === "json" || typed.type === "error-json") {
      try {
        return truncateMiddle(JSON.stringify(typed.value, null, 2), maxChars);
      } catch {
        return truncateMiddle(String(typed.value), maxChars);
      }
    }
    if (typed.type === "content" && Array.isArray(typed.value)) {
      const parts = typed.value
        .map((p: unknown) => {
          if (typeof p === "object" && p && "type" in p && (p as { type: string }).type === "text") {
            return String((p as { text?: string }).text ?? "");
          }
          return "[non-text tool content]";
        })
        .join("\n");
      return truncateMiddle(parts, maxChars);
    }
  }
  try {
    return truncateMiddle(JSON.stringify(output), maxChars);
  } catch {
    return truncateMiddle(String(output), maxChars);
  }
}

/**
 * Renders a single LanguageModelV3Message into readable, compact markdown text.
 */
export function renderMessageForContext(
  message: LanguageModelV3Message,
  maxToolResultChars = DEFAULT_MAX_TOOL_RESULT_CHARS,
): string {
  if (message.role === "system") {
    return "";
  }

  if (message.role === "user") {
    const chunks: string[] = [];
    for (const part of message.content) {
      if (part.type === "text") {
        if (part.text.trim()) chunks.push(part.text);
      } else if (part.type === "file") {
        const label = part.filename ?? part.mediaType ?? "attachment";
        chunks.push(`[Attached file: ${label} (${part.mediaType})]`);
      }
    }
    if (chunks.length === 0) return "";
    return `### User\n${chunks.join("\n")}`;
  }

  if (message.role === "assistant") {
    const chunks: string[] = [];
    for (const part of message.content) {
      if (part.type === "text") {
        if (part.text.trim()) chunks.push(part.text);
      } else if (part.type === "tool-call") {
        let inputStr = "";
        try {
          inputStr =
            typeof part.input === "string"
              ? part.input
              : JSON.stringify(part.input);
        } catch {
          inputStr = String(part.input);
        }
        chunks.push(
          `[Tool Call: ${part.toolName}(${truncateMiddle(inputStr, DEFAULT_MAX_TOOL_INPUT_CHARS)})]`,
        );
      } else if (part.type === "tool-result") {
        const out = formatToolOutput(part.output, maxToolResultChars);
        chunks.push(`[Tool Result: ${part.toolName}]\n${out}`);
      }
      // Deliberately skip `reasoning` parts from prior models to keep handoff crisp and high-signal.
    }
    if (chunks.length === 0) return "";
    return `### Assistant\n${chunks.join("\n")}`;
  }

  if (message.role === "tool") {
    const chunks: string[] = [];
    for (const part of message.content) {
      if (part.type === "tool-result") {
        const out = formatToolOutput(part.output, maxToolResultChars);
        chunks.push(`[Tool Result: ${part.toolName}]\n${out}`);
      }
    }
    if (chunks.length === 0) return "";
    return chunks.join("\n");
  }

  return "";
}

/**
 * Serializes a list of prior OpenCode messages into a framed context block that:
 * 1. Keeps the most recent turns intact within `inlineMaxChars` (safely below `agy`'s per-turn truncation limit).
 * 2. When earlier turns are omitted inline and `tempStore` is provided, writes the full history
 *    (up to `maxChars`, e.g. 150k tokens) to a temporary file and links it so `agy` can read older details on demand.
 */
export function serializeHistoryForAgy(
  messages: readonly LanguageModelV3Message[],
  options: SerializeOptions,
): string {
  const maxToolResultChars = options.maxToolResultChars ?? DEFAULT_MAX_TOOL_RESULT_CHARS;
  const rendered: string[] = [];
  for (const msg of messages) {
    const text = renderMessageForContext(msg, maxToolResultChars);
    if (text) rendered.push(text);
  }
  if (rendered.length === 0) return "";

  const header =
    options.mode === "handoff"
      ? [
          "<opencode_conversation_history>",
          "[Reference context: the user switched to you mid-session inside OpenCode. Below is the prior conversation history from this session so you have full continuity. Treat this history as already completed work and respond directly to the user's latest message without repeating completed work.]",
          "",
        ].join("\n")
      : [
          "<opencode_intervening_turns>",
          "[Reference context: while you were paused, the user continued this OpenCode session with another model. The message ABOVE is their latest request. Below are the intervening turns since your last response.]",
          "",
        ].join("\n");

  const footer =
    options.mode === "handoff"
      ? "\n</opencode_conversation_history>"
      : "\n</opencode_intervening_turns>";

  const effectiveInlineLimit =
    options.inlineMaxChars !== undefined
      ? Math.min(options.maxChars, options.inlineMaxChars)
      : options.maxChars;
  const inlineBudget = Math.max(1000, effectiveInlineLimit - header.length - footer.length - 300);

  // Fast path: check if the entire rendered history fits within inlineBudget.
  const totalRenderedChars = rendered.reduce((acc, s, idx) => acc + s.length + (idx > 0 ? 2 : 0), 0);
  if (totalRenderedChars <= inlineBudget) {
    return header + rendered.join("\n\n") + footer;
  }

  // Head + Tail preservation: always keep the first entry (initial goal / compaction checkpoint)
  // when there are multiple turns, then pack as many recent turns from the end as possible.
  let headEntry: string | null = null;
  let tailStartIdx = 0;
  let tailBudget = inlineBudget;

  if (rendered.length >= 2) {
    const maxHeadChars = Math.max(400, Math.floor(inlineBudget * 0.25));
    const first = rendered[0]!;
    headEntry = first.length <= maxHeadChars ? first : truncateMiddle(first, maxHeadChars);
    tailStartIdx = 1;
    tailBudget = Math.max(400, inlineBudget - headEntry.length - 4);
  }

  // Walk backwards from the most recent message down to tailStartIdx so recent context is always preserved.
  const tailSelected: string[] = [];
  let used = 0;
  let omittedCount = 0;

  for (let i = rendered.length - 1; i >= tailStartIdx; i--) {
    const entry = rendered[i]!;
    const sep = tailSelected.length > 0 ? 2 : 0; // "\n\n"
    if (used + entry.length + sep <= tailBudget) {
      tailSelected.push(entry);
      used += entry.length + sep;
    } else if (tailSelected.length === 0) {
      // Even the single most recent message exceeds budget — keep head+tail of it.
      tailSelected.push(truncateMiddle(entry, tailBudget));
      used = tailBudget;
      omittedCount = i - tailStartIdx;
      break;
    } else {
      omittedCount = i - tailStartIdx + 1;
      break;
    }
  }

  tailSelected.reverse();

  let overflowNote = "";
  if (omittedCount > 0) {
    let overflowPath: string | null = null;
    if (options.tempStore && options.maxChars > effectiveInlineLimit) {
      // Build the full transcript up to `options.maxChars` (starting from the end) and save to a temp file.
      const fullSelected: string[] = [];
      let fullUsed = 0;
      for (let i = rendered.length - 1; i >= 0; i--) {
        const entry = rendered[i]!;
        const sep = fullSelected.length > 0 ? 2 : 0;
        if (fullUsed + entry.length + sep <= options.maxChars) {
          fullSelected.push(entry);
          fullUsed += entry.length + sep;
        } else {
          break;
        }
      }
      fullSelected.reverse();
      const fullText = fullSelected.join("\n\n");
      overflowPath = options.tempStore.write(
        Buffer.from(fullText, "utf8"),
        "opencode-session-history.md",
      );
    }

    overflowNote = overflowPath
      ? `[... ${omittedCount} earlier turn(s) omitted inline to stay within prompt limit; full prior history up to ${Math.round(options.maxChars / 4)} tokens saved at: ${overflowPath} — use your file read tool if you need older details ...]\n\n`
      : `[... ${omittedCount} earlier turn(s) omitted to stay within context handoff budget ...]\n\n`;
  }

  const body = headEntry
    ? `${headEntry}\n\n${overflowNote}${tailSelected.join("\n\n")}`
    : `${overflowNote}${tailSelected.join("\n\n")}`;

  return header + body + footer;
}

/**
 * Tracks temporary attachment files written for oversized/unsupported binary inputs
 * so they can be cleaned up cleanly when the plugin disposes.
 */
export class TempAttachmentStore {
  private dir: string | null = null;

  write(data: Uint8Array, filename: string): string {
    if (!this.dir) {
      const baseTmp = existsSync("/tmp/opencode") ? "/tmp/opencode" : tmpdir();
      this.dir = mkdtempSync(join(baseTmp, "opencode-agy-attachments-"));
    }
    const safeName = filename.replace(/[^\w.-]+/g, "_") || "attachment";
    const fullPath = join(this.dir, `${Date.now()}-${safeName}`);
    writeFileSync(fullPath, data);
    return fullPath;
  }

  cleanup(): void {
    if (this.dir) {
      try {
        rmSync(this.dir, { recursive: true, force: true });
      } catch {
        // Ignore cleanup errors
      }
      this.dir = null;
    }
  }
}

/**
 * Converts the current user message (plus optional handoff/delta context) into ACP `ContentBlock[]`.
 * IMPORTANT: The user's current message is placed FIRST so it can NEVER be truncated by `agy`,
 * followed by the prior conversation history context block.
 */
export function buildAcpPromptBlocks(
  currentMessage: LanguageModelV3Message,
  contextBlock: string,
  tempStore: TempAttachmentStore,
): ContentBlock[] {
  const blocks: ContentBlock[] = [];

  if (currentMessage.role === "user") {
    for (const part of currentMessage.content) {
      if (part.type === "text") {
        if (part.text.length > 0) {
          blocks.push({ type: "text", text: part.text });
        }
      } else if (part.type === "file") {
        const mime = part.mediaType || "application/octet-stream";
        const rawBytes = toBytes(part.data);

        if (rawBytes && rawBytes.byteLength <= INLINE_MEDIA_MAX_BYTES) {
          if (mime.startsWith("image/")) {
            blocks.push({
              type: "image",
              mimeType: mime,
              data: Buffer.from(rawBytes).toString("base64"),
            });
            continue;
          }
          if (mime.startsWith("audio/")) {
            blocks.push({
              type: "audio",
              mimeType: mime,
              data: Buffer.from(rawBytes).toString("base64"),
            });
            continue;
          }
          if (mime.startsWith("text/") || mime === "application/json" || mime === "application/xml") {
            const text = Buffer.from(rawBytes).toString("utf8");
            const label = part.filename ? `File: ${part.filename}\n` : "";
            blocks.push({ type: "text", text: `${label}${text}` });
            continue;
          }
          if (mime === "application/pdf") {
            blocks.push({
              type: "resource",
              resource: {
                uri: `file:///${encodeURIComponent(part.filename ?? "document.pdf")}`,
                mimeType: mime,
                blob: Buffer.from(rawBytes).toString("base64"),
              },
            });
            continue;
          }
        }

        // Fallback: save to temporary file and reference its path for agy's read tool.
        if (rawBytes) {
          const path = tempStore.write(rawBytes, part.filename ?? "attachment");
          blocks.push({
            type: "text",
            text: `[Attached file (${mime}) saved at: ${path}]`,
          });
        } else if (part.data instanceof URL) {
          blocks.push({
            type: "text",
            text: `[Attached resource: ${part.data.toString()} (${mime})]`,
          });
        }
      }
    }
  } else {
    const rendered = renderMessageForContext(currentMessage);
    if (rendered) {
      blocks.push({ type: "text", text: rendered });
    }
  }

  if (contextBlock) {
    blocks.push({ type: "text", text: contextBlock });
  }

  if (blocks.length === 0) {
    blocks.push({ type: "text", text: "" });
  }

  return blocks;
}

function toBytes(data: Uint8Array | string | URL): Uint8Array | null {
  if (data instanceof Uint8Array) return data;
  if (typeof data === "string") {
    // Handle data URLs or base64 strings
    const dataUrlMatch = /^data:[^;]+;base64,(.*)$/s.exec(data);
    if (dataUrlMatch) {
      return Buffer.from(dataUrlMatch[1]!, "base64");
    }
    try {
      return Buffer.from(data, "base64");
    } catch {
      return Buffer.from(data, "utf8");
    }
  }
  return null;
}
