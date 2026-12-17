import { existsSync, lstatSync, mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ContentBlock } from "@agentclientprotocol/sdk";
import type { LanguageModelV3Message } from "@ai-sdk/provider";
import { formatAiSdkToolOutput, safeStringify, truncateMiddle } from "../utils/text.js";

export interface SerializeOptions {
  /** Maximum total character budget for the serialized history */
  maxChars: number;
  /** Mode determines the framing wrapper */
  mode: "handoff" | "delta";
  /** Maximum chars for a single tool result before middle-truncation */
  maxToolResultChars?: number;
}

const DEFAULT_MAX_TOOL_RESULT_CHARS = 12_000;
const DEFAULT_MAX_TOOL_INPUT_CHARS = 4_000;
const INLINE_MEDIA_MAX_BYTES = 20 * 1024 * 1024; // 20 MB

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
        const inputStr = safeStringify(part.input);
        chunks.push(
          `[Tool Call: ${part.toolName}(${truncateMiddle(inputStr, DEFAULT_MAX_TOOL_INPUT_CHARS)})]`,
        );
      } else if (part.type === "tool-result") {
        const out = truncateMiddle(formatAiSdkToolOutput(part.output, 2).content, maxToolResultChars);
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
        const out = truncateMiddle(formatAiSdkToolOutput(part.output, 2).content, maxToolResultChars);
        chunks.push(`[Tool Result: ${part.toolName}]\n${out}`);
      }
    }
    if (chunks.length === 0) return "";
    return chunks.join("\n");
  }

  return "";
}

/**
 * Serializes prior OpenCode messages into a framed context block, preserving the first turn
 * (initial goal / compaction checkpoint) and as many recent turns as fit within `maxChars`.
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

  const budget = Math.max(1000, options.maxChars - header.length - footer.length - 300);

  // Fast path: check if the entire rendered history fits within budget.
  const totalRenderedChars = rendered.reduce((acc, s, idx) => acc + s.length + (idx > 0 ? 2 : 0), 0);
  if (totalRenderedChars <= budget) {
    return header + rendered.join("\n\n") + footer;
  }

  // Head + Tail preservation: keep the first entry when multiple turns exist, then pack newest turns.
  let headEntry: string | null = null;
  let tailStartIdx = 0;
  let tailBudget = budget;

  if (rendered.length >= 2) {
    const maxHeadChars = Math.max(400, Math.floor(budget * 0.25));
    const first = rendered[0]!;
    headEntry = first.length <= maxHeadChars ? first : truncateMiddle(first, maxHeadChars);
    tailStartIdx = 1;
    tailBudget = Math.max(400, budget - headEntry.length - 4);
  }

  const tailSelected: string[] = [];
  let used = 0;
  let omittedCount = 0;

  for (let i = rendered.length - 1; i >= tailStartIdx; i--) {
    const entry = rendered[i]!;
    const sep = tailSelected.length > 0 ? 2 : 0;
    if (used + entry.length + sep <= tailBudget) {
      tailSelected.push(entry);
      used += entry.length + sep;
    } else if (tailSelected.length === 0) {
      tailSelected.push(truncateMiddle(entry, tailBudget));
      omittedCount = i - tailStartIdx;
      break;
    } else {
      omittedCount = i - tailStartIdx + 1;
      break;
    }
  }

  tailSelected.reverse();

  const overflowNote =
    omittedCount > 0
      ? `[... ${omittedCount} earlier turn(s) omitted to stay within context handoff budget ...]\n\n`
      : "";

  const body = headEntry
    ? `${headEntry}\n\n${overflowNote}${tailSelected.join("\n\n")}`
    : `${overflowNote}${tailSelected.join("\n\n")}`;

  return header + body + footer;
}

const MAX_TEMP_FILES = 128;
const MAX_TEMP_FILENAME_CHARS = 120;

function resolveTempBaseDir(): string {
  try {
    const st = lstatSync("/tmp/opencode");
    const uid = process.getuid?.();
    if (!st.isSymbolicLink() && st.isDirectory() && (uid === undefined || st.uid === uid)) {
      return "/tmp/opencode";
    }
  } catch {
    // Fall back to OS tmpdir when /tmp/opencode does not exist or is inaccessible.
  }
  return tmpdir();
}

/**
 * Tracks temporary attachment files written for oversized/unsupported binary inputs
 * so they remain bounded in long-running daemons and are cleaned up on plugin dispose.
 */
export class TempAttachmentStore {
  private dir: string | null = null;
  private seq = 0;
  private readonly writtenFiles: string[] = [];

  private ensureDir(): string {
    if (this.dir && existsSync(this.dir)) {
      return this.dir;
    }
    const base = resolveTempBaseDir();
    try {
      this.dir = mkdtempSync(join(base, "opencode-agy-attachments-"));
    } catch {
      this.dir = mkdtempSync(join(tmpdir(), "opencode-agy-attachments-"));
    }
    return this.dir;
  }

  write(data: Uint8Array, filename: string): string {
    const dir = this.ensureDir();
    const safeName =
      (filename.replace(/[^\w.-]+/g, "_") || "attachment").slice(0, MAX_TEMP_FILENAME_CHARS);
    const fullPath = join(dir, `${Date.now()}-${++this.seq}-${safeName}`);
    writeFileSync(fullPath, data, { mode: 0o600 });
    this.writtenFiles.push(fullPath);
    while (this.writtenFiles.length > MAX_TEMP_FILES) {
      const oldest = this.writtenFiles.shift();
      if (oldest) {
        try {
          rmSync(oldest, { force: true });
        } catch {
          // Ignore prune errors
        }
      }
    }
    return fullPath;
  }

  cleanup(): void {
    this.writtenFiles.length = 0;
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
 * Places the current user message FIRST so it can never be truncated by `agy`.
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
    // Handle RFC 2397 base64 data URLs including parameters like `data:text/plain;charset=utf-8;base64,...`
    const base64DataUrl = /^data:[^,]*;base64,(.*)$/s.exec(data);
    if (base64DataUrl) {
      return Buffer.from(base64DataUrl[1]!, "base64");
    }
    // Handle non-base64 RFC 2397 data URLs like `data:text/plain,hello%20world`
    const plainDataUrl = /^data:[^,]*,(.*)$/s.exec(data);
    if (plainDataUrl) {
      const body = plainDataUrl[1]!;
      try {
        return Buffer.from(decodeURIComponent(body), "utf8");
      } catch {
        return Buffer.from(body, "utf8");
      }
    }
    return Buffer.from(data, "base64");
  }
  return null;
}
