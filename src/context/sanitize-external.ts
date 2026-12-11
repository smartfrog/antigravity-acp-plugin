import { PROVIDER_ID } from "../config.js";

export interface ExternalToolResultContentItem {
  readonly type: string;
  readonly text?: string;
  readonly uri?: string;
  readonly mime?: string;
  readonly name?: string;
}

export interface ExternalToolResultValue {
  readonly type: string;
  readonly value?: unknown;
}

export interface ExternalMessagePart {
  readonly type: string;
  readonly id?: string;
  readonly name?: string;
  readonly namespace?: string;
  readonly input?: unknown;
  readonly result?: unknown;
  readonly text?: string;
  readonly providerExecuted?: boolean;
  readonly cache?: unknown;
  readonly providerMetadata?: Record<string, unknown>;
  readonly native?: Record<string, unknown>;
  readonly [key: string]: unknown;
}

export interface ExternalHookMessage {
  readonly role: string;
  readonly content: ReadonlyArray<ExternalMessagePart>;
  readonly [key: string]: unknown;
}

export interface SanitizeExternalOptions {
  /** Target provider ID for the outgoing request (e.g. "google-ai-plan", "anthropic", "openai"). */
  readonly targetProviderID?: string;
  /** Maximum total character budget allocated to detailed folded tool entries (most recent first). */
  readonly maxTotalFoldedChars?: number;
  /** Maximum characters kept per folded tool input before middle-truncation. */
  readonly maxSingleToolInputChars?: number;
  /** Maximum characters kept per folded tool output before middle-truncation. */
  readonly maxSingleToolOutputChars?: number;
}

const DEFAULT_MAX_TOTAL_FOLDED_CHARS = 60_000;
const DEFAULT_MAX_SINGLE_TOOL_INPUT_CHARS = 600;
const DEFAULT_MAX_SINGLE_TOOL_OUTPUT_CHARS = 2_000;
const MAX_TOOL_NAME_HEADER_CHARS = 120;
const MAX_COMPACT_NAMES_PER_GROUP = 5;

const ANTHROPIC_NATIVE_SERVER_TOOLS = new Set(["web_search", "code_execution", "web_fetch"]);

function truncateMiddle(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const marker = `\n... [truncated ${text.length - maxChars} chars] ...\n`;
  if (maxChars <= marker.length + 8) {
    return text.slice(0, Math.max(0, maxChars));
  }
  const keep = maxChars - marker.length;
  const head = Math.floor(keep * 0.65);
  const tail = keep - head;
  return text.slice(0, head) + marker + text.slice(text.length - tail);
}

function compactSingleLine(text: string, maxChars: number): string {
  const single = text.replace(/\s+/g, " ").trim();
  if (single.length <= maxChars) return single;
  return `${single.slice(0, Math.max(0, maxChars - 1))}…`;
}

function hasAntigravityMetadata(part: ExternalMessagePart | undefined): boolean {
  if (!part) return false;
  return (
    part.providerMetadata?.[PROVIDER_ID] !== undefined ||
    part.native?.[PROVIDER_ID] !== undefined
  );
}

function hasForeignNativeMetadata(part: ExternalMessagePart | undefined): boolean {
  if (!part) return false;
  for (const map of [part.providerMetadata, part.native]) {
    if (!map || typeof map !== "object") continue;
    for (const [key, val] of Object.entries(map)) {
      if (key === PROVIDER_ID || val === undefined || val === null) continue;
      if (typeof val === "object" && !Array.isArray(val)) {
        if (Object.keys(val).length > 0) return true;
      } else {
        return true;
      }
    }
  }
  return false;
}

function isAnthropicProvider(providerID: string | undefined): boolean {
  return typeof providerID === "string" && providerID.toLowerCase().includes("anthropic");
}

function shouldFoldPair(
  callPart: ExternalMessagePart | undefined,
  resultPart: ExternalMessagePart | undefined,
  targetProviderID: string | undefined,
): boolean {
  // Explicitly tagged by antigravity-acp-plugin -> always fold for external providers.
  if (hasAntigravityMetadata(callPart) || hasAntigravityMetadata(resultPart)) {
    return true;
  }

  // Owned by another provider's native replay metadata (e.g. Anthropic server tools, OpenAI Responses hosted tools).
  if (hasForeignNativeMetadata(callPart) || hasForeignNativeMetadata(resultPart)) {
    return false;
  }

  // Untagged `providerExecuted` tool (legacy Antigravity records stored before metadata tagging).
  // Avoid touching Anthropic's three built-in server tool names when targeting Anthropic itself.
  const name = callPart?.name ?? resultPart?.name ?? "";
  if (isAnthropicProvider(targetProviderID) && ANTHROPIC_NATIVE_SERVER_TOOLS.has(name)) {
    return false;
  }

  return true;
}

function formatToolInput(input: unknown, maxChars: number): string {
  if (input === undefined || input === null) return "";
  if (typeof input === "string") {
    const trimmed = input.trim();
    if (!trimmed || trimmed === "{}") return "";
    return truncateMiddle(trimmed, maxChars);
  }
  if (typeof input === "object" && !Array.isArray(input) && Object.keys(input).length === 0) {
    return "";
  }
  try {
    const json = JSON.stringify(input);
    if (!json || json === "{}") return "";
    return truncateMiddle(json, maxChars);
  } catch {
    return truncateMiddle(String(input), maxChars);
  }
}

function formatToolResultValue(
  result: unknown,
  maxChars: number,
): { readonly isError: boolean; readonly text: string } {
  if (result === undefined || result === null) {
    return { isError: false, text: "" };
  }
  if (typeof result === "string") {
    return { isError: false, text: truncateMiddle(result, maxChars) };
  }
  if (typeof result === "object" && "type" in result) {
    const typed = result as ExternalToolResultValue;
    if (typed.type === "text") {
      return { isError: false, text: truncateMiddle(String(typed.value ?? ""), maxChars) };
    }
    if (typed.type === "error") {
      const errStr =
        typeof typed.value === "string"
          ? typed.value
          : safeStringify(typed.value);
      return { isError: true, text: truncateMiddle(errStr, maxChars) };
    }
    if (typed.type === "json") {
      return { isError: false, text: truncateMiddle(safeStringify(typed.value), maxChars) };
    }
    if (typed.type === "content" && Array.isArray(typed.value)) {
      const pieces: string[] = [];
      for (const rawItem of typed.value) {
        if (!rawItem || typeof rawItem !== "object") continue;
        const item = rawItem as ExternalToolResultContentItem;
        if (item.type === "text" && typeof item.text === "string") {
          pieces.push(item.text);
        } else if (item.type === "file") {
          const label = item.name || item.mime || "file";
          pieces.push(`[file: ${label}]`);
        }
      }
      return { isError: false, text: truncateMiddle(pieces.join("\n"), maxChars) };
    }
  }
  return { isError: false, text: truncateMiddle(safeStringify(result), maxChars) };
}

function safeStringify(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

interface FoldedExecution {
  readonly name: string;
  readonly detailedText: string;
  readonly cache?: unknown;
  mode: "detailed" | "compact";
}

type MessageSegment =
  | { readonly kind: "keep"; readonly part: ExternalMessagePart }
  | { readonly kind: "folded"; readonly executions: FoldedExecution[] };

interface MessagePlan {
  readonly messageIndex: number;
  readonly segments: MessageSegment[];
}

function renderDetailedExecution(
  name: string,
  input: unknown,
  hasResult: boolean,
  result: unknown,
  maxInputChars: number,
  maxOutputChars: number,
): string {
  const headerName = compactSingleLine(name || "antigravity_tool", MAX_TOOL_NAME_HEADER_CHARS);
  const lines: string[] = [`[Antigravity tool: ${headerName}]`];

  const inputStr = formatToolInput(input, maxInputChars);
  if (inputStr) {
    lines.push(`Input: ${inputStr}`);
  }

  if (hasResult) {
    const formatted = formatToolResultValue(result, maxOutputChars);
    if (formatted.text.trim()) {
      lines.push(formatted.isError ? `Error:\n${formatted.text}` : `Output:\n${formatted.text}`);
    } else if (formatted.isError) {
      lines.push("Error: Tool failed");
    }
  } else {
    lines.push("Status: interrupted / no output recorded");
  }

  return lines.join("\n");
}

function renderFoldedRun(executions: readonly FoldedExecution[]): {
  readonly type: "text";
  readonly text: string;
  readonly cache?: unknown;
} {
  const chunks: string[] = [];
  let compactBatch: string[] = [];
  let carriedCache: unknown;

  const flushCompact = () => {
    if (compactBatch.length === 0) return;
    if (compactBatch.length === 1) {
      chunks.push(`[Antigravity tool executed: ${compactBatch[0]!}]`);
    } else {
      const shown = compactBatch.slice(0, MAX_COMPACT_NAMES_PER_GROUP);
      const extra = compactBatch.length - shown.length;
      const suffix = extra > 0 ? `, +${extra} more` : "";
      chunks.push(`[Antigravity executed ${compactBatch.length} tools: ${shown.join(", ")}${suffix}]`);
    }
    compactBatch = [];
  };

  for (const exec of executions) {
    if (exec.cache !== undefined) {
      carriedCache = exec.cache;
    }
    if (exec.mode === "detailed") {
      flushCompact();
      chunks.push(exec.detailedText);
    } else {
      compactBatch.push(compactSingleLine(exec.name || "antigravity_tool", 80));
    }
  }
  flushCompact();

  const textPart: { type: "text"; text: string; cache?: unknown } = {
    type: "text",
    text: chunks.join("\n\n"),
  };
  if (carriedCache !== undefined) {
    textPart.cache = carriedCache;
  }
  return textPart;
}

/**
 * Rewrites Antigravity's provider-executed tool calls and results inside `assistant` messages into
 * plain `text` blocks before OpenCode sends conversation history to another provider.
 *
 * Why: OpenCode persists `providerExecuted: true` tool executions inside `assistant` messages as
 * paired `tool-call` + `tool-result` parts. Most OpenCode protocol adapters (`google-interactions`,
 * `gemini`, `openai-chat`, `bedrock-converse`, `mistral-chat`, `cohere-chat`) reject `tool-result`
 * parts inside `assistant` messages, and `anthropic-messages` rejects any `providerExecuted` tool
 * other than its own `web_search` / `code_execution` / `web_fetch`.
 *
 * Mutates `messages` in place and returns `true` if any message was rewritten.
 */
export function sanitizeMessagesForExternalProvider<T extends ExternalHookMessage>(
  messages: T[],
  options: SanitizeExternalOptions = {},
): boolean {
  const {
    targetProviderID,
    maxTotalFoldedChars = DEFAULT_MAX_TOTAL_FOLDED_CHARS,
    maxSingleToolInputChars = DEFAULT_MAX_SINGLE_TOOL_INPUT_CHARS,
    maxSingleToolOutputChars = DEFAULT_MAX_SINGLE_TOOL_OUTPUT_CHARS,
  } = options;

  // Antigravity's own LanguageModelV3 consumes the raw history through its Context Sync Engine.
  if (targetProviderID === PROVIDER_ID) {
    return false;
  }

  const plans: MessagePlan[] = [];
  const allExecutions: FoldedExecution[] = [];
  const convertedToolCallIds = new Set<string>();

  for (let msgIdx = 0; msgIdx < messages.length; msgIdx++) {
    const msg = messages[msgIdx];
    if (!msg || msg.role !== "assistant" || !Array.isArray(msg.content) || msg.content.length === 0) {
      continue;
    }

    // Index tool-call and tool-result parts inside this assistant message by id.
    const callsById = new Map<string, ExternalMessagePart>();
    const resultsById = new Map<string, ExternalMessagePart[]>();

    for (const part of msg.content) {
      if (!part || typeof part !== "object") continue;
      if (part.type === "tool-call" && typeof part.id === "string" && part.id.length > 0) {
        if (!callsById.has(part.id)) {
          callsById.set(part.id, part);
        }
      } else if (part.type === "tool-result" && typeof part.id === "string" && part.id.length > 0) {
        const list = resultsById.get(part.id);
        if (list) list.push(part);
        else resultsById.set(part.id, [part]);
      }
    }

    // Determine which part indices in this assistant message should be folded.
    const foldableCallIndices = new Set<number>();
    const foldableResultIndices = new Set<number>();
    const resultIndexById = new Map<string, number[]>();

    for (let i = 0; i < msg.content.length; i++) {
      const part = msg.content[i];
      if (!part || typeof part !== "object") continue;

      if (part.type === "tool-call") {
        const id = typeof part.id === "string" ? part.id : undefined;
        const pairedResult = id ? resultsById.get(id)?.[0] : undefined;
        const isProviderExecutedTool = part.providerExecuted === true || pairedResult !== undefined;
        if (!isProviderExecutedTool) continue;

        if (shouldFoldPair(part, pairedResult, targetProviderID)) {
          foldableCallIndices.add(i);
          if (id) convertedToolCallIds.add(id);
        }
      } else if (part.type === "tool-result") {
        const id = typeof part.id === "string" ? part.id : undefined;
        const pairedCall = id ? callsById.get(id) : undefined;
        if (shouldFoldPair(pairedCall, part, targetProviderID)) {
          foldableResultIndices.add(i);
          if (id) {
            const indices = resultIndexById.get(id);
            if (indices) indices.push(i);
            else resultIndexById.set(id, [i]);
          }
        }
      }
    }

    if (foldableCallIndices.size === 0 && foldableResultIndices.size === 0) {
      continue;
    }

    const consumedResults = new Set<number>();
    const segments: MessageSegment[] = [];

    const pushExecution = (exec: FoldedExecution) => {
      allExecutions.push(exec);
      const last = segments.at(-1);
      if (last && last.kind === "folded") {
        last.executions.push(exec);
      } else {
        segments.push({ kind: "folded", executions: [exec] });
      }
    };

    for (let i = 0; i < msg.content.length; i++) {
      const part = msg.content[i]!;

      if (foldableCallIndices.has(i)) {
        const id = typeof part.id === "string" ? part.id : undefined;
        let matchedResult: ExternalMessagePart | undefined;
        if (id) {
          const candidates = resultIndexById.get(id);
          if (candidates) {
            const matchIdx = candidates.find((idx) => !consumedResults.has(idx));
            if (matchIdx !== undefined) {
              consumedResults.add(matchIdx);
              matchedResult = msg.content[matchIdx];
            }
          }
        }

        const toolName = part.name ?? matchedResult?.name ?? "antigravity_tool";
        const exec: FoldedExecution = {
          name: toolName,
          detailedText: renderDetailedExecution(
            toolName,
            part.input,
            matchedResult !== undefined,
            matchedResult?.result,
            maxSingleToolInputChars,
            maxSingleToolOutputChars,
          ),
          cache: matchedResult?.cache ?? part.cache,
          mode: "compact",
        };
        pushExecution(exec);
        continue;
      }

      if (foldableResultIndices.has(i)) {
        if (consumedResults.has(i)) {
          continue;
        }
        consumedResults.add(i);
        const toolName = part.name ?? "antigravity_tool";
        const exec: FoldedExecution = {
          name: toolName,
          detailedText: renderDetailedExecution(
            toolName,
            undefined,
            true,
            part.result,
            maxSingleToolInputChars,
            maxSingleToolOutputChars,
          ),
          cache: part.cache,
          mode: "compact",
        };
        pushExecution(exec);
        continue;
      }

      segments.push({ kind: "keep", part });
    }

    plans.push({ messageIndex: msgIdx, segments });
  }

  if (plans.length === 0) {
    return false;
  }

  // Allocate detailed character budget strictly from the most recent Antigravity tool execution backwards.
  let remainingBudget = Math.max(0, maxTotalFoldedChars);
  for (let i = allExecutions.length - 1; i >= 0; i--) {
    const exec = allExecutions[i]!;
    if (exec.detailedText.length <= remainingBudget) {
      exec.mode = "detailed";
      remainingBudget -= exec.detailedText.length;
    } else {
      break;
    }
  }

  // Rewrite affected assistant messages in place.
  for (const plan of plans) {
    const original = messages[plan.messageIndex]!;
    const nextContent: ExternalMessagePart[] = [];
    for (const seg of plan.segments) {
      if (seg.kind === "keep") {
        nextContent.push(seg.part);
      } else {
        nextContent.push(renderFoldedRun(seg.executions));
      }
    }
    messages[plan.messageIndex] = {
      ...original,
      content: nextContent,
    };
  }

  // Defensive cleanup: if any `role: "tool"` message contains a tool-result whose call we folded,
  // remove it so no provider sees an orphaned tool-result without a matching tool-call.
  if (convertedToolCallIds.size > 0) {
    for (let i = messages.length - 1; i >= 0; i--) {
      const msg = messages[i];
      if (!msg || msg.role !== "tool" || !Array.isArray(msg.content)) continue;
      const filtered = msg.content.filter(
        (part) => !(part?.type === "tool-result" && typeof part.id === "string" && convertedToolCallIds.has(part.id)),
      );
      if (filtered.length === msg.content.length) continue;
      if (filtered.length === 0) {
        messages.splice(i, 1);
      } else {
        messages[i] = {
          ...msg,
          content: filtered,
        };
      }
    }
  }

  return true;
}
