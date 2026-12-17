import type { LanguageModelV3FinishReason, LanguageModelV3Usage } from "@ai-sdk/provider";
import type { StopReason } from "@agentclientprotocol/sdk";
import { safeStringify } from "../utils/text.js";

export interface RawAcpUsage {
  readonly inputTokens?: number;
  readonly outputTokens?: number;
  readonly totalTokens?: number;
  readonly cachedReadTokens?: number;
  readonly cachedWriteTokens?: number;
  readonly thoughtTokens?: number;
}

export interface ContextWindowUsage {
  /** Tokens currently in context, as reported by ACP `usage_update.used`. */
  readonly used?: number;
  /** Total context window size in tokens, as reported by ACP `usage_update.size` or model limit. */
  readonly size?: number;
}

export function mapStopReason(reason: StopReason | string | undefined): LanguageModelV3FinishReason {
  switch (reason) {
    case "end_turn":
      return { unified: "stop", raw: reason };
    case "max_tokens":
      return { unified: "length", raw: reason };
    case "max_turn_requests":
    case "cancelled":
      return { unified: "other", raw: reason };
    case "refusal":
      return { unified: "content-filter", raw: reason };
    default:
      return { unified: "stop", raw: reason };
  }
}

export function emptyUsage(): LanguageModelV3Usage {
  return {
    inputTokens: {
      total: undefined,
      noCache: undefined,
      cacheRead: undefined,
      cacheWrite: undefined,
    },
    outputTokens: {
      total: undefined,
      text: undefined,
      reasoning: undefined,
    },
  };
}

/**
 * Converts ACP turn usage (`PromptResponse.usage`) plus the latest streaming `usage_update`
 * context-window snapshot into AI SDK `LanguageModelV3Usage`.
 *
 * `agy acp` runs its own multi-step tool loop inside a single `session/prompt` turn:
 * - `PromptResponse.usage` is the CUMULATIVE sum across all internal LLM calls in the turn
 *   (and `inputTokens` is non-cached input, exclusive of `cachedReadTokens`).
 * - `usage_update.used` is the ACTUAL current context window occupancy.
 *
 * OpenCode interprets `finish.usage.inputTokens` (`noCache + cacheRead + cacheWrite`) as the
 * active context window size and triggers auto-compaction when it exceeds the window threshold.
 * We therefore reconcile cumulative turn usage against `usage_update.used` so OpenCode always
 * sees the real context size instead of a multi-step sum.
 */
function positiveFinite(value: number | undefined): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : undefined;
}

function nonNegativeFinite(value: number | undefined): number | undefined {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 ? value : undefined;
}

export function extractUsage(
  rawUsage: RawAcpUsage | undefined | null,
  contextWindow?: ContextWindowUsage,
): LanguageModelV3Usage {
  const contextUsed = positiveFinite(contextWindow?.used);
  const contextSize = positiveFinite(contextWindow?.size);
  const u: RawAcpUsage = rawUsage ?? {};

  const rawInput = nonNegativeFinite(u.inputTokens);
  const rawCacheRead = nonNegativeFinite(u.cachedReadTokens);
  const rawCacheWrite = nonNegativeFinite(u.cachedWriteTokens);
  const rawOutput = nonNegativeFinite(u.outputTokens);
  const rawThought = nonNegativeFinite(u.thoughtTokens);
  const rawTotalTokens = nonNegativeFinite(u.totalTokens);
  const cacheSum = (rawCacheRead ?? 0) + (rawCacheWrite ?? 0);

  // Support both exclusive `inputTokens` (used by `agy acp`) and inclusive `inputTokens`.
  let rawNoCache: number | undefined;
  let rawTotalInput: number | undefined;
  if (rawInput !== undefined) {
    const exclusiveSum = rawInput + cacheSum;
    const out = rawOutput ?? 0;
    const thought = rawThought ?? 0;
    let matchesExclusiveTotal = false;
    if (rawTotalTokens !== undefined && cacheSum > 0) {
      const exclusiveDiff = Math.min(
        Math.abs(exclusiveSum + out - rawTotalTokens),
        Math.abs(exclusiveSum + out + thought - rawTotalTokens),
      );
      const inclusiveDiff = Math.min(
        Math.abs(rawInput + out - rawTotalTokens),
        Math.abs(rawInput + out + thought - rawTotalTokens),
      );
      matchesExclusiveTotal = exclusiveDiff <= 5 && exclusiveDiff < inclusiveDiff;
    }
    const isExclusive = cacheSum > 0 && (rawInput < cacheSum || matchesExclusiveTotal);

    if (isExclusive) {
      rawNoCache = rawInput;
      rawTotalInput = exclusiveSum;
    } else {
      rawTotalInput = rawInput;
      rawNoCache = Math.max(0, rawInput - cacheSum);
    }
  } else if (rawCacheRead !== undefined || rawCacheWrite !== undefined) {
    rawNoCache = 0;
    rawTotalInput = cacheSum;
  }

  let inputTotal = rawTotalInput;
  let noCache = rawNoCache;
  let cacheRead = rawCacheRead;
  let cacheWrite = rawCacheWrite;

  if (contextUsed !== undefined) {
    if (rawTotalInput === undefined || rawTotalInput === 0) {
      inputTotal = contextUsed;
      noCache = contextUsed;
      cacheRead = undefined;
      cacheWrite = undefined;
    } else if (rawTotalInput > contextUsed) {
      const ratio = contextUsed / rawTotalInput;
      cacheRead = rawCacheRead !== undefined ? Math.round(rawCacheRead * ratio) : undefined;
      cacheWrite = rawCacheWrite !== undefined ? Math.round(rawCacheWrite * ratio) : undefined;
      if ((cacheRead ?? 0) + (cacheWrite ?? 0) > contextUsed && cacheRead !== undefined) {
        cacheRead = Math.max(0, contextUsed - (cacheWrite ?? 0));
      }
      noCache = Math.max(0, contextUsed - (cacheRead ?? 0) - (cacheWrite ?? 0));
      inputTotal = contextUsed;
    }
  } else if (contextSize !== undefined && rawTotalInput !== undefined && rawTotalInput > contextSize) {
    // Safety guard: omit cumulative multi-step sum exceeding context limit without `usage_update`.
    inputTotal = undefined;
    noCache = undefined;
    cacheRead = undefined;
    cacheWrite = undefined;
  }

  const outputTotal = rawOutput;
  const reasoning = rawThought;
  const text =
    outputTotal !== undefined && reasoning !== undefined
      ? Math.max(0, outputTotal - reasoning)
      : outputTotal;

  return {
    inputTokens: {
      total: inputTotal,
      noCache,
      cacheRead,
      cacheWrite,
    },
    outputTokens: {
      total: outputTotal,
      text,
      reasoning,
    },
  };
}

export function formatToolCallContent(content: unknown): string {
  if (!content) return "";
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    const pieces: string[] = [];
    for (const item of content) {
      if (item && typeof item === "object") {
        const obj = item as Record<string, unknown>;
        if (obj.type === "content" && obj.content && typeof obj.content === "object") {
          const inner = obj.content as Record<string, unknown>;
          if (inner.type === "text" && typeof inner.text === "string") {
            pieces.push(inner.text);
          }
        } else if (obj.type === "diff" && typeof obj.path === "string") {
          pieces.push(`Edited ${obj.path}`);
        } else if (typeof obj.text === "string") {
          pieces.push(obj.text);
        }
      }
    }
    return pieces.join("\n");
  }
  return safeStringify(content);
}
