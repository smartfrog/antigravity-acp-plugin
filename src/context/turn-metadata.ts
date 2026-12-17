import type { LanguageModelV3CallOptions } from "@ai-sdk/provider";
import { PROVIDER_ID } from "../config.js";
import type { BridgedToolDefinition } from "../mcp/bridge.js";

export interface TurnProviderMetadata {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly thoughtLevel?: string;
  /** True for auxiliary requests (`compaction`, `generate`, `title`) that must stay isolated from primary session state. */
  readonly auxiliary?: boolean;
}

export interface CachedTurnContext {
  readonly sessionID: string;
  readonly agent?: string;
  readonly variant?: string;
  /** Pre-filtered MCP tools computed once in `session.hook("context")`. */
  readonly bridgedTools?: readonly BridgedToolDefinition[];
}

/**
 * Key written onto `event.options` in `session.hook("context")` so we can recover the exact
 * OpenCode `sessionID`, `agent`, and `thoughtLevel` inside `LanguageModelV3.doStream(callOptions)`.
 */
export const TURN_OPTIONS_KEY = "__agpTurn";

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

function readTurnFields(obj: Record<string, unknown> | undefined): TurnProviderMetadata | undefined {
  if (!obj) return undefined;
  const sessionID =
    typeof obj.sessionID === "string" && obj.sessionID.length > 0 ? obj.sessionID : undefined;
  const agent = typeof obj.agent === "string" && obj.agent.length > 0 ? obj.agent : undefined;
  const thoughtLevel =
    typeof obj.thoughtLevel === "string" && obj.thoughtLevel.length > 0
      ? obj.thoughtLevel
      : undefined;
  const auxiliary = obj.auxiliary === true ? true : undefined;
  if (!sessionID && !agent && !thoughtLevel && !auxiliary) return undefined;
  return { sessionID, agent, thoughtLevel, ...(auxiliary ? { auxiliary } : {}) };
}

/**
 * Extracts turn routing metadata (`sessionID`, `agent`, `thoughtLevel`) from AI SDK v3
 * `callOptions.providerOptions`.
 */
export function extractTurnProviderOptions(
  providerOptions: LanguageModelV3CallOptions["providerOptions"],
): TurnProviderMetadata | undefined {
  const root = asRecord(providerOptions);
  if (!root) return undefined;

  // 1. Check `TURN_OPTIONS_KEY` at root or nested inside any provider namespace (`antigravity`, `aisdk:...`)
  const topTurn = readTurnFields(asRecord(root[TURN_OPTIONS_KEY]));
  if (topTurn?.sessionID) return topTurn;

  for (const val of Object.values(root)) {
    const ns = asRecord(val);
    if (!ns) continue;
    const nestedTurn = readTurnFields(asRecord(ns[TURN_OPTIONS_KEY]));
    if (nestedTurn?.sessionID) return nestedTurn;
  }

  // 2. Fallback to `providerOptions[PROVIDER_ID]` (e.g. `thoughtLevel` from OpenCode model variants)
  const ownNs = asRecord(root[PROVIDER_ID]);
  return readTurnFields(ownNs) ?? topTurn;
}

/**
 * Concurrency-safe registry mapping OpenCode `session.hook("context")` snapshots to
 * `LanguageModelV3.doStream()` calls without cross-session clobbering.
 */
export class TurnContextRegistry {
  private readonly bySessionId = new Map<string, CachedTurnContext>();
  private lastContext: CachedTurnContext | undefined;

  recordContext(info: CachedTurnContext): void {
    this.bySessionId.set(info.sessionID, info);
    this.lastContext = info;
  }

  getBySessionId(sessionID: string): CachedTurnContext | undefined {
    return this.bySessionId.get(sessionID);
  }

  removeSession(sessionID: string): void {
    this.bySessionId.delete(sessionID);
    if (this.lastContext?.sessionID === sessionID) {
      this.lastContext = undefined;
    }
  }

  resolve(
    callOptions: LanguageModelV3CallOptions,
    delegatedSessionHint?: string | (() => string | undefined),
  ): {
    readonly sessionID: string;
    readonly agent?: string;
    readonly variant?: string;
    readonly auxiliary?: boolean;
  } {
    const fromOpts = extractTurnProviderOptions(callOptions.providerOptions);
    // Priority 1: Explicit sessionID in providerOptions; Priority 2: lazy delegated hint; Priority 3: lastContext
    const hintedId = fromOpts?.sessionID
      ? undefined
      : typeof delegatedSessionHint === "function"
        ? delegatedSessionHint()
        : delegatedSessionHint;
    const targetId = fromOpts?.sessionID ?? hintedId;
    const cached = targetId ? this.bySessionId.get(targetId) : this.lastContext;

    return {
      sessionID: targetId ?? cached?.sessionID ?? "default",
      agent: fromOpts?.agent ?? cached?.agent,
      variant: fromOpts?.thoughtLevel ?? cached?.variant,
      ...(fromOpts?.auxiliary ? { auxiliary: true } : {}),
    };
  }
}
