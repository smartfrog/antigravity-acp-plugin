import { createHash } from "node:crypto";
import type { LanguageModelV3CallOptions, LanguageModelV3Prompt } from "@ai-sdk/provider";
import { PROVIDER_ID } from "../config.js";

export interface TurnProviderMetadata {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly thoughtLevel?: string;
}

export interface CachedTurnContext {
  readonly sessionID: string;
  readonly agent?: string;
  readonly variant?: string;
  readonly tools: Record<string, { description: string; input: Record<string, unknown> }>;
}

/**
 * Internal key written onto `event.options` in `session.hook("context")` so we can reliably
 * recover the exact OpenCode `sessionID` inside `LanguageModelV3.doStream(callOptions)`
 * regardless of which provider namespace key OpenCode uses in `callOptions.providerOptions`.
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
  if (!sessionID && !agent && !thoughtLevel) return undefined;
  return { sessionID, agent, thoughtLevel };
}

/**
 * Extracts turn routing metadata (`sessionID`, `agent`, `thoughtLevel`) from AI SDK v3
 * `callOptions.providerOptions`.
 *
 * OpenCode's `session.hook("context")` forwards non-generation keys of `event.options` into
 * `callOptions.providerOptions[providerKey]`, where `providerKey` may be `PROVIDER_ID` or the
 * package/SDK namespace (which can also nest `event.options[PROVIDER_ID]` one level deeper).
 * Checking direct, nested, and cross-namespace placements guarantees exact session isolation
 * even when multiple sessions (e.g. main session + subagent) run concurrently.
 */
export function extractTurnProviderOptions(
  providerOptions: LanguageModelV3CallOptions["providerOptions"],
): TurnProviderMetadata | undefined {
  const root = asRecord(providerOptions);
  if (!root) return undefined;

  // 1. Direct or nested under `providerOptions[PROVIDER_ID]`
  const ownNs = asRecord(root[PROVIDER_ID]);
  if (ownNs) {
    const nestedTurn = readTurnFields(asRecord(ownNs[TURN_OPTIONS_KEY]));
    if (nestedTurn?.sessionID) return nestedTurn;
    const direct = readTurnFields(ownNs);
    if (direct?.sessionID) return direct;
    const doubleNested = readTurnFields(asRecord(ownNs[PROVIDER_ID]));
    if (doubleNested?.sessionID) return doubleNested;
  }

  // 2. Any provider namespace holding `TURN_OPTIONS_KEY` or `[PROVIDER_ID]` (e.g. `aisdk:...`)
  let fallbackNoSession: TurnProviderMetadata | undefined = readTurnFields(ownNs);
  for (const val of Object.values(root)) {
    const ns = asRecord(val);
    if (!ns) continue;
    const fromTurnKey = readTurnFields(asRecord(ns[TURN_OPTIONS_KEY]));
    if (fromTurnKey?.sessionID) return fromTurnKey;
    const fromProviderKey = readTurnFields(asRecord(ns[PROVIDER_ID]));
    if (fromProviderKey?.sessionID) return fromProviderKey;
    const direct = readTurnFields(ns);
    if (direct?.sessionID) return direct;
    if (!fallbackNoSession) {
      fallbackNoSession = fromTurnKey ?? fromProviderKey ?? direct;
    }
  }

  return fallbackNoSession;
}

interface GenericMessageLike {
  readonly role?: unknown;
  readonly content?: unknown;
}

function extractUserMessageText(msg: GenericMessageLike): string {
  const content = msg.content;
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const item of content) {
    const obj = asRecord(item);
    if (!obj) continue;
    if (obj.type === "text" && typeof obj.text === "string") {
      const t = obj.text.trim();
      if (t) parts.push(t);
    }
  }
  return parts.join("\n");
}

function extractToolResultIds(msg: GenericMessageLike): string[] {
  const content = msg.content;
  if (!Array.isArray(content)) return [];
  const ids: string[] = [];
  for (const item of content) {
    const obj = asRecord(item);
    if (!obj || obj.type !== "tool-result") continue;
    const id =
      (typeof obj.toolCallId === "string" && obj.toolCallId) ||
      (typeof obj.id === "string" && obj.id) ||
      "";
    if (id) ids.push(id);
  }
  return ids;
}

/**
 * Computes a fast deterministic fingerprint over either OpenCode's `event.messages`
 * (from `session.hook("context")`) or AI SDK v3's `callOptions.prompt` (in `doStream()`).
 * Both representations yield the exact same fingerprint for the same turn, providing a
 * concurrency-safe fallback if a host strips custom `providerOptions`.
 */
export function computeMessagesFingerprint(
  messages: ReadonlyArray<GenericMessageLike> | LanguageModelV3Prompt,
): string | undefined {
  let userCount = 0;
  let firstUserText = "";
  let lastUserText = "";
  let lastRole = "";
  let trailingToolIds: string[] = [];

  for (const raw of messages as ReadonlyArray<GenericMessageLike>) {
    if (!raw || typeof raw !== "object") continue;
    const role = typeof raw.role === "string" ? raw.role : "";
    if (role === "system") continue;
    lastRole = role;
    if (role === "user") {
      const text = extractUserMessageText(raw);
      if (userCount === 0) firstUserText = text;
      lastUserText = text;
      userCount += 1;
      trailingToolIds = [];
    } else if (role === "tool") {
      trailingToolIds = extractToolResultIds(raw);
    } else {
      trailingToolIds = [];
    }
  }

  if (userCount === 0 && trailingToolIds.length === 0) return undefined;

  const hash = createHash("sha256");
  hash.update(`u:${userCount}\0`);
  hash.update(`f:${firstUserText.slice(0, 512)}\0`);
  hash.update(`l:${lastUserText.slice(-512)}\0`);
  hash.update(`r:${lastRole}\0`);
  if (trailingToolIds.length > 0) {
    hash.update(`t:${trailingToolIds.join(",")}\0`);
  }
  return hash.digest("hex").slice(0, 20);
}

const MAX_FINGERPRINT_ENTRIES = 64;

/**
 * Concurrency-safe registry mapping OpenCode `session.hook("context")` snapshots to
 * `LanguageModelV3.doStream()` calls without cross-session clobbering.
 */
export class TurnContextRegistry {
  private readonly bySessionId = new Map<string, CachedTurnContext>();
  private readonly byFingerprint = new Map<string, CachedTurnContext>();
  private lastContext: CachedTurnContext | undefined;

  recordContext(
    info: CachedTurnContext,
    messages?: ReadonlyArray<GenericMessageLike>,
  ): void {
    this.bySessionId.set(info.sessionID, info);
    this.lastContext = info;

    if (messages) {
      const fp = computeMessagesFingerprint(messages);
      if (fp) {
        // Refresh insertion order for bounded LRU eviction.
        this.byFingerprint.delete(fp);
        this.byFingerprint.set(fp, info);
        if (this.byFingerprint.size > MAX_FINGERPRINT_ENTRIES) {
          const oldest = this.byFingerprint.keys().next().value;
          if (oldest !== undefined) {
            this.byFingerprint.delete(oldest);
          }
        }
      }
    }
  }

  getBySessionId(sessionID: string): CachedTurnContext | undefined {
    return this.bySessionId.get(sessionID);
  }

  resolve(
    callOptions: LanguageModelV3CallOptions,
    delegatedSessionHint?: string,
  ): {
    readonly sessionID: string;
    readonly agent?: string;
    readonly variant?: string;
    readonly cached?: CachedTurnContext;
  } {
    const fromOpts = extractTurnProviderOptions(callOptions.providerOptions);

    // Priority 1: Explicit sessionID carried in providerOptions
    if (fromOpts?.sessionID) {
      const cached = this.bySessionId.get(fromOpts.sessionID);
      return {
        sessionID: fromOpts.sessionID,
        agent: fromOpts.agent ?? cached?.agent,
        variant: fromOpts.thoughtLevel ?? cached?.variant,
        cached,
      };
    }

    // Priority 2: Exact match on a suspended delegated tool-call ID (`oc-del-*`)
    if (delegatedSessionHint) {
      const cached = this.bySessionId.get(delegatedSessionHint);
      return {
        sessionID: delegatedSessionHint,
        agent: fromOpts?.agent ?? cached?.agent,
        variant: fromOpts?.thoughtLevel ?? cached?.variant,
        cached,
      };
    }

    // Priority 3: Prompt fingerprint match from `session.hook("context")`
    const fp = computeMessagesFingerprint(callOptions.prompt);
    if (fp) {
      const matched = this.byFingerprint.get(fp);
      if (matched) {
        return {
          sessionID: matched.sessionID,
          agent: fromOpts?.agent ?? matched.agent,
          variant: fromOpts?.thoughtLevel ?? matched.variant,
          cached: matched,
        };
      }
    }

    // Priority 4: Last-resort single-session fallback
    const fallback = this.lastContext;
    return {
      sessionID: fallback?.sessionID ?? "default",
      agent: fromOpts?.agent ?? fallback?.agent,
      variant: fromOpts?.thoughtLevel ?? fallback?.variant,
      cached: fallback,
    };
  }
}
