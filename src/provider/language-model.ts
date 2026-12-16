import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  LanguageModelV3Usage,
} from "@ai-sdk/provider";
import type { McpServer, SessionNotification, StopReason } from "@agentclientprotocol/sdk";
import type { AcpClientManager } from "../acp/client.js";
import { PROVIDER_ID, type PluginConfig } from "../config.js";
import {
  buildAcpPromptBlocks,
  type TempAttachmentStore,
} from "../context/serializer.js";
import {
  computeAssistantSignature,
  hashSystemPrompt,
  planContextSync,
  type SyncedSessionState,
} from "../context/sync.js";
import {
  extractDelegatedToolResults,
  isDelegatedAcpToolNotification,
  type ActiveDelegatedRun,
  type DelegatedToolCoordinator,
} from "../context/delegated-tools.js";
import type { SteerCoordinator } from "../context/steer.js";
import { extractTurnProviderOptions } from "../context/turn-metadata.js";

const DEFAULT_CANCEL_YIELD_TIMEOUT_MS = 10_000;
const DEFAULT_DELEGATED_BATCH_MS = 20;

export interface SessionTurnMetadata {
  readonly sessionID: string;
  readonly agent?: string;
  readonly variant?: string;
  readonly cwd: string;
}

export interface SessionStateStore {
  get(sessionID: string): Promise<SyncedSessionState | undefined>;
  set(sessionID: string, state: SyncedSessionState): Promise<void>;
  remove(sessionID: string): Promise<void>;
}

export interface AntigravityLanguageModelDeps {
  readonly modelId: string;
  readonly contextLimit?: number;
  readonly config: PluginConfig;
  readonly acpClient: AcpClientManager;
  readonly stateStore: SessionStateStore;
  readonly tempStore: TempAttachmentStore;
  readonly getTurnMetadata: (options: LanguageModelV3CallOptions) => SessionTurnMetadata;
  readonly getMcpServers: (sessionID: string) => Promise<McpServer[]>;
  readonly getSystemPromptAppend: (sessionID: string) => string | undefined;
  readonly steerCoordinator?: SteerCoordinator;
  readonly delegatedCoordinator?: DelegatedToolCoordinator;
  /** Maximum wait (ms) for agy to settle session/prompt after Soft-Yield session/cancel. */
  readonly cancelYieldTimeoutMs?: number;
  /** Coalescing window (ms) to batch parallel delegated MCP tool calls into one OpenCode step. */
  readonly delegatedBatchMs?: number;
  readonly onTurnStart?: (meta: SessionTurnMetadata, agySessionId: string) => void;
  readonly onTurnEnd?: (meta: SessionTurnMetadata, agySessionId: string) => void;
}

function mapStopReason(reason: StopReason | string | undefined): LanguageModelV3FinishReason {
  switch (reason) {
    case "end_turn":
      return { unified: "stop", raw: reason };
    case "max_tokens":
      return { unified: "length", raw: reason };
    case "max_turn_requests":
      return { unified: "other", raw: reason };
    case "refusal":
      return { unified: "content-filter", raw: reason };
    case "cancelled":
      return { unified: "other", raw: reason };
    default:
      return { unified: "stop", raw: reason };
  }
}

function emptyUsage(): LanguageModelV3Usage {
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
export function extractUsage(
  rawUsage: RawAcpUsage | undefined | null,
  contextWindow?: ContextWindowUsage,
): LanguageModelV3Usage {
  const contextUsed =
    typeof contextWindow?.used === "number" &&
    Number.isFinite(contextWindow.used) &&
    contextWindow.used > 0
      ? contextWindow.used
      : undefined;
  const contextSize =
    typeof contextWindow?.size === "number" &&
    Number.isFinite(contextWindow.size) &&
    contextWindow.size > 0
      ? contextWindow.size
      : undefined;

  if (!rawUsage) {
    if (contextUsed !== undefined) {
      return {
        inputTokens: {
          total: contextUsed,
          noCache: contextUsed,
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
    return emptyUsage();
  }

  const rawCacheRead = rawUsage.cachedReadTokens;
  const rawCacheWrite = rawUsage.cachedWriteTokens;
  const cacheSum = (rawCacheRead ?? 0) + (rawCacheWrite ?? 0);

  // Determine raw turn input total & non-cached input, supporting both:
  // - exclusive `inputTokens` (used by `agy acp`, where `inputTokens + cachedReadTokens + outputTokens === totalTokens`)
  // - inclusive `inputTokens` (where `inputTokens` already includes cached tokens)
  let rawNoCache: number | undefined;
  let rawTotalInput: number | undefined;
  if (rawUsage.inputTokens !== undefined) {
    const exclusiveSum = rawUsage.inputTokens + cacheSum;
    const rawOut = rawUsage.outputTokens ?? 0;
    const rawThought = rawUsage.thoughtTokens ?? 0;
    const matchesExclusiveTotal =
      rawUsage.totalTokens !== undefined &&
      cacheSum > 0 &&
      (Math.abs(exclusiveSum + rawOut - rawUsage.totalTokens) <= 5 ||
        Math.abs(exclusiveSum + rawOut + rawThought - rawUsage.totalTokens) <= 5);
    const isExclusive =
      cacheSum > 0 && (rawUsage.inputTokens < cacheSum || matchesExclusiveTotal);

    if (isExclusive) {
      rawNoCache = rawUsage.inputTokens;
      rawTotalInput = exclusiveSum;
    } else {
      rawTotalInput = rawUsage.inputTokens;
      rawNoCache = Math.max(0, rawUsage.inputTokens - cacheSum);
    }
  } else if (rawCacheRead !== undefined || rawCacheWrite !== undefined) {
    rawNoCache = 0;
    rawTotalInput = cacheSum;
  }

  let inputTotal: number | undefined;
  let noCache: number | undefined;
  let cacheRead: number | undefined;
  let cacheWrite: number | undefined;

  if (contextUsed !== undefined) {
    if (rawTotalInput === undefined) {
      inputTotal = contextUsed;
      noCache = contextUsed;
    } else if (rawTotalInput > contextUsed) {
      // Multi-step cumulative usage exceeds the real context window: scale proportionally to `contextUsed`.
      const ratio = contextUsed / rawTotalInput;
      cacheRead = rawCacheRead !== undefined ? Math.round(rawCacheRead * ratio) : undefined;
      cacheWrite = rawCacheWrite !== undefined ? Math.round(rawCacheWrite * ratio) : undefined;
      if ((cacheRead ?? 0) + (cacheWrite ?? 0) > contextUsed && cacheRead !== undefined) {
        cacheRead = Math.max(0, contextUsed - (cacheWrite ?? 0));
      }
      noCache = Math.max(0, contextUsed - (cacheRead ?? 0) - (cacheWrite ?? 0));
      inputTotal = contextUsed;
    } else {
      // Single-step turn: `rawTotalInput <= contextUsed` (contextUsed may include output tokens).
      inputTotal = rawTotalInput;
      noCache = rawNoCache;
      cacheRead = rawCacheRead;
      cacheWrite = rawCacheWrite;
    }
  } else if (contextSize !== undefined && rawTotalInput !== undefined && rawTotalInput > contextSize) {
    // Safety guard: cumulative multi-step sum exceeded the model's context limit without a `usage_update`.
    // Omit input tokens rather than poisoning OpenCode's context meter and triggering false compaction.
    inputTotal = undefined;
    noCache = undefined;
    cacheRead = undefined;
    cacheWrite = undefined;
  } else {
    inputTotal = rawTotalInput;
    noCache = rawNoCache;
    cacheRead = rawCacheRead;
    cacheWrite = rawCacheWrite;
  }

  const outputTotal = rawUsage.outputTokens;
  const reasoning = rawUsage.thoughtTokens;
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

function formatToolCallContent(content: unknown): string {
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
  try {
    return JSON.stringify(content);
  } catch {
    return String(content);
  }
}

export class AntigravityLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3" as const;
  readonly provider = PROVIDER_ID;
  readonly modelId: string;
  readonly supportedUrls: Record<string, RegExp[]> = {};

  private readonly deps: AntigravityLanguageModelDeps;

  constructor(deps: AntigravityLanguageModelDeps) {
    this.modelId = deps.modelId;
    this.deps = deps;
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const meta = this.deps.getTurnMetadata(options);
    const { acpClient, config, stateStore, tempStore, delegatedCoordinator } = this.deps;

    // Continuation hop: check if OpenCode is returning results for a delegated client-executed tool
    // (`shell`, `subagent`, etc.) whose underlying `agy` `session/prompt` is still suspended.
    const existingRun = delegatedCoordinator?.getRun(meta.sessionID);
    if (existingRun && !existingRun.finalized) {
      if (existingRun.awaitingResults.size > 0) {
        const extracted = extractDelegatedToolResults(
          options.prompt,
          new Set(existingRun.awaitingResults.keys()),
        );
        if (extracted) {
          delegatedCoordinator!.resolveAwaitedCalls(existingRun, extracted, options.prompt);
          return { stream: this.attachStreamToRun(existingRun, meta, options.abortSignal) };
        }
      }
      // Orphaned or diverged suspended turn (e.g. user hit Esc or reverted while tool ran).
      await delegatedCoordinator!.abortRun(meta.sessionID);
    }

    // Cap handoff budget to ~60% of the target model's context window (leaving headroom for new turns)
    // so Claude (200k) never overflows while Gemini (1.05M) receives the full configured budget.
    const modelMaxHandoffChars =
      this.deps.contextLimit && this.deps.contextLimit > 0
        ? Math.floor(this.deps.contextLimit * 0.6 * 4)
        : config.handoffMaxChars;
    const effectiveMaxChars = Math.min(config.handoffMaxChars, modelMaxHandoffChars);

    const syncBudget = {
      maxChars: effectiveMaxChars,
      inlineMaxChars: Math.min(config.inlineHandoffMaxChars, effectiveMaxChars),
      tempStore,
    };
    const existingState = await stateStore.get(meta.sessionID);
    const syncPlan = planContextSync(options.prompt, existingState, syncBudget);

    const mcpServers = await this.deps.getMcpServers(meta.sessionID);
    // Place OpenCode's agent system prompt BEFORE the plugin's ACP/MCP tool-routing note so
    // the ACP tool directive retains recency when both `forwardSystemPrompt` and `tools` are enabled.
    const baseSystemPromptAppend = joinSystemPromptParts(
      config.forwardSystemPrompt ? extractOpenCodeSystemPrompt(options.prompt) : undefined,
      this.deps.getSystemPromptAppend(meta.sessionID),
    );
    const systemPromptHash = hashSystemPrompt(baseSystemPromptAppend);
    const composeSystemPromptAppend = (handoffContext?: string): string | undefined => {
      const parts = [baseSystemPromptAppend, handoffContext].filter(
        (p): p is string => Boolean(p && p.trim()),
      );
      return parts.length > 0 ? parts.join("\n\n") : undefined;
    };

    // Resolve or open the ACP session.
    // For `handoff-new`, pass prior conversation history via `systemPromptAppend` on `session/new`
    // rather than inside `session/prompt`: `agy` truncates user turns above ~191KB, whereas
    // `systemPrompt.append` passes 600KB+ intact, persists across `session/resume`, and gets prompt-cached.
    let agySessionId: string;
    let isFreshSession = false;
    let promptContextBlock = "";

    if (syncPlan.kind === "clean-new" || syncPlan.kind === "handoff-new") {
      if (syncPlan.kind === "handoff-new" && syncPlan.previousAgySessionId) {
        await acpClient.closeSession(syncPlan.previousAgySessionId);
      }
      const handoffContext = syncPlan.kind === "handoff-new" ? syncPlan.contextPrefix : undefined;
      const created = await acpClient.newSession({
        cwd: meta.cwd,
        mcpServers,
        systemPromptAppend: composeSystemPromptAppend(handoffContext),
      });
      agySessionId = created.sessionId;
      isFreshSession = true;
    } else {
      agySessionId = syncPlan.agySessionId;
      // Ensure the session is loaded in the current agy process (e.g. after idle restart)
      try {
        await acpClient.resumeSession({
          sessionId: agySessionId,
          cwd: meta.cwd,
          mcpServers,
        });
        if (syncPlan.kind === "resume-delta") {
          promptContextBlock = syncPlan.contextPrefix;
        }
      } catch {
        // If agy cannot resume the old session, seamlessly fall back to a fresh session with full handoff!
        const fallbackPlan = planContextSync(options.prompt, undefined, syncBudget);
        const fallbackHandoff =
          fallbackPlan.kind === "handoff-new" ? fallbackPlan.contextPrefix : undefined;
        const created = await acpClient.newSession({
          cwd: meta.cwd,
          mcpServers,
          systemPromptAppend: composeSystemPromptAppend(fallbackHandoff),
        });
        agySessionId = created.sessionId;
        isFreshSession = true;
      }
    }

    // Apply model + thinking level variant on the ACP session
    const thoughtLevel =
      meta.variant ?? extractTurnProviderOptions(options.providerOptions)?.thoughtLevel;

    if (isFreshSession || existingState?.lastModelId !== this.modelId) {
      await acpClient.setConfigOption(agySessionId, "model", this.modelId);
    }
    if (thoughtLevel && (isFreshSession || existingState?.lastThoughtLevel !== thoughtLevel)) {
      await acpClient.setConfigOption(agySessionId, "thought_level", thoughtLevel);
    }
    if (meta.agent === "plan") {
      await acpClient.setConfigOption(agySessionId, "mode", "plan");
    }

    // On resumed `agy` sessions (`session/resume` cannot update `systemPrompt.append`),
    // deliver a one-time inline runtime update whenever `baseSystemPromptAppend` changes
    // (e.g. upgrading a legacy session to delegated `opencode:shell`, or switching `plan` -> `build`).
    if (
      !isFreshSession &&
      baseSystemPromptAppend?.trim() &&
      systemPromptHash &&
      existingState?.lastSystemPromptHash !== systemPromptHash
    ) {
      const runtimeNotice = `<opencode_runtime_update>\n${baseSystemPromptAppend.trim()}\n</opencode_runtime_update>`;
      promptContextBlock = promptContextBlock
        ? `${runtimeNotice}\n\n${promptContextBlock}`
        : runtimeNotice;
    }

    const promptBlocks = buildAcpPromptBlocks(
      syncPlan.currentMessage,
      promptContextBlock,
      tempStore,
    );

    const runAbortController = new AbortController();
    const run: ActiveDelegatedRun = {
      sessionID: meta.sessionID,
      agySessionId,
      cwd: meta.cwd,
      modelId: this.modelId,
      thoughtLevel,
      systemPromptHash,
      nextUserHashes: syncPlan.nextUserHashes,
      runAbortController,
      unsubscribeUpdates: () => {},
      promptSettled: Promise.resolve(),
      collectedAssistantText: "",
      sawAnyUpdate: false,
      softYieldTriggered: false,
      finalized: false,
      bufferedUpdates: [],
      suppressedAcpToolIds: new Set(),
      inFlightAcpTools: new Set(),
      emittedAcpTools: new Map(),
      queuedCalls: [],
      awaitingResults: new Map(),
    };

    delegatedCoordinator?.registerRun(run);

    run.unsubscribeUpdates = acpClient.subscribeSession(
      agySessionId,
      (notification: SessionNotification) => {
        if (run.finalized) return;
        if (run.onUpdate) {
          run.onUpdate(notification);
        } else {
          run.bufferedUpdates.push(notification);
        }
      },
    );

    run.promptSettled = acpClient
      .prompt(agySessionId, promptBlocks, runAbortController.signal)
      .then((response) => {
        const rawUsage = (response as unknown as { usage?: RawAcpUsage }).usage;
        run.promptOutcome = {
          ok: true,
          stopReason: response.stopReason,
          usage: rawUsage,
        };
        run.onPromptSettled?.();
      })
      .catch((error) => {
        run.promptOutcome = { ok: false, error };
        run.onPromptSettled?.();
      });

    return { stream: this.attachStreamToRun(run, meta, options.abortSignal) };
  }

  private attachStreamToRun(
    run: ActiveDelegatedRun,
    meta: SessionTurnMetadata,
    abortSignal?: AbortSignal,
  ): ReadableStream<LanguageModelV3StreamPart> {
    const { acpClient, config, stateStore, delegatedCoordinator } = this.deps;
    const delegatedNamesLower = new Set(config.delegateTools.map((t) => t.toLowerCase()));
    const delegatedBatchMs = Math.max(0, this.deps.delegatedBatchMs ?? DEFAULT_DELEGATED_BATCH_MS);

    let onStreamCancelled: (() => void) | null = null;

    const persistWatermark = async () => {
      await stateStore.set(meta.sessionID, {
        agySessionId: run.agySessionId,
        cwd: run.cwd,
        syncedUserHashes: run.nextUserHashes,
        lastAssistantSignature: computeAssistantSignature(run.collectedAssistantText),
        lastModelId: run.modelId,
        lastThoughtLevel: run.thoughtLevel,
        lastSystemPromptHash: run.systemPromptHash,
        lastUpdatedAt: Date.now(),
      });
    };

    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        let reasoningId: string | null = null;
        let textId: string | null = null;
        let partCounter = 0;
        let hopClosed = false;
        let steerPending = false;
        let graceTimer: NodeJS.Timeout | null = null;
        let cancelFallbackTimer: NodeJS.Timeout | null = null;
        let delegatedBatchTimer: NodeJS.Timeout | null = null;
        let unregisterSteer: (() => void) | null = null;

        const clearTimers = () => {
          if (graceTimer) {
            clearTimeout(graceTimer);
            graceTimer = null;
          }
          if (cancelFallbackTimer) {
            clearTimeout(cancelFallbackTimer);
            cancelFallbackTimer = null;
          }
          if (delegatedBatchTimer) {
            clearTimeout(delegatedBatchTimer);
            delegatedBatchTimer = null;
          }
        };

        const closeReasoning = () => {
          if (reasoningId) {
            controller.enqueue({ type: "reasoning-end", id: reasoningId });
            reasoningId = null;
          }
        };

        const closeText = () => {
          if (textId) {
            controller.enqueue({ type: "text-end", id: textId });
            textId = null;
          }
        };

        const onHopAbort = () => {
          if (hopClosed || run.finalized) return;
          run.runAbortController.abort();
        };

        const detachFromRun = () => {
          clearTimers();
          unregisterSteer?.();
          unregisterSteer = null;
          if (abortSignal) {
            abortSignal.removeEventListener("abort", onHopAbort);
          }
          run.onUpdate = undefined;
          run.onDelegatedCallsAvailable = undefined;
          run.onPromptSettled = undefined;
        };

        const cleanupCompletedRun = () => {
          run.finalized = true;
          run.unsubscribeUpdates();
          delegatedCoordinator?.removeRun(meta.sessionID, run);
          for (const pending of run.queuedCalls.splice(0)) {
            pending.resolveMcp({ content: "Antigravity turn ended before tool execution.", isError: true });
          }
          for (const pending of run.awaitingResults.values()) {
            pending.resolveMcp({ content: "Antigravity turn ended before tool result arrived.", isError: true });
          }
          run.awaitingResults.clear();
        };

        const finalizeRun = async (forcedStopReason?: string) => {
          if (hopClosed || run.finalized) return;
          hopClosed = true;
          detachFromRun();
          cleanupCompletedRun();

          const outcome = run.promptOutcome;
          if (outcome && !outcome.ok && !run.softYieldTriggered) {
            if (abortSignal?.aborted && run.sawAnyUpdate) {
              await persistWatermark().catch(() => {});
            }
            closeReasoning();
            closeText();
            controller.enqueue({ type: "error", error: outcome.error });
            controller.close();
            this.deps.onTurnEnd?.(meta, run.agySessionId);
            return;
          }

          closeReasoning();
          closeText();

          // Close any non-delegated ACP tool calls that didn't emit a terminal update
          for (const [callId, rec] of run.emittedAcpTools.entries()) {
            if (!rec.emittedResult) {
              rec.emittedResult = true;
              controller.enqueue({
                type: "tool-result",
                toolCallId: callId,
                toolName: rec.name,
                result: run.softYieldTriggered ? "Cancelled for steering" : "Completed",
                dynamic: true,
                providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
              });
            }
          }

          const rawUsage = outcome?.ok ? outcome.usage : undefined;
          const stopReason = forcedStopReason ?? (outcome?.ok ? outcome.stopReason : "cancelled");
          const latestUsage = extractUsage(rawUsage, {
            used: run.lastContextUsed,
            size: run.lastContextSize ?? this.deps.contextLimit,
          });

          // Persist the updated watermark BEFORE closing the stream so the next turn immediately
          // resumes this warm agy session with exact sync state (zero prompt-cache loss).
          await persistWatermark();

          controller.enqueue({
            type: "finish",
            finishReason: run.softYieldTriggered
              ? { unified: "stop", raw: "steer_yield" }
              : mapStopReason(stopReason),
            usage: latestUsage,
          });
          controller.close();
          this.deps.onTurnEnd?.(meta, run.agySessionId);
        };

        const yieldDelegatedTools = () => {
          if (hopClosed || run.finalized) return;
          const batch = run.queuedCalls.splice(0).filter((c) => !c.settled);
          if (batch.length === 0) return;

          hopClosed = true;
          detachFromRun();
          closeReasoning();
          closeText();

          for (const call of batch) {
            run.awaitingResults.set(call.callId, call);
            controller.enqueue({
              type: "tool-call",
              toolCallId: call.callId,
              toolName: call.toolName,
              input: call.inputJson,
              providerExecuted: false,
            });
          }

          controller.enqueue({
            type: "finish",
            finishReason: { unified: "tool-calls", raw: "delegated_tool" },
            usage: emptyUsage(),
          });
          controller.close();
          this.deps.onTurnEnd?.(meta, run.agySessionId);
        };

        const scheduleDelegatedYield = () => {
          if (hopClosed || run.finalized || run.queuedCalls.length === 0) return;
          if (delegatedBatchMs === 0) {
            yieldDelegatedTools();
            return;
          }
          if (delegatedBatchTimer) return;
          delegatedBatchTimer = setTimeout(() => {
            delegatedBatchTimer = null;
            yieldDelegatedTools();
          }, delegatedBatchMs);
          delegatedBatchTimer.unref?.();
        };

        const triggerSoftYield = () => {
          if (run.softYieldTriggered || hopClosed || run.finalized) return;
          run.softYieldTriggered = true;
          if (graceTimer) {
            clearTimeout(graceTimer);
            graceTimer = null;
          }
          void acpClient.cancel(run.agySessionId);

          const cancelTimeoutMs =
            this.deps.cancelYieldTimeoutMs ?? DEFAULT_CANCEL_YIELD_TIMEOUT_MS;
          cancelFallbackTimer = setTimeout(() => {
            cancelFallbackTimer = null;
            void finalizeRun("cancelled");
          }, cancelTimeoutMs);
          cancelFallbackTimer.unref?.();
        };

        const maybeYieldAtBoundary = () => {
          if (
            steerPending &&
            !run.softYieldTriggered &&
            !hopClosed &&
            !run.finalized &&
            run.inFlightAcpTools.size === 0
          ) {
            triggerSoftYield();
          }
        };

        const handleNotification = (notification: SessionNotification) => {
          if (hopClosed || run.finalized) return;
          const update = notification.update;
          if (!update || typeof update !== "object") return;
          run.sawAnyUpdate = true;

          switch (update.sessionUpdate) {
            case "agent_thought_chunk": {
              const chunkText =
                update.content?.type === "text" ? update.content.text : "";
              if (!chunkText) break;
              closeText();
              if (!reasoningId) {
                reasoningId = `reasoning-${++partCounter}`;
                controller.enqueue({ type: "reasoning-start", id: reasoningId });
              }
              controller.enqueue({
                type: "reasoning-delta",
                id: reasoningId,
                delta: chunkText,
              });
              break;
            }

            case "agent_message_chunk": {
              const chunkText =
                update.content?.type === "text" ? update.content.text : "";
              if (!chunkText) break;
              closeReasoning();
              if (!textId) {
                textId = `text-${++partCounter}`;
                controller.enqueue({ type: "text-start", id: textId });
              }
              run.collectedAssistantText += chunkText;
              controller.enqueue({
                type: "text-delta",
                id: textId,
                delta: chunkText,
              });
              break;
            }

            case "tool_call": {
              const callId = update.toolCallId;
              // Suppress duplicate providerExecuted widget when this ACP tool call is an MCP call
              // that we are delegating directly to OpenCode's native SessionRunner.
              if (
                delegatedCoordinator &&
                isDelegatedAcpToolNotification(update, delegatedNamesLower)
              ) {
                run.suppressedAcpToolIds.add(callId);
                break;
              }

              closeReasoning();
              closeText();
              const toolName = update.title || update.kind || "antigravity_tool";
              let inputJson = "{}";
              try {
                inputJson = JSON.stringify(update.rawInput ?? {});
              } catch {
                inputJson = "{}";
              }
              if (!run.emittedAcpTools.has(callId)) {
                run.emittedAcpTools.set(callId, {
                  name: toolName,
                  inputJson,
                  emittedResult: false,
                });
                controller.enqueue({
                  type: "tool-call",
                  toolCallId: callId,
                  toolName,
                  input: inputJson,
                  providerExecuted: true,
                  dynamic: true,
                  providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
                });
              }
              if (update.status === "completed" || update.status === "failed") {
                run.inFlightAcpTools.delete(callId);
                const rec = run.emittedAcpTools.get(callId)!;
                if (!rec.emittedResult) {
                  rec.emittedResult = true;
                  const outText =
                    formatToolCallContent(update.content) ||
                    formatToolCallContent(update.rawOutput) ||
                    (update.status === "failed" ? "Tool failed" : "Done");
                  controller.enqueue({
                    type: "tool-result",
                    toolCallId: callId,
                    toolName: rec.name,
                    result: outText,
                    isError: update.status === "failed",
                    dynamic: true,
                    providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
                  });
                }
                maybeYieldAtBoundary();
              } else {
                run.inFlightAcpTools.add(callId);
              }
              break;
            }

            case "tool_call_update": {
              const callId = update.toolCallId;
              if (run.suppressedAcpToolIds.has(callId)) {
                break;
              }
              const existing = run.emittedAcpTools.get(callId);
              if (update.status === "completed" || update.status === "failed") {
                run.inFlightAcpTools.delete(callId);
                closeReasoning();
                closeText();
                const toolName = existing?.name ?? update.title ?? "antigravity_tool";
                if (!existing) {
                  run.emittedAcpTools.set(callId, {
                    name: toolName,
                    inputJson: "{}",
                    emittedResult: false,
                  });
                  controller.enqueue({
                    type: "tool-call",
                    toolCallId: callId,
                    toolName,
                    input: "{}",
                    providerExecuted: true,
                    dynamic: true,
                    providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
                  });
                }
                const rec = run.emittedAcpTools.get(callId)!;
                if (!rec.emittedResult) {
                  rec.emittedResult = true;
                  const outText =
                    formatToolCallContent(update.content) ||
                    formatToolCallContent(update.rawOutput) ||
                    (update.status === "failed" ? "Tool failed" : "Done");
                  controller.enqueue({
                    type: "tool-result",
                    toolCallId: callId,
                    toolName: rec.name,
                    result: outText,
                    isError: update.status === "failed",
                    dynamic: true,
                    providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
                  });
                }
                maybeYieldAtBoundary();
              }
              break;
            }

            case "usage_update": {
              if (typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
                run.lastContextUsed = update.used;
              }
              if (typeof update.size === "number" && Number.isFinite(update.size) && update.size > 0) {
                run.lastContextSize = update.size;
              }
              break;
            }

            default:
              break;
          }
        };

        onStreamCancelled = () => {
          if (hopClosed || run.finalized) return;
          hopClosed = true;
          detachFromRun();
          cleanupCompletedRun();
          run.runAbortController.abort();
          if (run.sawAnyUpdate) {
            void persistWatermark().catch(() => {});
          }
          this.deps.onTurnEnd?.(meta, run.agySessionId);
        };

        controller.enqueue({ type: "stream-start", warnings: [] });
        this.deps.onTurnStart?.(meta, run.agySessionId);

        if (abortSignal) {
          if (abortSignal.aborted) {
            run.runAbortController.abort();
          } else {
            abortSignal.addEventListener("abort", onHopAbort, { once: true });
          }
        }

        run.onUpdate = handleNotification;
        run.onDelegatedCallsAvailable = scheduleDelegatedYield;
        run.onPromptSettled = () => {
          void finalizeRun();
        };

        if (config.steer && this.deps.steerCoordinator) {
          unregisterSteer = this.deps.steerCoordinator.registerTurn(meta.sessionID, {
            onSteerStateChange: (hasPendingSteer, hasUserSteer) => {
              if (run.softYieldTriggered || hopClosed || run.finalized) return;
              steerPending = hasPendingSteer;
              if (!hasPendingSteer) {
                if (graceTimer) {
                  clearTimeout(graceTimer);
                  graceTimer = null;
                }
                return;
              }
              if (run.inFlightAcpTools.size === 0) {
                triggerSoftYield();
              } else if (!hasUserSteer) {
                // Never force-cancel an active/backgrounded agy tool for synthetic reminders
                // (e.g. orchestrator-loop checks) because `agy`'s `session/cancel` kills background tasks.
                if (graceTimer) {
                  clearTimeout(graceTimer);
                  graceTimer = null;
                }
              } else if (config.steerToolGraceMs > 0 && !graceTimer) {
                graceTimer = setTimeout(() => {
                  graceTimer = null;
                  if (steerPending && !run.softYieldTriggered && !hopClosed && !run.finalized) {
                    triggerSoftYield();
                  }
                }, config.steerToolGraceMs);
                graceTimer.unref?.();
              }
            },
          });
        }

        // Flush any updates that arrived while detached between delegated tool hops.
        if (run.bufferedUpdates.length > 0) {
          for (const buffered of run.bufferedUpdates.splice(0)) {
            handleNotification(buffered);
            if (hopClosed || run.finalized) break;
          }
        }

        if (!hopClosed && !run.finalized) {
          if (run.queuedCalls.length > 0) {
            scheduleDelegatedYield();
          } else if (run.promptOutcome) {
            void finalizeRun();
          }
        }
      },
      cancel: () => {
        onStreamCancelled?.();
      },
    });
  }

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const { stream } = await this.doStream(options);
    const reader = stream.getReader();

    let text = "";
    let reasoning = "";
    let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: undefined };
    let usage: LanguageModelV3Usage = emptyUsage();
    const content: LanguageModelV3Content[] = [];

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value.type === "text-delta") {
        text += value.delta;
      } else if (value.type === "reasoning-delta") {
        reasoning += value.delta;
      } else if (value.type === "finish") {
        finishReason = value.finishReason;
        usage = value.usage;
      } else if (value.type === "error") {
        throw value.error instanceof Error ? value.error : new Error(String(value.error));
      }
    }

    if (reasoning) {
      content.push({ type: "reasoning", text: reasoning });
    }
    if (text) {
      content.push({ type: "text", text });
    }

    return {
      content,
      finishReason,
      usage,
      warnings: [],
    };
  }
}

/**
 * OpenCode's system messages (agent definition, instructions), wrapped so `agy` can tell them apart from
 * its own system prompt. The handoff serializer drops system messages on purpose; this is the only path
 * by which an OpenCode agent's role reaches `agy`.
 */
export function extractOpenCodeSystemPrompt(
  prompt: LanguageModelV3CallOptions["prompt"],
): string | undefined {
  const text = prompt
    .filter((m) => m.role === "system")
    .map((m) => (typeof m.content === "string" ? m.content.trim() : ""))
    .filter(Boolean)
    .join("\n\n");
  return text ? `<opencode_system_prompt>\n${text}\n</opencode_system_prompt>` : undefined;
}

function joinSystemPromptParts(...parts: (string | undefined)[]): string | undefined {
  const kept = parts.filter((p): p is string => Boolean(p && p.trim()));
  return kept.length > 0 ? kept.join("\n\n") : undefined;
}
