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
  planContextSync,
  type SyncedSessionState,
} from "../context/sync.js";
import type { SteerCoordinator } from "../context/steer.js";

const DEFAULT_CANCEL_YIELD_TIMEOUT_MS = 10_000;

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
  /** Maximum wait (ms) for agy to settle session/prompt after Soft-Yield session/cancel. */
  readonly cancelYieldTimeoutMs?: number;
  readonly onTurnStart?: (meta: SessionTurnMetadata) => void;
  readonly onTurnEnd?: (meta: SessionTurnMetadata) => void;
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
    const { acpClient, config, stateStore, tempStore } = this.deps;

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
    const baseSystemPromptAppend = this.deps.getSystemPromptAppend(meta.sessionID);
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
      meta.variant ??
      (options.providerOptions?.[PROVIDER_ID]?.thoughtLevel as string | undefined);

    if (isFreshSession || existingState?.lastModelId !== this.modelId) {
      await acpClient.setConfigOption(agySessionId, "model", this.modelId);
    }
    if (thoughtLevel && (isFreshSession || existingState?.lastThoughtLevel !== thoughtLevel)) {
      await acpClient.setConfigOption(agySessionId, "thought_level", thoughtLevel);
    }
    if (meta.agent === "plan") {
      await acpClient.setConfigOption(agySessionId, "mode", "plan");
    }

    const promptBlocks = buildAcpPromptBlocks(
      syncPlan.currentMessage,
      promptContextBlock,
      tempStore,
    );

    let onStreamCancelled: (() => void) | null = null;

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        let reasoningId: string | null = null;
        let textId: string | null = null;
        let partCounter = 0;
        let collectedAssistantText = "";
        let latestUsage: LanguageModelV3Usage = emptyUsage();
        let lastContextUsed: number | undefined;
        let lastContextSize: number | undefined;
        let sawAnyUpdate = false;
        let steerPending = false;
        let softYieldTriggered = false;
        let streamFinalized = false;
        let graceTimer: NodeJS.Timeout | null = null;
        let cancelFallbackTimer: NodeJS.Timeout | null = null;
        let unregisterSteer: (() => void) | null = null;

        const inFlightTools = new Set<string>();
        const emittedToolCalls = new Map<
          string,
          { name: string; inputJson: string; emittedResult: boolean }
        >();

        const clearGraceTimer = () => {
          if (graceTimer) {
            clearTimeout(graceTimer);
            graceTimer = null;
          }
        };

        const clearCancelFallbackTimer = () => {
          if (cancelFallbackTimer) {
            clearTimeout(cancelFallbackTimer);
            cancelFallbackTimer = null;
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

        const persistWatermark = async () => {
          await stateStore.set(meta.sessionID, {
            agySessionId,
            cwd: meta.cwd,
            syncedUserHashes: syncPlan.nextUserHashes,
            lastAssistantSignature: computeAssistantSignature(collectedAssistantText),
            lastModelId: this.modelId,
            lastThoughtLevel: thoughtLevel,
            lastUpdatedAt: Date.now(),
          });
        };

        controller.enqueue({ type: "stream-start", warnings: [] });
        this.deps.onTurnStart?.(meta);

        let unsubscribe: () => void = () => {};

        const finalizeTurn = async (response: {
          stopReason?: StopReason | string;
          usage?: RawAcpUsage;
        }) => {
          if (streamFinalized) return;
          streamFinalized = true;
          clearGraceTimer();
          clearCancelFallbackTimer();
          unregisterSteer?.();
          unregisterSteer = null;
          unsubscribe();

          closeReasoning();
          closeText();

          // Close any tool calls that didn't emit a terminal update
          for (const [callId, rec] of emittedToolCalls.entries()) {
            if (!rec.emittedResult) {
              rec.emittedResult = true;
              controller.enqueue({
                type: "tool-result",
                toolCallId: callId,
                toolName: rec.name,
                result: softYieldTriggered ? "Cancelled for steering" : "Completed",
                dynamic: true,
                providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
              });
            }
          }

          latestUsage = extractUsage(response.usage, {
            used: lastContextUsed,
            size: lastContextSize ?? this.deps.contextLimit,
          });

          // Persist the updated watermark BEFORE closing the stream so the next turn immediately
          // resumes this warm agy session with exact sync state (zero prompt-cache loss).
          await persistWatermark();

          controller.enqueue({
            type: "finish",
            finishReason: softYieldTriggered
              ? { unified: "stop", raw: "steer_yield" }
              : mapStopReason(response.stopReason),
            usage: latestUsage,
          });
          controller.close();
          this.deps.onTurnEnd?.(meta);
        };

        const triggerSoftYield = () => {
          if (softYieldTriggered || streamFinalized) return;
          softYieldTriggered = true;
          clearGraceTimer();
          void acpClient.cancel(agySessionId);

          const cancelTimeoutMs =
            this.deps.cancelYieldTimeoutMs ?? DEFAULT_CANCEL_YIELD_TIMEOUT_MS;
          cancelFallbackTimer = setTimeout(() => {
            cancelFallbackTimer = null;
            void finalizeTurn({ stopReason: "cancelled" });
          }, cancelTimeoutMs);
          cancelFallbackTimer.unref?.();
        };

        const maybeYieldAtBoundary = () => {
          if (steerPending && !softYieldTriggered && !streamFinalized && inFlightTools.size === 0) {
            triggerSoftYield();
          }
        };

        onStreamCancelled = () => {
          if (streamFinalized) return;
          streamFinalized = true;
          clearGraceTimer();
          clearCancelFallbackTimer();
          unregisterSteer?.();
          unregisterSteer = null;
          unsubscribe();
          void acpClient.cancel(agySessionId);
          if (sawAnyUpdate) {
            void persistWatermark().catch(() => {});
          }
          this.deps.onTurnEnd?.(meta);
        };

        unsubscribe = acpClient.subscribeSession(
          agySessionId,
          (notification: SessionNotification) => {
            if (streamFinalized) return;
            const update = notification.update;
            if (!update || typeof update !== "object") return;
            sawAnyUpdate = true;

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
                collectedAssistantText += chunkText;
                controller.enqueue({
                  type: "text-delta",
                  id: textId,
                  delta: chunkText,
                });
                break;
              }

              case "tool_call": {
                closeReasoning();
                closeText();
                const callId = update.toolCallId;
                const toolName = update.title || update.kind || "antigravity_tool";
                let inputJson = "{}";
                try {
                  inputJson = JSON.stringify(update.rawInput ?? {});
                } catch {
                  inputJson = "{}";
                }
                if (!emittedToolCalls.has(callId)) {
                  emittedToolCalls.set(callId, {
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
                  inFlightTools.delete(callId);
                  const rec = emittedToolCalls.get(callId)!;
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
                  inFlightTools.add(callId);
                }
                break;
              }

              case "tool_call_update": {
                const callId = update.toolCallId;
                const existing = emittedToolCalls.get(callId);
                if (update.status === "completed" || update.status === "failed") {
                  inFlightTools.delete(callId);
                  closeReasoning();
                  closeText();
                  const toolName = existing?.name ?? update.title ?? "antigravity_tool";
                  if (!existing) {
                    emittedToolCalls.set(callId, {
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
                  const rec = emittedToolCalls.get(callId)!;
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
                  lastContextUsed = update.used;
                }
                if (typeof update.size === "number" && Number.isFinite(update.size) && update.size > 0) {
                  lastContextSize = update.size;
                }
                break;
              }

              default:
                break;
            }
          },
        );

        if (config.steer && this.deps.steerCoordinator) {
          unregisterSteer = this.deps.steerCoordinator.registerTurn(meta.sessionID, {
            onSteerStateChange: (hasPendingSteer) => {
              if (softYieldTriggered || streamFinalized) return;
              steerPending = hasPendingSteer;
              if (!hasPendingSteer) {
                clearGraceTimer();
                return;
              }
              if (inFlightTools.size === 0) {
                triggerSoftYield();
              } else if (config.steerToolGraceMs > 0 && !graceTimer) {
                graceTimer = setTimeout(() => {
                  graceTimer = null;
                  if (steerPending && !softYieldTriggered && !streamFinalized) {
                    triggerSoftYield();
                  }
                }, config.steerToolGraceMs);
                graceTimer.unref?.();
              }
            },
          });
        }

        acpClient
          .prompt(agySessionId, promptBlocks, options.abortSignal)
          .then((response) => {
            const rawUsage = (response as unknown as { usage?: RawAcpUsage }).usage;
            return finalizeTurn({
              stopReason: response.stopReason,
              usage: rawUsage,
            });
          })
          .catch(async (error) => {
            if (softYieldTriggered) {
              // Some ACP servers reject `session/prompt` with -32800 on `session/cancel`
              // instead of resolving with `{ stopReason: "cancelled" }`. Finalize cleanly.
              await finalizeTurn({ stopReason: "cancelled" });
              return;
            }
            if (streamFinalized) return;
            streamFinalized = true;
            clearGraceTimer();
            clearCancelFallbackTimer();
            unregisterSteer?.();
            unregisterSteer = null;
            unsubscribe();

            if (options.abortSignal?.aborted && sawAnyUpdate) {
              await persistWatermark().catch(() => {});
            }

            closeReasoning();
            closeText();
            controller.enqueue({ type: "error", error });
            controller.close();
            this.deps.onTurnEnd?.(meta);
          });
      },
      cancel: () => {
        onStreamCancelled?.();
      },
    });

    return { stream };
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
