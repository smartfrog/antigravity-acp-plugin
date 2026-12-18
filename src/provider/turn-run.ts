import type { LanguageModelV3StreamPart } from "@ai-sdk/provider";
import type { ContentBlock, SessionNotification } from "@agentclientprotocol/sdk";
import type { AcpClientManager } from "../acp/client.js";
import { PROVIDER_ID, type PluginConfig } from "../config.js";
import {
  isDelegatedAcpToolNotification,
  type DelegatedToolCoordinator,
  type PendingDelegatedCall,
} from "../context/delegated-tools.js";
import type { SteerCoordinator } from "../context/steer.js";
import { computeAssistantSignature } from "../context/sync.js";
import { safeJsonInput, sleepAbortable } from "../utils/text.js";
import type { SessionStateStore } from "./language-model.js";
import {
  emptyUsage,
  extractUsage,
  formatToolCallContent,
  mapStopReason,
  type RawAcpUsage,
} from "./usage.js";

const DEFAULT_CANCEL_YIELD_TIMEOUT_MS = 10_000;
const DEFAULT_DELEGATED_BATCH_MS = 20;

/**
 * Built-in `agy` tools that spawn internal background tasks/subagents surviving after their own
 * ACP `tool_call` reports `status: "completed"`. Because `agy acp` treats `session/cancel` with
 * `kill_background_tasks=true`, Soft-Yield must NEVER cancel a turn after one of these ran.
 */
const NATIVE_AGY_ASYNC_TOOL_RE =
  /^(?:run\s+)?(?:invoke_subagent|send_message|run_workflow|schedule|swarm)\b/i;

type PromptRunOutcome =
  | { readonly ok: true; readonly stopReason?: string; readonly usage?: RawAcpUsage }
  | { readonly ok: false; readonly error: unknown };

interface ActiveTurnRunInit {
  readonly sessionID: string;
  readonly agySessionId: string;
  readonly cwd: string;
  readonly modelId: string;
  readonly thoughtLevel?: string;
  readonly mode: "plan" | "default";
  readonly systemPromptHash?: string;
  readonly nextUserHashes: readonly string[];
  readonly contextLimit?: number;
  readonly auxiliary?: boolean;
  readonly config: PluginConfig;
  readonly acpClient: AcpClientManager;
  readonly stateStore: SessionStateStore;
  readonly steerCoordinator?: SteerCoordinator;
  readonly delegatedCoordinator?: DelegatedToolCoordinator;
  readonly cancelYieldTimeoutMs?: number;
  readonly delegatedBatchMs?: number;
}

interface StreamHop {
  readonly controller: ReadableStreamDefaultController<LanguageModelV3StreamPart>;
  readonly abortSignal?: AbortSignal;
  readonly onAbort: () => void;
  // OpenCode creates a fresh SessionStep per hop and rejects any `tool-result` whose
  // `tool-call` was not emitted in the SAME hop (`Error: Tool result before call`).
  readonly emittedToolCalls: Set<string>;
  streamCancelled: boolean;
  reasoningId: string | null;
  textId: string | null;
  partCounter: number;
  steerPending: boolean;
  graceTimer: NodeJS.Timeout | null;
  cancelFallbackTimer: NodeJS.Timeout | null;
  delegatedBatchTimer: NodeJS.Timeout | null;
  unregisterSteer: (() => void) | null;
}

/**
 * Owns the complete lifecycle of a single `agy acp` `session/prompt` turn, potentially spanning
 * multiple OpenCode `doStream()` hops when client-executed tools (`shell`, `subagent`) are delegated.
 */
export class ActiveTurnRun {
  readonly sessionID: string;
  readonly agySessionId: string;
  readonly cwd: string;
  readonly modelId: string;
  readonly thoughtLevel?: string;
  readonly mode: "plan" | "default";
  readonly systemPromptHash?: string;
  readonly auxiliary: boolean;
  nextUserHashes: readonly string[];

  readonly runAbortController = new AbortController();
  readonly queuedCalls: PendingDelegatedCall[] = [];
  readonly awaitingResults = new Map<string, PendingDelegatedCall>();

  finalized = false;

  private readonly contextLimit?: number;
  private readonly config: PluginConfig;
  private readonly acpClient: AcpClientManager;
  private readonly stateStore: SessionStateStore;
  private readonly steerCoordinator?: SteerCoordinator;
  private readonly delegatedCoordinator?: DelegatedToolCoordinator;
  private readonly delegatedNamesLower: ReadonlySet<string>;
  private readonly cancelYieldTimeoutMs: number;
  private readonly delegatedBatchMs: number;

  private hop: StreamHop | null = null;
  private unsubscribeUpdates: () => void = () => {};
  private promptSettled: Promise<void> = Promise.resolve();
  private promptOutcome?: PromptRunOutcome;
  private collectedAssistantText = "";
  private lastContextUsed?: number;
  private lastContextSize?: number;
  private sawAnyUpdate = false;
  private hasNativeAsyncWork = false;
  private softYieldTriggered = false;
  private forceAborted = false;

  private readonly bufferedUpdates: SessionNotification[] = [];
  private readonly suppressedAcpToolIds = new Set<string>();
  private readonly emittedAcpTools = new Map<
    string,
    { name: string; inputJson: string; emittedResult: boolean }
  >();

  constructor(init: ActiveTurnRunInit) {
    this.sessionID = init.sessionID;
    this.agySessionId = init.agySessionId;
    this.cwd = init.cwd;
    this.modelId = init.modelId;
    this.thoughtLevel = init.thoughtLevel;
    this.mode = init.mode;
    this.systemPromptHash = init.systemPromptHash;
    this.auxiliary = Boolean(init.auxiliary);
    this.nextUserHashes = init.nextUserHashes;
    this.contextLimit = init.contextLimit;
    this.config = init.config;
    this.acpClient = init.acpClient;
    this.stateStore = init.stateStore;
    this.steerCoordinator = init.auxiliary ? undefined : init.steerCoordinator;
    this.delegatedCoordinator = init.auxiliary ? undefined : init.delegatedCoordinator;
    this.delegatedNamesLower = new Set(init.config.delegateTools);
    this.cancelYieldTimeoutMs = init.cancelYieldTimeoutMs ?? DEFAULT_CANCEL_YIELD_TIMEOUT_MS;
    this.delegatedBatchMs = Math.max(0, init.delegatedBatchMs ?? DEFAULT_DELEGATED_BATCH_MS);
  }

  get canAcceptDelegatedCalls(): boolean {
    return (
      !this.auxiliary &&
      !this.finalized &&
      !this.softYieldTriggered &&
      !this.forceAborted &&
      !this.runAbortController.signal.aborted
    );
  }

  /**
   * Subscribes to ACP session notifications and dispatches `session/prompt`.
   */
  start(promptBlocks: ContentBlock[]): void {
    this.delegatedCoordinator?.registerRun(this);

    this.unsubscribeUpdates = this.acpClient.subscribeSession(
      this.agySessionId,
      (notification: SessionNotification) => {
        if (this.finalized) return;
        if (this.hop) {
          this.handleNotification(this.hop, notification);
        } else {
          this.bufferedUpdates.push(notification);
        }
      },
    );

    this.promptSettled = this.acpClient
      .prompt(this.agySessionId, promptBlocks, this.runAbortController.signal)
      .then((response) => {
        const rawUsage = (response as unknown as { usage?: RawAcpUsage }).usage;
        this.promptOutcome = { ok: true, stopReason: response.stopReason, usage: rawUsage };
        void this.finalizeRun();
      })
      .catch((error) => {
        this.promptOutcome = { ok: false, error };
        void this.finalizeRun();
      });
  }

  enqueueDelegatedCall(call: PendingDelegatedCall): void {
    this.queuedCalls.push(call);
    if (this.hop) {
      this.scheduleDelegatedYield(this.hop);
    }
  }

  settlePendingCalls(reason: string): void {
    for (const pending of this.queuedCalls.splice(0)) {
      pending.resolveMcp({ content: reason, isError: true });
    }
    for (const pending of this.awaitingResults.values()) {
      pending.resolveMcp({ content: reason, isError: true });
    }
    this.awaitingResults.clear();
  }

  /**
   * Force-aborts this run (used on Esc interruption, session deletion, provider switch, or dispose).
   * Always waits (up to `settleTimeoutMs`) for the underlying `session/prompt` to settle.
   */
  async forceAbort(reason: string, settleTimeoutMs = 3_000): Promise<void> {
    const alreadySettled = this.promptOutcome !== undefined;
    this.forceAborted = true;
    this.settlePendingCalls(reason);

    if (!alreadySettled) {
      this.runAbortController.abort();
    }

    if (!this.finalized) {
      if (this.hop) {
        this.promptOutcome = { ok: false, error: new Error(reason) };
        await this.finalizeRun();
      } else {
        this.teardown(reason);
      }
    }

    if (!alreadySettled) {
      await Promise.race([
        this.promptSettled.catch(() => {}),
        sleepAbortable(settleTimeoutMs),
      ]);
    }
  }

  /**
   * Attaches a fresh AI SDK v3 `ReadableStream` for the current OpenCode hop.
   */
  attachStream(abortSignal?: AbortSignal): ReadableStream<LanguageModelV3StreamPart> {
    let attachedHop: StreamHop | null = null;

    return new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        const hop: StreamHop = {
          controller,
          abortSignal,
          onAbort: () => this.onHopAbort(hop),
          emittedToolCalls: new Set(),
          streamCancelled: false,
          reasoningId: null,
          textId: null,
          partCounter: 0,
          steerPending: false,
          graceTimer: null,
          cancelFallbackTimer: null,
          delegatedBatchTimer: null,
          unregisterSteer: null,
        };
        attachedHop = hop;
        this.hop = hop;

        this.safeEnqueue(hop, { type: "stream-start", warnings: [] });

        if (abortSignal) {
          if (abortSignal.aborted) {
            hop.onAbort();
          } else {
            abortSignal.addEventListener("abort", hop.onAbort, { once: true });
          }
        }

        if (this.config.steer && this.steerCoordinator) {
          hop.unregisterSteer = this.steerCoordinator.registerTurn(this.sessionID, {
            onSteerStateChange: (hasPendingSteer, hasUserSteer) =>
              this.onSteerStateChange(hop, hasPendingSteer, hasUserSteer),
          });
        }

        // Flush updates that arrived while detached between delegated tool hops.
        for (const buffered of this.bufferedUpdates.splice(0)) {
          if (this.hop !== hop || this.finalized) break;
          this.handleNotification(hop, buffered);
        }

        if (this.hop === hop && !this.finalized) {
          if (this.queuedCalls.length > 0 && this.canAcceptDelegatedCalls) {
            this.scheduleDelegatedYield(hop);
          } else if (this.promptOutcome) {
            void this.finalizeRun();
          }
        }
      },
      cancel: () => {
        if (!attachedHop) return;
        attachedHop.streamCancelled = true;
        if (this.hop === attachedHop && !this.finalized) {
          this.detachHop();
          this.teardown("Stream cancelled by consumer.");
          this.runAbortController.abort();
          if (!this.auxiliary && this.sawAnyUpdate) {
            void this.persistWatermark().catch(() => {});
          }
        }
      },
    });
  }

  private teardown(reason: string): void {
    this.finalized = true;
    this.unsubscribeUpdates();
    this.delegatedCoordinator?.removeRun(this);
    this.settlePendingCalls(reason);
    if (this.auxiliary) {
      // Ephemeral auxiliary session (`compaction` / `generate` / `title`): close once prompt settles.
      void this.promptSettled
        .catch(() => {})
        .finally(() => this.acpClient.closeSession(this.agySessionId));
    }
  }

  private detachHop(): StreamHop | null {
    const hop = this.hop;
    if (!hop) return null;
    this.hop = null;
    this.clearHopTimer(hop, "graceTimer");
    this.clearHopTimer(hop, "cancelFallbackTimer");
    this.clearHopTimer(hop, "delegatedBatchTimer");
    hop.unregisterSteer?.();
    hop.unregisterSteer = null;
    hop.abortSignal?.removeEventListener("abort", hop.onAbort);
    return hop;
  }

  private clearHopTimer(
    hop: StreamHop,
    key: "graceTimer" | "cancelFallbackTimer" | "delegatedBatchTimer",
  ): void {
    const timer = hop[key];
    if (timer) {
      clearTimeout(timer);
      hop[key] = null;
    }
  }

  private armCancelFallback(hop: StreamHop): void {
    if (hop.cancelFallbackTimer) return;
    hop.cancelFallbackTimer = setTimeout(() => {
      hop.cancelFallbackTimer = null;
      void this.finalizeRun("cancelled");
    }, this.cancelYieldTimeoutMs);
    hop.cancelFallbackTimer.unref?.();
  }

  private hasInFlightAcpTools(): boolean {
    for (const rec of this.emittedAcpTools.values()) {
      if (!rec.emittedResult) return true;
    }
    return false;
  }

  private async persistWatermark(): Promise<void> {
    if (this.auxiliary) return;
    await this.stateStore.set(this.sessionID, {
      agySessionId: this.agySessionId,
      cwd: this.cwd,
      syncedUserHashes: this.nextUserHashes,
      lastAssistantSignature: computeAssistantSignature(this.collectedAssistantText),
      lastModelId: this.modelId,
      lastThoughtLevel: this.thoughtLevel,
      lastMode: this.mode,
      lastSystemPromptHash: this.systemPromptHash,
      lastUpdatedAt: Date.now(),
    });
  }

  private safeEnqueue(hop: StreamHop, part: LanguageModelV3StreamPart): void {
    if (hop.streamCancelled) return;
    try {
      hop.controller.enqueue(part);
    } catch {
      hop.streamCancelled = true;
    }
  }

  private safeClose(hop: StreamHop): void {
    if (hop.streamCancelled) return;
    try {
      hop.controller.close();
    } catch {
      hop.streamCancelled = true;
    }
  }

  private closeOpenBlocks(hop: StreamHop): void {
    this.closeReasoning(hop);
    this.closeText(hop);
  }

  private closeReasoning(hop: StreamHop): void {
    if (hop.reasoningId) {
      this.safeEnqueue(hop, { type: "reasoning-end", id: hop.reasoningId });
      hop.reasoningId = null;
    }
  }

  private closeText(hop: StreamHop): void {
    if (hop.textId) {
      this.safeEnqueue(hop, { type: "text-end", id: hop.textId });
      hop.textId = null;
    }
  }

  private ensureHopToolCall(hop: StreamHop, callId: string, toolName: string, inputJson: string): void {
    if (hop.emittedToolCalls.has(callId)) return;
    hop.emittedToolCalls.add(callId);
    this.safeEnqueue(hop, {
      type: "tool-call",
      toolCallId: callId,
      toolName,
      input: inputJson,
      providerExecuted: true,
      dynamic: true,
      providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
    });
  }

  private emitAcpToolResult(
    hop: StreamHop,
    callId: string,
    toolName: string,
    result: string,
    isError = false,
  ): void {
    this.safeEnqueue(hop, {
      type: "tool-result",
      toolCallId: callId,
      toolName,
      result,
      ...(isError ? { isError: true } : {}),
      dynamic: true,
      providerMetadata: { [PROVIDER_ID]: { acpTool: true } },
    });
  }

  private onHopAbort(hop: StreamHop): void {
    if (this.hop !== hop || this.finalized) return;
    this.clearHopTimer(hop, "delegatedBatchTimer");
    this.settlePendingCalls("Turn aborted before delegated tool execution.");
    this.runAbortController.abort();
    this.armCancelFallback(hop);
  }

  private onSteerStateChange(
    hop: StreamHop,
    hasPendingSteer: boolean,
    hasUserSteer: boolean,
  ): void {
    if (this.softYieldTriggered || this.hop !== hop || this.finalized) return;
    hop.steerPending = hasPendingSteer;
    if (!hasPendingSteer) {
      this.clearHopTimer(hop, "graceTimer");
      return;
    }
    // Never auto-cancel a turn that launched native `agy` background subagents/workflows:
    // `agy acp` handles `session/cancel` with `kill_background_tasks=true`. Only explicit `Esc` cancels it.
    if (this.hasNativeAsyncWork) {
      this.clearHopTimer(hop, "graceTimer");
      return;
    }
    if (!this.hasInFlightAcpTools()) {
      this.triggerSoftYield(hop);
    } else if (!hasUserSteer) {
      this.clearHopTimer(hop, "graceTimer");
    } else if (this.config.steerToolGraceMs > 0 && !hop.graceTimer) {
      hop.graceTimer = setTimeout(() => {
        hop.graceTimer = null;
        if (
          hop.steerPending &&
          !this.hasNativeAsyncWork &&
          !this.softYieldTriggered &&
          this.hop === hop &&
          !this.finalized
        ) {
          this.triggerSoftYield(hop);
        }
      }, this.config.steerToolGraceMs);
      hop.graceTimer.unref?.();
    }
  }

  private triggerSoftYield(hop: StreamHop): void {
    if (this.softYieldTriggered || this.hop !== hop || this.finalized) return;
    this.softYieldTriggered = true;
    this.clearHopTimer(hop, "graceTimer");
    this.clearHopTimer(hop, "delegatedBatchTimer");
    this.settlePendingCalls("Turn yielded for steering before delegated tool execution.");
    void this.acpClient.cancel(this.agySessionId);
    this.armCancelFallback(hop);
  }

  private maybeYieldAtBoundary(hop: StreamHop): void {
    if (
      hop.steerPending &&
      !this.hasNativeAsyncWork &&
      !this.softYieldTriggered &&
      this.hop === hop &&
      !this.finalized &&
      !this.hasInFlightAcpTools()
    ) {
      this.triggerSoftYield(hop);
    }
  }

  private scheduleDelegatedYield(hop: StreamHop): void {
    if (this.hop !== hop || !this.canAcceptDelegatedCalls || this.queuedCalls.length === 0) return;
    if (this.delegatedBatchMs === 0) {
      this.yieldDelegatedTools();
      return;
    }
    if (hop.delegatedBatchTimer) return;
    hop.delegatedBatchTimer = setTimeout(() => {
      hop.delegatedBatchTimer = null;
      this.yieldDelegatedTools();
    }, this.delegatedBatchMs);
    hop.delegatedBatchTimer.unref?.();
  }

  private yieldDelegatedTools(): void {
    if (!this.canAcceptDelegatedCalls) return;
    const batch = this.queuedCalls.splice(0).filter((c) => !c.settled);
    if (batch.length === 0) return;

    const hop = this.detachHop();
    if (!hop) return;
    this.closeOpenBlocks(hop);

    // Close open providerExecuted tool calls in THIS hop before yielding so OpenCode never flags
    // `tool.result-missing`. Leave `emittedResult = false` so a later hop emits a paired call+result.
    for (const callId of hop.emittedToolCalls) {
      const rec = this.emittedAcpTools.get(callId);
      if (rec && !rec.emittedResult) {
        this.emitAcpToolResult(hop, callId, rec.name, "In progress");
      }
    }

    for (const call of batch) {
      this.awaitingResults.set(call.callId, call);
      this.safeEnqueue(hop, {
        type: "tool-call",
        toolCallId: call.callId,
        toolName: call.toolName,
        input: call.inputJson,
        providerExecuted: false,
      });
    }

    this.safeEnqueue(hop, {
      type: "finish",
      finishReason: { unified: "tool-calls", raw: "delegated_tool" },
      usage: emptyUsage(),
    });
    this.safeClose(hop);
  }

  private async finalizeRun(forcedStopReason?: string): Promise<void> {
    if (this.finalized) return;
    const hop = this.detachHop();
    if (!hop) return;
    this.teardown("Antigravity turn ended before delegated tool completed.");

    this.closeOpenBlocks(hop);

    const outcome = this.promptOutcome;
    if (this.forceAborted || (outcome && !outcome.ok && !this.softYieldTriggered)) {
      if (!this.forceAborted && hop.abortSignal?.aborted && this.sawAnyUpdate) {
        await this.persistWatermark().catch(() => {});
      }
      const err = outcome && !outcome.ok ? outcome.error : new Error("Antigravity turn aborted.");
      this.safeEnqueue(hop, { type: "error", error: err });
      this.safeClose(hop);
      return;
    }

    for (const callId of hop.emittedToolCalls) {
      const rec = this.emittedAcpTools.get(callId);
      if (rec && !rec.emittedResult) {
        rec.emittedResult = true;
        this.emitAcpToolResult(
          hop,
          callId,
          rec.name,
          this.softYieldTriggered ? "Cancelled for steering" : "Completed",
        );
      }
    }

    const rawUsage = outcome?.ok ? outcome.usage : undefined;
    const stopReason = forcedStopReason ?? (outcome?.ok ? outcome.stopReason : "cancelled");
    const latestUsage = extractUsage(rawUsage, {
      used: this.lastContextUsed,
      size: this.lastContextSize ?? this.contextLimit,
    });

    // Persist watermark BEFORE closing stream so the next turn resumes cleanly — unless the turn
    // was cancelled before any output/updates arrived (don't mark an unprocessed prompt as synced).
    const cancelledWithNoActivity =
      (hop.abortSignal?.aborted || stopReason === "cancelled") && !this.sawAnyUpdate;
    if (!cancelledWithNoActivity) {
      try {
        await this.persistWatermark();
      } catch {
        // Never crash or leave the stream dangling on transient storage write errors.
      }
    }

    this.safeEnqueue(hop, {
      type: "finish",
      finishReason: this.softYieldTriggered
        ? { unified: "stop", raw: "steer_yield" }
        : mapStopReason(stopReason),
      usage: latestUsage,
    });
    this.safeClose(hop);
  }

  private completeAcpToolIfTerminal(
    hop: StreamHop,
    callId: string,
    status: string | null | undefined,
    content: unknown,
    rawOutput: unknown,
  ): void {
    if (status !== "completed" && status !== "failed") return;
    const rec = this.emittedAcpTools.get(callId);
    if (rec && !rec.emittedResult) {
      this.ensureHopToolCall(hop, callId, rec.name, rec.inputJson);
      rec.emittedResult = true;
      const outText =
        formatToolCallContent(content) ||
        formatToolCallContent(rawOutput) ||
        (status === "failed" ? "Tool failed" : "Done");
      this.emitAcpToolResult(hop, callId, rec.name, outText, status === "failed");
    }
    this.maybeYieldAtBoundary(hop);
  }

  private handleNotification(hop: StreamHop, notification: SessionNotification): void {
    if (this.hop !== hop || this.finalized) return;
    const update = notification.update;
    if (!update || typeof update !== "object") return;
    this.sawAnyUpdate = true;

    switch (update.sessionUpdate) {
      case "agent_thought_chunk": {
        const chunkText = update.content?.type === "text" ? update.content.text : "";
        if (!chunkText) break;
        this.closeText(hop);
        if (!hop.reasoningId) {
          hop.reasoningId = `reasoning-${++hop.partCounter}`;
          this.safeEnqueue(hop, { type: "reasoning-start", id: hop.reasoningId });
        }
        this.safeEnqueue(hop, { type: "reasoning-delta", id: hop.reasoningId, delta: chunkText });
        break;
      }

      case "agent_message_chunk": {
        const chunkText = update.content?.type === "text" ? update.content.text : "";
        if (!chunkText) break;
        this.closeReasoning(hop);
        if (!hop.textId) {
          // Separate distinct text blocks (split by tool calls, reasoning, or delegated hops)
          // with "\n" to match `sync.ts`'s `extractAssistantText()` joining semantics.
          if (this.collectedAssistantText.length > 0) {
            this.collectedAssistantText += "\n";
          }
          hop.textId = `text-${++hop.partCounter}`;
          this.safeEnqueue(hop, { type: "text-start", id: hop.textId });
        }
        this.collectedAssistantText += chunkText;
        this.safeEnqueue(hop, { type: "text-delta", id: hop.textId, delta: chunkText });
        break;
      }

      case "tool_call": {
        const callId = update.toolCallId;
        if (
          this.delegatedCoordinator &&
          isDelegatedAcpToolNotification(update, this.delegatedNamesLower)
        ) {
          this.suppressedAcpToolIds.add(callId);
          break;
        }

        this.closeOpenBlocks(hop);
        const toolName = update.title || update.kind || "antigravity_tool";
        if (NATIVE_AGY_ASYNC_TOOL_RE.test(toolName.trim())) {
          this.hasNativeAsyncWork = true;
          this.clearHopTimer(hop, "graceTimer");
        }
        const inputJson = safeJsonInput(update.rawInput);
        if (!this.emittedAcpTools.has(callId)) {
          this.emittedAcpTools.set(callId, { name: toolName, inputJson, emittedResult: false });
        }
        this.ensureHopToolCall(hop, callId, toolName, inputJson);
        this.completeAcpToolIfTerminal(hop, callId, update.status, update.content, update.rawOutput);
        break;
      }

      case "tool_call_update": {
        const callId = update.toolCallId;
        if (this.suppressedAcpToolIds.has(callId)) break;
        if (update.status !== "completed" && update.status !== "failed") break;
        this.closeOpenBlocks(hop);
        if (!this.emittedAcpTools.has(callId)) {
          this.emittedAcpTools.set(callId, {
            name: update.title ?? "antigravity_tool",
            inputJson: "{}",
            emittedResult: false,
          });
        }
        this.completeAcpToolIfTerminal(hop, callId, update.status, update.content, update.rawOutput);
        break;
      }

      case "usage_update": {
        if (typeof update.used === "number" && Number.isFinite(update.used) && update.used > 0) {
          this.lastContextUsed = update.used;
        }
        if (typeof update.size === "number" && Number.isFinite(update.size) && update.size > 0) {
          this.lastContextSize = update.size;
        }
        break;
      }

      default:
        break;
    }
  }
}
