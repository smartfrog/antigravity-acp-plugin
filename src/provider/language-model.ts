import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3FinishReason,
  LanguageModelV3GenerateResult,
  LanguageModelV3StreamResult,
  LanguageModelV3Usage,
} from "@ai-sdk/provider";
import type { McpServer } from "@agentclientprotocol/sdk";
import type { AcpClientManager, RawSessionResponse } from "../acp/client.js";
import { PROVIDER_ID, type PluginConfig } from "../config.js";
import {
  extractDelegatedToolResults,
  type DelegatedToolCoordinator,
} from "../context/delegated-tools.js";
import { buildAcpPromptBlocks, type TempAttachmentStore } from "../context/serializer.js";
import type { SteerCoordinator } from "../context/steer.js";
import {
  hashSystemPrompt,
  INLINE_DELTA_MAX_CHARS,
  planContextSync,
  type SyncedSessionState,
} from "../context/sync.js";
import { ActiveTurnRun } from "./turn-run.js";
import { emptyUsage } from "./usage.js";

export interface SessionTurnMetadata {
  readonly sessionID: string;
  readonly agent?: string;
  readonly variant?: string;
  readonly cwd: string;
  /** True for auxiliary requests (`compaction`, `generate`, `title`) isolated from primary session state. */
  readonly auxiliary?: boolean;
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
    const assertNotAborted = (msg: string) => {
      if (options.abortSignal?.aborted) throw new Error(msg);
    };
    assertNotAborted("Aborted before Antigravity turn started.");

    const meta = this.deps.getTurnMetadata(options);
    const { acpClient, config, stateStore, tempStore, delegatedCoordinator } = this.deps;
    const isAuxiliary = Boolean(meta.auxiliary);

    // Continuation hop: check if OpenCode is returning results for a delegated client-executed tool
    // (`shell`, `subagent`, etc.) whose underlying `agy` `session/prompt` is still suspended.
    if (!isAuxiliary) {
      const existingRun = delegatedCoordinator?.getRun(meta.sessionID);
      if (existingRun && !existingRun.finalized) {
        if (existingRun.awaitingResults.size > 0) {
          const extracted = extractDelegatedToolResults(
            options.prompt,
            existingRun.awaitingResults,
          );
          if (extracted) {
            delegatedCoordinator!.resolveAwaitedCalls(existingRun, extracted, options.prompt);
            return { stream: existingRun.attachStream(options.abortSignal) };
          }
        }
        // Orphaned, diverged, or MCP-timed-out run: clean up and fall through to `planContextSync`
        // so any completed tool output or trailing user messages are delivered cleanly via delta/handoff.
        await delegatedCoordinator!.abortRun(meta.sessionID);
      }
    }

    // Cap handoff budget to ~60% of the target model's context window (leaving headroom for new turns).
    const modelMaxHandoffChars =
      this.deps.contextLimit && this.deps.contextLimit > 0
        ? Math.floor(this.deps.contextLimit * 0.6 * 4)
        : config.handoffMaxChars;
    const effectiveMaxChars = Math.min(config.handoffMaxChars, modelMaxHandoffChars);
    const inlineMaxChars = Math.min(INLINE_DELTA_MAX_CHARS, effectiveMaxChars);

    const existingState = isAuxiliary ? undefined : await stateStore.get(meta.sessionID);
    assertNotAborted("Aborted before Antigravity turn started.");

    const mcpServers = isAuxiliary ? [] : await this.deps.getMcpServers(meta.sessionID);
    // Place OpenCode's agent system prompt BEFORE the plugin's ACP/MCP tool-routing note so
    // the ACP tool directive retains recency when both `forwardSystemPrompt` and `tools` are enabled.
    // Auxiliary calls (`compaction`/`generate`) always need their OpenCode system instructions.
    const openCodeSystemPrompt =
      isAuxiliary || config.forwardSystemPrompt
        ? extractOpenCodeSystemPrompt(options.prompt)
        : undefined;
    const baseSystemPromptAppend = joinSystemPromptParts(
      openCodeSystemPrompt,
      isAuxiliary ? undefined : this.deps.getSystemPromptAppend(meta.sessionID),
    );
    const systemPromptHash = hashSystemPrompt(baseSystemPromptAppend);

    const runtimeNotice =
      !isAuxiliary && systemPromptHash && existingState?.lastSystemPromptHash !== systemPromptHash
        ? `<opencode_runtime_update>\n${baseSystemPromptAppend!.trim()}\n</opencode_runtime_update>`
        : "";

    // Reserve `runtimeNotice` size from inline delta budget so combined prompt stays under agy's ~191KB limit.
    const syncBudget = {
      maxChars: effectiveMaxChars,
      inlineMaxChars: Math.max(4_000, inlineMaxChars - runtimeNotice.length - 4),
    };
    const syncPlan = planContextSync(options.prompt, existingState, syncBudget);

    const openFreshSession = async (handoffContext?: string): Promise<RawSessionResponse> =>
      acpClient.newSession({
        cwd: meta.cwd,
        mcpServers,
        systemPromptAppend: joinSystemPromptParts(baseSystemPromptAppend, handoffContext),
      });

    const openFullHandoffSession = (): Promise<RawSessionResponse> => {
      const full = planContextSync(options.prompt, undefined, syncBudget);
      return openFreshSession(full.kind === "handoff-new" ? full.contextPrefix : undefined);
    };

    // Resolve or open the ACP session.
    // `handoff-new` passes prior history via `systemPrompt.append` on `session/new` to bypass
    // `agy`'s ~191KB user-turn truncation limit and keep the handoff prompt-cached.
    let sessionResponse: RawSessionResponse;
    let agySessionId: string;
    let isFreshSession = false;
    let promptContextBlock = "";

    const forceHandoffForOversizedNotice =
      runtimeNotice.length > inlineMaxChars &&
      (syncPlan.kind === "resume-clean" || syncPlan.kind === "resume-delta");

    if (syncPlan.kind === "clean-new" || syncPlan.kind === "handoff-new" || forceHandoffForOversizedNotice) {
      const prevId =
        syncPlan.kind === "handoff-new"
          ? syncPlan.previousAgySessionId
          : syncPlan.kind === "resume-clean" || syncPlan.kind === "resume-delta"
            ? syncPlan.agySessionId
            : undefined;
      if (prevId) {
        await acpClient.closeSession(prevId);
      }
      sessionResponse = forceHandoffForOversizedNotice
        ? await openFullHandoffSession()
        : await openFreshSession(syncPlan.kind === "handoff-new" ? syncPlan.contextPrefix : undefined);
      agySessionId = sessionResponse.sessionId;
      isFreshSession = true;
    } else {
      agySessionId = syncPlan.agySessionId;
      try {
        sessionResponse = await acpClient.resumeSession({
          sessionId: agySessionId,
          cwd: meta.cwd,
          mcpServers,
        });
        if (syncPlan.kind === "resume-delta") {
          promptContextBlock = syncPlan.contextPrefix;
        }
      } catch {
        sessionResponse = await openFullHandoffSession();
        agySessionId = sessionResponse.sessionId;
        isFreshSession = true;
      }
    }

    assertNotAborted("Aborted before Antigravity prompt dispatched.");

    // Reconcile model, thinking level, and mode (`plan` <-> `default`) against the LIVE
    // `configOptions` returned by `session/new` or `session/resume`. `agy acp` resets all three
    // to server defaults when a session is resumed in a freshly restarted `agy` process (e.g.
    // after `idleTimeout` or `opencode service restart`), and switching `model` also resets
    // `thought_level` to the new model's default.
    const thoughtLevel = meta.variant;
    const desiredMode: "plan" | "default" = meta.agent === "plan" ? "plan" : "default";

    let liveOptions = sessionResponse.configOptions ?? undefined;
    let modelChangedWithoutLiveOptions = false;

    const liveModel = readConfigOptionValue(liveOptions, "model");
    const shouldSetModel =
      liveModel !== undefined
        ? liveModel !== this.modelId
        : isFreshSession || existingState?.lastModelId !== this.modelId;
    if (shouldSetModel) {
      const updated = await acpClient.setConfigOption(agySessionId, "model", this.modelId);
      if (updated?.configOptions && updated.configOptions.length > 0) {
        liveOptions = updated.configOptions;
      } else {
        modelChangedWithoutLiveOptions = true;
      }
    }

    if (thoughtLevel) {
      const liveThoughtLevel = readConfigOptionValue(liveOptions, "thought_level");
      const shouldSetThought =
        modelChangedWithoutLiveOptions ||
        (liveThoughtLevel !== undefined
          ? liveThoughtLevel !== thoughtLevel
          : isFreshSession || existingState?.lastThoughtLevel !== thoughtLevel);
      if (shouldSetThought) {
        const updated = await acpClient.setConfigOption(agySessionId, "thought_level", thoughtLevel);
        if (updated?.configOptions && updated.configOptions.length > 0) {
          liveOptions = updated.configOptions;
        }
      }
    }

    if (!isAuxiliary) {
      const liveMode =
        readConfigOptionValue(liveOptions, "mode") ?? sessionResponse.modes?.currentModeId;
      const shouldSetMode =
        liveMode !== undefined
          ? liveMode !== desiredMode
          : (isFreshSession && desiredMode === "plan") ||
            (!isFreshSession && (existingState?.lastMode ?? "default") !== desiredMode);
      if (shouldSetMode) {
        await acpClient.setConfigOption(agySessionId, "mode", desiredMode);
      }
    }

    if (!isFreshSession && runtimeNotice) {
      promptContextBlock = promptContextBlock
        ? `${runtimeNotice}\n\n${promptContextBlock}`
        : runtimeNotice;
    }

    assertNotAborted("Aborted before Antigravity prompt dispatched.");

    const promptBlocks = buildAcpPromptBlocks(
      syncPlan.currentMessage,
      promptContextBlock,
      tempStore,
    );

    const run = new ActiveTurnRun({
      sessionID: meta.sessionID,
      agySessionId,
      cwd: meta.cwd,
      modelId: this.modelId,
      thoughtLevel,
      mode: desiredMode,
      systemPromptHash,
      nextUserHashes: syncPlan.nextUserHashes,
      contextLimit: this.deps.contextLimit,
      auxiliary: isAuxiliary,
      config,
      acpClient,
      stateStore,
      steerCoordinator: this.deps.steerCoordinator,
      delegatedCoordinator,
      cancelYieldTimeoutMs: this.deps.cancelYieldTimeoutMs,
      delegatedBatchMs: this.deps.delegatedBatchMs,
    });

    run.start(promptBlocks);
    return { stream: run.attachStream(options.abortSignal) };
  }

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const { stream } = await this.doStream(options);
    const reader = stream.getReader();

    let currentText = "";
    let currentReasoning = "";
    let finishReason: LanguageModelV3FinishReason = { unified: "stop", raw: undefined };
    let usage: LanguageModelV3Usage = emptyUsage();
    const content: LanguageModelV3Content[] = [];

    const flushText = () => {
      if (currentText) {
        content.push({ type: "text", text: currentText });
        currentText = "";
      }
    };
    const flushReasoning = () => {
      if (currentReasoning) {
        content.push({ type: "reasoning", text: currentReasoning });
        currentReasoning = "";
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        switch (value.type) {
          case "text-delta":
            flushReasoning();
            currentText += value.delta;
            break;
          case "text-end":
            flushText();
            break;
          case "reasoning-delta":
            flushText();
            currentReasoning += value.delta;
            break;
          case "reasoning-end":
            flushReasoning();
            break;
          case "tool-call":
          case "tool-result":
            flushReasoning();
            flushText();
            content.push(value);
            break;
          case "finish":
            finishReason = value.finishReason;
            usage = value.usage;
            break;
          case "error":
            throw value.error instanceof Error ? value.error : new Error(String(value.error));
          default:
            break;
        }
      }
    } finally {
      try {
        await reader.cancel();
      } catch {
        // Ignore already-closed stream
      }
      reader.releaseLock();
    }

    flushReasoning();
    flushText();
    return { content, finishReason, usage, warnings: [] };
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

function readConfigOptionValue(
  configOptions: ReadonlyArray<{ id: string; currentValue?: unknown }> | undefined,
  id: string,
): string | undefined {
  const opt = configOptions?.find((c) => c.id === id);
  return typeof opt?.currentValue === "string" ? opt.currentValue : undefined;
}
