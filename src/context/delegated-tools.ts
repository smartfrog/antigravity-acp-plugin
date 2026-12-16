import type { LanguageModelV3Prompt } from "@ai-sdk/provider";
import type { SessionNotification } from "@agentclientprotocol/sdk";
import { hashUserMessage } from "./sync.js";

export interface DelegatedToolOutcome {
  readonly content: string;
  readonly isError?: boolean;
}

export interface PendingDelegatedCall {
  readonly callId: string;
  readonly toolName: string;
  readonly inputJson: string;
  readonly resolveMcp: (outcome: DelegatedToolOutcome) => void;
  readonly signal: AbortSignal;
  settled: boolean;
  cleanupAbort?: () => void;
}

export interface RawAcpUsageLike {
  readonly inputTokens?: number;
  readonly outputTokens?: number;
  readonly totalTokens?: number;
  readonly cachedReadTokens?: number;
  readonly cachedWriteTokens?: number;
  readonly thoughtTokens?: number;
}

export type PromptRunOutcome =
  | { readonly ok: true; readonly stopReason?: string; readonly usage?: RawAcpUsageLike }
  | { readonly ok: false; readonly error: unknown };

export interface ActiveDelegatedRun {
  readonly sessionID: string;
  readonly agySessionId: string;
  readonly cwd: string;
  readonly modelId: string;
  readonly thoughtLevel?: string;
  readonly systemPromptHash?: string;
  nextUserHashes: readonly string[];

  readonly runAbortController: AbortController;
  unsubscribeUpdates: () => void;
  promptSettled: Promise<void>;

  collectedAssistantText: string;
  lastContextUsed?: number;
  lastContextSize?: number;
  sawAnyUpdate: boolean;
  softYieldTriggered: boolean;
  finalized: boolean;
  promptOutcome?: PromptRunOutcome;

  readonly bufferedUpdates: SessionNotification[];
  readonly suppressedAcpToolIds: Set<string>;
  readonly inFlightAcpTools: Set<string>;
  readonly emittedAcpTools: Map<
    string,
    { name: string; inputJson: string; emittedResult: boolean }
  >;

  readonly queuedCalls: PendingDelegatedCall[];
  readonly awaitingResults: Map<string, PendingDelegatedCall>;

  onUpdate?: (notification: SessionNotification) => void;
  onDelegatedCallsAvailable?: () => void;
  onPromptSettled?: () => void;
}

export interface ExtractedDelegatedResults {
  readonly matched: Map<string, DelegatedToolOutcome>;
  readonly trailingUserNotes: readonly string[];
}

/**
 * Formats an AI SDK v3 `LanguageModelV3ToolResultPart["output"]` value into plain text + error flag
 * suitable for returning to `agy` as an MCP `tools/call` response.
 */
export function formatAiSdkToolOutput(output: unknown): DelegatedToolOutcome {
  if (output == null) return { content: "" };
  if (typeof output === "string") return { content: output };

  if (typeof output === "object" && "type" in output) {
    const typed = output as { type: string; value?: unknown; reason?: string };
    switch (typed.type) {
      case "text":
        return { content: String(typed.value ?? "") };
      case "error-text":
        return { content: String(typed.value ?? "Tool failed"), isError: true };
      case "json":
        return { content: safeJsonStringify(typed.value) };
      case "error-json":
        return { content: safeJsonStringify(typed.value), isError: true };
      case "execution-denied":
        return {
          content: typed.reason
            ? `Tool execution denied: ${typed.reason}`
            : "Tool execution denied by user.",
          isError: true,
        };
      case "content":
        if (Array.isArray(typed.value)) {
          const pieces: string[] = [];
          for (const item of typed.value) {
            if (item && typeof item === "object") {
              const obj = item as { type?: string; text?: string; mediaType?: string };
              if (obj.type === "text" && typeof obj.text === "string") {
                pieces.push(obj.text);
              } else if (obj.type) {
                pieces.push(`[${obj.type}${obj.mediaType ? ` (${obj.mediaType})` : ""}]`);
              }
            }
          }
          return { content: pieces.join("\n") };
        }
        break;
      default:
        break;
    }
  }

  return { content: safeJsonStringify(output) };
}

function safeJsonStringify(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

/**
 * Computes deterministic hashes for every `user` message in a prompt (matching `sync.ts`).
 */
export function collectPromptUserHashes(prompt: LanguageModelV3Prompt): string[] {
  const hashes: string[] = [];
  for (const msg of prompt) {
    if (msg.role === "user") {
      hashes.push(hashUserMessage(msg));
    }
  }
  return hashes;
}

/**
 * Checks whether an ACP `tool_call` notification from `agy` represents one of our delegated
 * OpenCode MCP tools (e.g. `opencode:shell`, `mcp__opencode__shell`, or lazy `call_mcp_tool`
 * targeting ServerName="opencode", ToolName="shell") so we can suppress the duplicate
 * `providerExecuted: true` widget and let OpenCode render its own native client-executed widget.
 */
export function isDelegatedAcpToolNotification(
  update: { title?: string | null; rawInput?: unknown },
  delegatedToolNamesLower: ReadonlySet<string>,
): boolean {
  if (delegatedToolNamesLower.size === 0) return false;

  // 1. Check `call_mcp_tool` structured input: { ServerName: "opencode", ToolName: "shell", ... }
  if (update.rawInput && typeof update.rawInput === "object") {
    const obj = update.rawInput as Record<string, unknown>;
    const serverName = obj.ServerName ?? obj.serverName ?? obj.server;
    const toolName = obj.ToolName ?? obj.toolName ?? obj.tool ?? obj.name;
    if (
      typeof serverName === "string" &&
      serverName.toLowerCase() === "opencode" &&
      typeof toolName === "string" &&
      delegatedToolNamesLower.has(toolName.toLowerCase())
    ) {
      return true;
    }
  }

  // 2. Check ACP tool title (`shell`, `opencode:shell`, `mcp__opencode__shell`, `opencode/shell`, etc.)
  const title = typeof update.title === "string" ? update.title.trim().toLowerCase() : "";
  if (!title) return false;

  if (delegatedToolNamesLower.has(title)) return true;

  for (const name of delegatedToolNamesLower) {
    if (
      title === `opencode:${name}` ||
      title === `opencode/${name}` ||
      title === `opencode.${name}` ||
      title === `opencode_${name}` ||
      title === `mcp__opencode__${name}` ||
      title === `mcp_opencode_${name}` ||
      title.startsWith(`opencode:${name} `) ||
      title.startsWith(`opencode/${name} `) ||
      title.startsWith(`mcp__opencode__${name} `)
    ) {
      return true;
    }
  }

  return false;
}

/**
 * Scans the tail of an OpenCode `LanguageModelV3Prompt` to extract `role: "tool"` results
 * answering any of `awaitingCallIds`, plus any trailing `role: "user"` messages injected
 * right after the tool (such as OpenCode's `Ctrl+B` background notice or a mid-tool steer).
 *
 * Returns `null` if none of `awaitingCallIds` appear after the matching assistant message
 * (indicating the previous delegated turn was aborted/reverted and must not be resumed).
 */
export function extractDelegatedToolResults(
  prompt: LanguageModelV3Prompt,
  awaitingCallIds: ReadonlySet<string>,
): ExtractedDelegatedResults | null {
  if (awaitingCallIds.size === 0) return null;

  // Find the most recent assistant message that contains one of our delegated toolCallIds.
  let assistantIdx = -1;
  for (let i = prompt.length - 1; i >= 0; i--) {
    const msg = prompt[i]!;
    if (msg.role === "assistant") {
      const hasMatch = msg.content.some(
        (part) => part.type === "tool-call" && awaitingCallIds.has(part.toolCallId),
      );
      if (hasMatch) {
        assistantIdx = i;
        break;
      }
      // If we hit a newer assistant message that does not contain our awaited calls,
      // the conversation has already moved past our suspended turn.
      return null;
    }
  }

  if (assistantIdx === -1) return null;

  const matched = new Map<string, DelegatedToolOutcome>();
  const trailingUserNotes: string[] = [];

  for (let i = assistantIdx + 1; i < prompt.length; i++) {
    const msg = prompt[i]!;
    if (msg.role === "tool") {
      for (const part of msg.content) {
        if (part.type === "tool-result" && awaitingCallIds.has(part.toolCallId)) {
          matched.set(part.toolCallId, formatAiSdkToolOutput(part.output));
        }
      }
    } else if (msg.role === "user") {
      const texts: string[] = [];
      for (const part of msg.content) {
        if (part.type === "text" && part.text.trim()) {
          texts.push(part.text.trim());
        }
      }
      if (texts.length > 0) {
        trailingUserNotes.push(texts.join("\n"));
      }
    }
  }

  if (matched.size === 0) return null;
  return { matched, trailingUserNotes };
}

/**
 * Coordinates delegated client-executed tools (`shell`, `subagent`, etc.) between:
 * - `HttpMcpBridge` (which receives `tools/call` from `agy` and awaits its HTTP response), and
 * - `AntigravityLanguageModel.doStream()` (which yields `{ type: "tool-call", providerExecuted: false }`
 *   to OpenCode's native `SessionRunner`, then resolves the suspended MCP response on the next
 *   `doStream()` hop with OpenCode's `role: "tool"` result — enabling native live output and `Ctrl+B`).
 */
export class DelegatedToolCoordinator {
  private readonly activeRuns = new Map<string, ActiveDelegatedRun>();
  private callCounter = 0;

  getRun(sessionID: string): ActiveDelegatedRun | undefined {
    return this.activeRuns.get(sessionID);
  }

  hasActiveRun(sessionID: string): boolean {
    const run = this.activeRuns.get(sessionID);
    return run !== undefined && !run.finalized;
  }

  /**
   * Scans the tail of `prompt` for `role: "tool"` results whose `toolCallId` matches one of
   * our globally unique suspended delegated calls (`oc-del-*`), returning the owning `sessionID`.
   */
  findSessionByAwaitingToolResults(prompt: LanguageModelV3Prompt): string | undefined {
    for (const [sessionID, run] of this.activeRuns.entries()) {
      if (run.finalized || run.awaitingResults.size === 0) continue;
      const extracted = extractDelegatedToolResults(prompt, new Set(run.awaitingResults.keys()));
      if (extracted) {
        return sessionID;
      }
    }
    return undefined;
  }

  registerRun(run: ActiveDelegatedRun): void {
    this.activeRuns.set(run.sessionID, run);
  }

  removeRun(sessionID: string, run: ActiveDelegatedRun): void {
    if (this.activeRuns.get(sessionID) === run) {
      this.activeRuns.delete(sessionID);
    }
  }

  /**
   * Called by `HttpMcpBridge` when `agy` invokes a delegated tool (e.g. `shell` or `subagent`).
   * Suspends the MCP HTTP response until OpenCode executes the tool natively and returns
   * the `tool-result` on the follow-up `doStream()` hop.
   */
  delegateToolCall(
    sessionID: string,
    toolName: string,
    args: Record<string, unknown>,
    signal: AbortSignal,
  ): Promise<DelegatedToolOutcome> {
    const run = this.activeRuns.get(sessionID);
    if (!run || run.finalized) {
      return Promise.resolve({
        content: `No active Antigravity turn to delegate tool "${toolName}".`,
        isError: true,
      });
    }

    if (signal.aborted) {
      return Promise.resolve({
        content: `Delegated tool "${toolName}" aborted before execution.`,
        isError: true,
      });
    }

    const callId = `oc-del-${++this.callCounter}-${Date.now().toString(36)}`;
    let inputJson = "{}";
    try {
      inputJson = JSON.stringify(args ?? {});
    } catch {
      inputJson = "{}";
    }

    return new Promise<DelegatedToolOutcome>((resolve) => {
      const pending: PendingDelegatedCall = {
        callId,
        toolName,
        inputJson,
        signal,
        settled: false,
        resolveMcp: (outcome) => {
          if (pending.settled) return;
          pending.settled = true;
          pending.cleanupAbort?.();
          pending.cleanupAbort = undefined;
          resolve(outcome);
        },
      };

      const onAbort = () => {
        if (pending.settled) return;
        // Remove from queues so we don't emit an already-timed-out MCP request.
        const qIdx = run.queuedCalls.indexOf(pending);
        if (qIdx >= 0) run.queuedCalls.splice(qIdx, 1);
        run.awaitingResults.delete(callId);
        pending.resolveMcp({
          content:
            `OpenCode tool "${toolName}" exceeded the synchronous MCP wait window while still running in the foreground. ` +
            `For long-running commands, pass timeout <= 120000 or ask the user to press Ctrl+B to move it to the background.`,
          isError: true,
        });
      };

      signal.addEventListener("abort", onAbort, { once: true });
      pending.cleanupAbort = () => {
        signal.removeEventListener("abort", onAbort);
      };

      run.queuedCalls.push(pending);
      run.onDelegatedCallsAvailable?.();
    });
  }

  /**
   * Resolves all pending delegated tool calls on `run` matching `extracted.matched` and returns
   * `true` if `run` should resume streaming. Appends any trailing user/synthetic notices (e.g.
   * OpenCode's `Ctrl+B` background notification) to the last resolved MCP tool response so
   * `agy` sees them immediately.
   */
  resolveAwaitedCalls(
    run: ActiveDelegatedRun,
    extracted: ExtractedDelegatedResults,
    updatedPrompt: LanguageModelV3Prompt,
  ): void {
    run.nextUserHashes = collectPromptUserHashes(updatedPrompt);

    const trailingNoteBlock =
      extracted.trailingUserNotes.length > 0
        ? `\n\n[OpenCode session notice]\n${extracted.trailingUserNotes.join("\n\n")}`
        : "";

    const entries = [...run.awaitingResults.entries()];
    run.awaitingResults.clear();

    for (let i = 0; i < entries.length; i++) {
      const [callId, pending] = entries[i]!;
      const outcome = extracted.matched.get(callId);
      const isLast = i === entries.length - 1;
      if (outcome) {
        pending.resolveMcp({
          content: isLast && trailingNoteBlock ? `${outcome.content}${trailingNoteBlock}` : outcome.content,
          isError: outcome.isError,
        });
      } else {
        pending.resolveMcp({
          content:
            `Tool "${pending.toolName}" did not return a result.` +
            (isLast ? trailingNoteBlock : ""),
          isError: true,
        });
      }
    }
  }

  /**
   * Cleanly aborts an orphaned or cancelled suspended run: resolves every suspended MCP call
   * with an error, signals `session/cancel` via `runAbortController`, and awaits settlement
   * with a bounded timeout.
   */
  async abortRun(
    sessionID: string,
    reason = "Delegated tool execution was cancelled before returning to Antigravity.",
    settleTimeoutMs = 3_000,
  ): Promise<void> {
    const run = this.activeRuns.get(sessionID);
    if (!run) return;
    this.activeRuns.delete(sessionID);
    run.finalized = true;
    run.onUpdate = undefined;
    run.onDelegatedCallsAvailable = undefined;
    run.onPromptSettled = undefined;
    run.unsubscribeUpdates();

    for (const pending of run.queuedCalls.splice(0)) {
      pending.resolveMcp({ content: reason, isError: true });
    }
    for (const pending of run.awaitingResults.values()) {
      pending.resolveMcp({ content: reason, isError: true });
    }
    run.awaitingResults.clear();

    if (!run.promptOutcome) {
      run.runAbortController.abort();
      await Promise.race([
        run.promptSettled.catch(() => {}),
        new Promise<void>((resolve) => {
          const timer = setTimeout(resolve, settleTimeoutMs);
          timer.unref?.();
        }),
      ]);
    }
  }

  async dispose(): Promise<void> {
    const sessionIds = [...this.activeRuns.keys()];
    await Promise.all(
      sessionIds.map((id) =>
        this.abortRun(id, "Antigravity ACP plugin is shutting down.", 1_000),
      ),
    );
  }
}
