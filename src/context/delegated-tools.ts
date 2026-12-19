import type { LanguageModelV3Prompt } from "@ai-sdk/provider";
import {
  formatAiSdkToolOutput,
  safeJsonInput,
  type FormattedToolOutcome,
} from "../utils/text.js";
import { hashUserMessage } from "./sync.js";
import type { ActiveTurnRun } from "../provider/turn-run.js";

export type DelegatedToolOutcome = FormattedToolOutcome;

export interface PendingDelegatedCall {
  readonly callId: string;
  readonly toolName: string;
  readonly inputJson: string;
  readonly resolveMcp: (outcome: DelegatedToolOutcome) => void;
  settled: boolean;
}

export interface ExtractedDelegatedResults {
  readonly matched: Map<string, DelegatedToolOutcome>;
  readonly trailingUserNotes: readonly string[];
}

const NATIVE_ACP_TOOL_KINDS = new Set([
  "execute",
  "edit",
  "delete",
  "move",
  "read",
  "search",
  "fetch",
]);

const OPENCODE_MCP_SERVER_RE = /^opencode(?:_[0-9a-f]{6,16})?$/i;
const OPENCODE_MCP_PREFIX_RE = /^(?:mcp[_-]+)?opencode(?:_[0-9a-f]{6,16})?[:/_-]+(\S+)/i;

function isOpenCodeMcpServerName(name: string): boolean {
  return OPENCODE_MCP_SERVER_RE.test(name.trim());
}

function readMcpRawInput(rawInput: unknown): { serverName?: string; toolName?: string } {
  if (!rawInput || typeof rawInput !== "object" || Array.isArray(rawInput)) return {};
  const obj = rawInput as Record<string, unknown>;
  // Require explicit MCP ServerName/ToolName pairing so a native tool's arbitrary `server`
  // argument can never masquerade as a bridged OpenCode MCP call.
  const server = obj.ServerName ?? obj.serverName;
  const tool = obj.ToolName ?? obj.toolName;
  if (typeof server !== "string" || !server.trim() || typeof tool !== "string" || !tool.trim()) {
    return {};
  }
  return { serverName: server.trim(), toolName: tool.trim() };
}

/**
 * Returns true if an ACP tool call (from `session/request_permission`) targets our bridged
 * `opencode` MCP server (including `agy`'s per-session suffixed `opencode_<hash>` names).
 *
 * Strictly rejects native filesystem/execute kinds and requires start-anchored prefixes so
 * native tool titles mentioning `opencode` in a file path (e.g. `Edit opencode.json`) never match.
 */
export function isOpenCodeMcpToolCall(update: {
  kind?: string | null;
  title?: string | null;
  rawInput?: unknown;
}): boolean {
  if (typeof update.kind === "string" && NATIVE_ACP_TOOL_KINDS.has(update.kind.toLowerCase())) {
    return false;
  }
  const { serverName } = readMcpRawInput(update.rawInput);
  if (serverName) {
    return isOpenCodeMcpServerName(serverName);
  }
  const title = typeof update.title === "string" ? update.title.trim() : "";
  return OPENCODE_MCP_PREFIX_RE.test(title);
}

/**
 * Checks whether an ACP `tool_call` notification from `agy` represents one of our delegated
 * OpenCode MCP tools (`shell`, `subagent`, etc.) so we can suppress the duplicate
 * `providerExecuted: true` widget and let OpenCode render its native client-executed widget.
 */
export function isDelegatedAcpToolNotification(
  update: { kind?: string | null; title?: string | null; rawInput?: unknown },
  delegatedToolNamesLower: ReadonlySet<string>,
): boolean {
  if (delegatedToolNamesLower.size === 0) return false;

  // Check explicit MCP `ServerName` + `ToolName` pairing FIRST: `agy acp` may emit `kind: "execute"`
  // on `MCP Tool shell`, so checking `rawInput` before `NATIVE_ACP_TOOL_KINDS` prevents duplicate widgets.
  const { serverName, toolName } = readMcpRawInput(update.rawInput);
  if (serverName) {
    if (!isOpenCodeMcpServerName(serverName)) return false;
    return Boolean(toolName && delegatedToolNamesLower.has(toolName.toLowerCase()));
  }

  if (typeof update.kind === "string" && NATIVE_ACP_TOOL_KINDS.has(update.kind.toLowerCase())) {
    return false;
  }

  const title = typeof update.title === "string" ? update.title.trim().toLowerCase() : "";
  if (!title) return false;

  if (delegatedToolNamesLower.has(title)) return true;

  const prefixMatch = OPENCODE_MCP_PREFIX_RE.exec(title);
  if (prefixMatch?.[1] && delegatedToolNamesLower.has(prefixMatch[1].toLowerCase())) {
    return true;
  }

  if (title.startsWith("mcp tool ")) {
    const rest = title.slice("mcp tool ".length);
    const name = rest.split(/\s+/)[0] ?? "";
    if (delegatedToolNamesLower.has(name)) {
      return true;
    }
  }

  return false;
}

/**
 * Scans the tail of an OpenCode `LanguageModelV3Prompt` to extract `role: "tool"` results
 * answering any of `awaitingCallIds`, plus any trailing `role: "user"` messages injected
 * right after the tool (such as OpenCode's `Ctrl+B` background notice or a mid-tool steer).
 */
export function extractDelegatedToolResults(
  prompt: LanguageModelV3Prompt,
  awaitingCallIds: { readonly size: number; has(key: string): boolean },
): ExtractedDelegatedResults | null {
  if (awaitingCallIds.size === 0) return null;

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
        } else if (part.type === "file") {
          const label = part.filename ?? part.mediaType ?? "attachment";
          texts.push(`[Attached file: ${label}]`);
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
 * Tracks active ACP turns (by OpenCode `sessionID` and ACP `agySessionId`) and coordinates
 * delegated client-executed tools (`shell`, `subagent`, etc.) between `HttpMcpBridge` and
 * `AntigravityLanguageModel.doStream()`.
 */
export class DelegatedToolCoordinator {
  private readonly activeBySession = new Map<string, ActiveTurnRun>();
  private callCounter = 0;

  getRun(sessionID: string): ActiveTurnRun | undefined {
    return this.activeBySession.get(sessionID);
  }

  hasActiveRun(sessionID: string): boolean {
    const run = this.activeBySession.get(sessionID);
    return run !== undefined && !run.finalized;
  }

  /**
   * Resolves the owning OpenCode `sessionID` for an incoming ACP `session/request_permission`.
   * Never cross-routes to another concurrent session when `agySessionId` is provided.
   */
  getSessionIdForAgySession(agySessionId?: string): string | undefined {
    if (agySessionId) {
      for (const run of this.activeBySession.values()) {
        if (!run.finalized && run.agySessionId === agySessionId) {
          return run.sessionID;
        }
      }
      return undefined;
    }
    let only: ActiveTurnRun | undefined;
    for (const run of this.activeBySession.values()) {
      if (run.finalized) continue;
      if (only) return undefined;
      only = run;
    }
    return only?.sessionID;
  }

  /**
   * Finds the owning `sessionID` for a prompt returning results to a suspended delegated call.
   */
  findSessionByAwaitingToolResults(prompt: LanguageModelV3Prompt): string | undefined {
    for (const [sessionID, run] of this.activeBySession.entries()) {
      if (run.finalized || run.awaitingResults.size === 0) continue;
      if (extractDelegatedToolResults(prompt, run.awaitingResults)) {
        return sessionID;
      }
    }
    return undefined;
  }

  registerRun(run: ActiveTurnRun): void {
    // Evict and abort any superseded unfinalized run on the same OpenCode or ACP session
    // (guards against concurrent doStream() calls racing past pre-prompt awaits).
    const stale: ActiveTurnRun[] = [];
    for (const existing of this.activeBySession.values()) {
      if (
        existing !== run &&
        !existing.finalized &&
        (existing.sessionID === run.sessionID || existing.agySessionId === run.agySessionId)
      ) {
        stale.push(existing);
      }
    }
    for (const prev of stale) {
      this.removeRun(prev);
      void prev.forceAbort("Superseded by a newer Antigravity turn on the same session.");
    }
    this.activeBySession.set(run.sessionID, run);
  }

  removeRun(run: ActiveTurnRun): void {
    if (this.activeBySession.get(run.sessionID) === run) {
      this.activeBySession.delete(run.sessionID);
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
    const run = this.activeBySession.get(sessionID);
    if (!run || !run.canAcceptDelegatedCalls) {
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
    const inputJson = safeJsonInput(args);

    return new Promise<DelegatedToolOutcome>((resolve) => {
      const onAbort = () => {
        if (pending.settled) return;
        const qIdx = run.queuedCalls.indexOf(pending);
        if (qIdx >= 0) run.queuedCalls.splice(qIdx, 1);
        run.awaitingResults.delete(callId);
        const isQuestion = toolName.toLowerCase() === "question";
        pending.resolveMcp({
          content: isQuestion
            ? `The interactive OpenCode "${toolName}" prompt is still open waiting for the user's answer. ` +
              `Do not repeat the question in plain text; end your turn briefly and the user's selection will arrive on the next turn.`
            : `OpenCode tool "${toolName}" exceeded the synchronous MCP wait window while still running in the foreground. ` +
              `For long-running commands, pass timeout <= 120000 or ask the user to press Ctrl+B to move it to the background.`,
          isError: true,
        });
      };

      const pending: PendingDelegatedCall = {
        callId,
        toolName,
        inputJson,
        settled: false,
        resolveMcp: (outcome) => {
          if (pending.settled) return;
          pending.settled = true;
          signal.removeEventListener("abort", onAbort);
          resolve(outcome);
        },
      };

      signal.addEventListener("abort", onAbort, { once: true });
      run.enqueueDelegatedCall(pending);
    });
  }

  /**
   * Resolves all pending delegated tool calls on `run` matching `extracted.matched` and appends
   * any trailing user/synthetic notices (e.g. OpenCode's `Ctrl+B` notice) to the last response.
   */
  resolveAwaitedCalls(
    run: ActiveTurnRun,
    extracted: ExtractedDelegatedResults,
    updatedPrompt: LanguageModelV3Prompt,
  ): void {
    const entries = [...run.awaitingResults.entries()];
    run.awaitingResults.clear();
    if (entries.length === 0) return;

    run.nextUserHashes = updatedPrompt.filter((m) => m.role === "user").map(hashUserMessage);

    const trailingNoteBlock =
      extracted.trailingUserNotes.length > 0
        ? `\n\n[OpenCode session notice]\n${extracted.trailingUserNotes.join("\n\n")}`
        : "";

    for (let i = 0; i < entries.length; i++) {
      const [callId, pending] = entries[i]!;
      const outcome = extracted.matched.get(callId);
      const isLast = i === entries.length - 1;
      if (outcome) {
        pending.resolveMcp({
          content:
            isLast && trailingNoteBlock ? `${outcome.content}${trailingNoteBlock}` : outcome.content,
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

  async abortRun(
    sessionID: string,
    reason = "Delegated tool execution was cancelled before returning to Antigravity.",
    settleTimeoutMs = 3_000,
  ): Promise<void> {
    const run = this.activeBySession.get(sessionID);
    if (!run || run.finalized) return;
    await run.forceAbort(reason, settleTimeoutMs);
  }

  async dispose(): Promise<void> {
    const sessionIds = [...this.activeBySession.keys()];
    await Promise.all(
      sessionIds.map((id) =>
        this.abortRun(id, "Antigravity ACP plugin is shutting down.", 1_000),
      ),
    );
  }
}
