import { Plugin } from "@opencode/plugin";
import type { Session } from "@opencode/schema/session";
import type { LanguageModelV3CallOptions } from "@ai-sdk/provider";
import type { McpServer } from "@agentclientprotocol/sdk";
import type { Schema } from "effect";
import { AcpClientManager } from "./acp/client.js";
import {
  buildOpenCodeProviderRegistration,
  discoverModelsFromAgy,
  getFallbackModels,
  type DiscoveredModel,
} from "./acp/models.js";
import { PLUGIN_ID, PROVIDER_ID, resolveConfig } from "./config.js";
import { DelegatedToolCoordinator } from "./context/delegated-tools.js";
import { sanitizeMessagesForExternalProvider } from "./context/sanitize-external.js";
import { TempAttachmentStore } from "./context/serializer.js";
import { SteerCoordinator, type SteerInboxEvent } from "./context/steer.js";
import type { SyncedSessionState } from "./context/sync.js";
import { TURN_OPTIONS_KEY, TurnContextRegistry } from "./context/turn-metadata.js";
import { filterBridgedTools, HttpMcpBridge } from "./mcp/bridge.js";
import {
  AntigravityLanguageModel,
  type SessionStateStore,
  type SessionTurnMetadata,
} from "./provider/language-model.js";
import { handleAcpPermissionRequest } from "./provider/permissions.js";

const MODELS_CACHE_KEY = "antigravity-acp:models:v1";
const SESSION_KEY_PREFIX = "antigravity-acp:session:";

function buildDefaultToolsPrompt(delegated: {
  shell?: string;
  subagent?: string;
  question?: string;
}): string {
  const lines = [
    "You are running inside OpenCode via ACP.",
    "Additional tools from OpenCode are attached under the `opencode` MCP server.",
  ];
  if (delegated.shell || delegated.subagent || delegated.question) {
    lines.push("Prefer your own built-in tools for reading, editing, searching files, and web lookups.");
    if (delegated.shell) {
      lines.push(
        `For running shell commands, ALWAYS use the \`${delegated.shell}\` tool on the \`opencode\` MCP server (read its schema once and invoke it via \`call_mcp_tool\`) instead of your built-in \`run_command\`.`,
        "This lets OpenCode stream live terminal output, enforce native shell permissions, let the user move long commands to the background with Ctrl+B, and lets you pass `background: true` for long downloads/builds/benchmarks so your turn ends cleanly without blocking the user (keep blocking `timeout` <= 120000 ms).",
      );
    } else {
      lines.push("Use your own built-in `run_command` for shell commands.");
    }
    if (delegated.subagent) {
      lines.push(
        `For spawning subagents or parallel reviews/research, ALWAYS use the \`${delegated.subagent}\` tool on the \`opencode\` MCP server (read its schema once and invoke it via \`call_mcp_tool\`) instead of your built-in \`invoke_subagent\`, \`define_subagent\`, or \`swarm\`.`,
        "OpenCode subagents run as independent background child sessions so your turn ends cleanly right after launching them, follow-up user messages never cancel running subagents, and their reports are delivered automatically when they finish.",
      );
    }
    if (delegated.question) {
      lines.push(
        `For asking the user to choose between options, clarify preferences/requirements, confirm plan decisions, or pick a next step (before starting, while working, or at the end of a turn), ALWAYS invoke the \`${delegated.question}\` tool on the \`opencode\` MCP server via \`call_mcp_tool\` instead of listing choices in plain text or calling your built-in \`ask_question\`.`,
        `Pass \`{ "questions": [{ "header": "<short label <= 30 chars>", "question": "<complete question>", "options": [{ "label": "<1-5 words>", "description": "<explanation>" }], "multiple": false }] }\` (put the recommended option first with \`"(Recommended)"\` at the end of its label; OpenCode automatically adds a free-form "Type your own answer" option).`,
      );
    }
    lines.push("Use the other `opencode` MCP tools for OpenCode-specific capabilities you do not natively have.");
  } else {
    lines.push(
      "Prefer your own built-in tools for reading, editing, searching files, running shell commands, and web lookups; use the `opencode` MCP tools only for capabilities you do not natively have.",
    );
  }
  return lines.join(" ");
}

function createStorageBackedSessionStore(context: Plugin.Context): SessionStateStore {
  const memoryCache = new Map<string, SyncedSessionState>();
  const versions = new Map<string, number>();
  const writeChains = new Map<string, Promise<void>>();

  const bumpVersion = (sessionID: string) => {
    versions.set(sessionID, (versions.get(sessionID) ?? 0) + 1);
  };

  // Serialize persistent storage writes/deletes per sessionID so an earlier slow `set()`
  // can never overwrite a subsequent `set()` or resurrect a `remove()` across restarts.
  const enqueuePersist = (sessionID: string, op: () => Promise<void>): Promise<void> => {
    const prev = writeChains.get(sessionID) ?? Promise.resolve();
    const next = prev.catch(() => {}).then(op).catch(() => {});
    writeChains.set(sessionID, next);
    void next.finally(() => {
      if (writeChains.get(sessionID) === next) {
        writeChains.delete(sessionID);
      }
    });
    return next;
  };

  return {
    async get(sessionID: string): Promise<SyncedSessionState | undefined> {
      const mem = memoryCache.get(sessionID);
      if (mem) return mem;
      const startVersion = versions.get(sessionID) ?? 0;
      try {
        const raw = await context.storage.get(`${SESSION_KEY_PREFIX}${sessionID}`);
        // If `set()` or `remove()` ran while awaiting storage, always trust the newer cache state.
        if ((versions.get(sessionID) ?? 0) !== startVersion) {
          return memoryCache.get(sessionID);
        }
        if (raw && typeof raw === "object" && "agySessionId" in raw) {
          const state = raw as unknown as SyncedSessionState;
          memoryCache.set(sessionID, state);
          return state;
        }
      } catch {
        // Ignore storage read errors
      }
      return memoryCache.get(sessionID);
    },

    async set(sessionID: string, state: SyncedSessionState): Promise<void> {
      bumpVersion(sessionID);
      memoryCache.set(sessionID, state);
      await enqueuePersist(sessionID, async () => {
        await context.storage.set(
          `${SESSION_KEY_PREFIX}${sessionID}`,
          state as unknown as Schema.Json,
        );
      });
    },

    async remove(sessionID: string): Promise<void> {
      bumpVersion(sessionID);
      memoryCache.delete(sessionID);
      await enqueuePersist(sessionID, async () => {
        await context.storage.remove(`${SESSION_KEY_PREFIX}${sessionID}`);
      });
    },
  };
}

export const antigravityAcpPlugin = Plugin.define({
  id: PLUGIN_ID,
  async setup(context: Plugin.Context) {
    const config = resolveConfig(context.options);
    const cwd = context.location.directory;
    const acpClient = new AcpClientManager(config);
    const tempStore = new TempAttachmentStore();
    const mcpBridge = new HttpMcpBridge();
    const stateStore = createStorageBackedSessionStore(context);
    const delegatedToolNamesLower = new Set(config.delegateTools);
    const delegatedCoordinator = new DelegatedToolCoordinator();
    const turnContextRegistry = new TurnContextRegistry();
    let mcpCallSeq = 0;

    const steerCoordinator = new SteerCoordinator({
      steerEnabled: config.steer,
      onSessionInterrupted: (sessionID) => {
        void delegatedCoordinator.abortRun(sessionID, "Session execution was interrupted by user.");
      },
      onSessionDeleted: (sessionID) => {
        mcpBridge.removeSession(sessionID);
        turnContextRegistry.removeSession(sessionID);
        void delegatedCoordinator.abortRun(sessionID, "Session was deleted.");
        void stateStore
          .get(sessionID)
          .then((saved) => (saved?.agySessionId ? acpClient.closeSession(saved.agySessionId) : undefined))
          .catch(() => {})
          .finally(() => stateStore.remove(sessionID));
      },
    });

    steerCoordinator.attachEventStream(({ types, signal }) =>
      context.event.subscribe({
        types: [...types],
        signal,
      }) as AsyncIterable<SteerInboxEvent>,
    );

    // Route ACP permission requests strictly to the active run owning `params.sessionId`.
    acpClient.setPermissionHandler(async (params) => {
      const ownerSessionID = delegatedCoordinator.getSessionIdForAgySession(params.sessionId) as
        | Session.ID
        | undefined;
      return handleAcpPermissionRequest(params, context.permission, ownerSessionID);
    });

    // Load cached models (keyed by `config.models`) or discover from `agy acp` once.
    const modelsCacheKey = `${MODELS_CACHE_KEY}:${config.models}`;
    let discoveredModels: DiscoveredModel[] = [];
    try {
      const cached = await context.storage.get(modelsCacheKey);
      if (Array.isArray(cached) && cached.length > 0) {
        discoveredModels = cached as unknown as DiscoveredModel[];
      }
    } catch {
      // Ignore cache read error
    }

    if (discoveredModels.length === 0) {
      try {
        discoveredModels = await discoverModelsFromAgy(acpClient, cwd, config);
        if (discoveredModels.length > 0) {
          await context.storage.set(
            modelsCacheKey,
            discoveredModels as unknown as Schema.Json,
          );
        }
      } catch {
        discoveredModels = getFallbackModels(config.models);
      }
    }

    // 1. Register the `antigravity` provider & its discovered models in OpenCode v2.
    await context.provider.transform((editor) => {
      const reg = buildOpenCodeProviderRegistration(discoveredModels);
      editor.add(reg);
    });

    // 2. Capture sessionID, agent, variant, and pre-filtered OpenCode tools right before each turn.
    await context.session.hook(
      "context",
      (event) => {
        const rawTools = event.tools as Record<
          string,
          { description: string; input: Record<string, unknown> }
        >;
        const bridgedTools = config.tools
          ? filterBridgedTools(rawTools, config.excludeTools, config.delegateTools)
          : [];
        turnContextRegistry.recordContext({
          sessionID: event.sessionID,
          agent: event.agent,
          variant: event.model.variant,
          bridgedTools,
        });

        // OpenCode has already drained every deliverable steer item for this turn before calling
        // `session.hook("context")`; clear any stale pre-turn IDs (e.g. left over from fork+revert).
        steerCoordinator.clearSessionPendingSteer(event.sessionID);

        event.options[TURN_OPTIONS_KEY] = {
          sessionID: event.sessionID,
          agent: event.agent,
          ...(event.model.variant ? { thoughtLevel: event.model.variant } : {}),
        };
      },
      { providerID: PROVIDER_ID },
    );

    // 2b. Tag auxiliary `compaction` and `generate` calls as isolated so they never fall back to
    //     `lastContext`, abort a live session, inherit primary MCP tools, or clobber `stateStore`.
    for (const auxHook of ["compaction", "generate"] as const) {
      await context.session.hook(
        auxHook,
        (event) => {
          event.options[TURN_OPTIONS_KEY] = {
            sessionID: event.sessionID,
            agent: event.agent,
            ...(event.model.variant ? { thoughtLevel: event.model.variant } : {}),
            auxiliary: true,
          };
        },
        { providerID: PROVIDER_ID },
      );
    }

    // 3. Keep titles local to avoid burning Antigravity quota on auxiliary requests.
    await context.session.hook(
      "title",
      (event) => {
        event.options[TURN_OPTIONS_KEY] = { sessionID: event.sessionID, auxiliary: true };
        const firstUser = event.messages.find((m) => m.role === "user");
        if (firstUser) {
          const textPart = firstUser.content.find(
            (p): p is { type: "text"; text: string } => p.type === "text",
          );
          if (textPart?.text) {
            event.result = textPart.text.replace(/\s+/g, " ").trim().slice(0, 80);
            return;
          }
        }
        event.result = "Antigravity Session";
      },
      { providerID: PROVIDER_ID },
    );

    // 4. Disable automatic retries so failed turns are never silently re-sent to agy.
    await context.session.hook(
      "retry",
      (event) => {
        event.decision = { retry: false };
      },
      { providerID: PROVIDER_ID },
    );

    // 4b. Fold Antigravity's provider-executed tool history into plain assistant text whenever
    //     another provider runs in the same session (primary turn, compaction, generate, title).
    for (const hookName of ["context", "compaction", "generate", "title"] as const) {
      await context.session.hook(hookName, async (event) => {
        if (event.model.providerID === PROVIDER_ID) return;
        if (hookName === "context" && delegatedCoordinator.hasActiveRun(event.sessionID)) {
          await delegatedCoordinator.abortRun(
            event.sessionID,
            "Session switched to another provider.",
          );
        }
        sanitizeMessagesForExternalProvider(event.messages as never[], {
          targetProviderID: event.model.providerID,
        });
      });
    }

    // 5. Provide our custom LanguageModelV3 implementation for `antigravity/*`.
    await context.aisdk.hook(
      "sdk",
      (event) => {
        event.sdk = { provider: PROVIDER_ID };
      },
      { providerID: PROVIDER_ID },
    );

    await context.aisdk.hook(
      "language",
      (event) => {
        const modelId = String(event.model.modelID || event.model.id);

        event.language = new AntigravityLanguageModel({
          modelId,
          contextLimit: event.model.limit?.context,
          config,
          acpClient,
          stateStore,
          tempStore,
          getTurnMetadata: (callOptions: LanguageModelV3CallOptions): SessionTurnMetadata => {
            const resolved = turnContextRegistry.resolve(callOptions, () =>
              delegatedCoordinator.findSessionByAwaitingToolResults(callOptions.prompt),
            );
            return {
              sessionID: resolved.sessionID,
              agent: resolved.agent,
              variant: resolved.variant,
              auxiliary: resolved.auxiliary,
              cwd,
            };
          },
          getMcpServers: async (sessionID: string): Promise<McpServer[]> => {
            if (!config.tools) {
              mcpBridge.removeSession(sessionID);
              return [];
            }
            const cached = turnContextRegistry.getBySessionId(sessionID);
            const bridged = cached?.bridgedTools ?? [];
            if (!cached || bridged.length === 0) {
              mcpBridge.removeSession(sessionID);
              return [];
            }
            const bridgedNamesLower = new Set(bridged.map((t) => t.name.toLowerCase()));

            mcpBridge.updateTools(
              bridged,
              async (toolName, args, signal) => {
                const lower = toolName.toLowerCase();
                if (!bridgedNamesLower.has(lower)) {
                  return {
                    content: `Tool "${toolName}" is not available for this OpenCode agent.`,
                    isError: true,
                  };
                }
                // Always route configured delegated tools through `delegatedCoordinator` so a late
                // MCP call on a cancelled/finalized turn is rejected instead of running directly.
                if (delegatedToolNamesLower.has(lower)) {
                  return delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal);
                }

                if (!delegatedCoordinator.hasActiveRun(sessionID)) {
                  return {
                    content: `No active Antigravity turn to execute tool "${toolName}".`,
                    isError: true,
                  };
                }

                // Enforce OpenCode permissions before directly executing non-delegated bridged tools.
                try {
                  await context.permission.assert({
                    sessionID: sessionID as never,
                    action: toolName,
                    resources: [toolName],
                    metadata: { source: "antigravity-acp-mcp", tool: toolName },
                  } as never);
                } catch {
                  return {
                    content: `Permission denied for tool "${toolName}".`,
                    isError: true,
                  };
                }

                const allTools = await context.tool.list();
                const target = allTools.find((t) => t.id === toolName);
                if (!target) {
                  return { content: `Tool "${toolName}" is not available.`, isError: true };
                }
                const result = await target.execute(args as never, {
                  sessionID: sessionID as never,
                  agent: (cached.agent ?? "default") as never,
                  messageID: "acp-mcp-call" as never,
                  id: `mcp-${Date.now()}-${++mcpCallSeq}` as never,
                  signal,
                  progress: async () => {},
                } as never);
                const output =
                  typeof result === "string"
                    ? result
                    : typeof result?.output === "string"
                      ? result.output
                      : JSON.stringify(result);
                return { content: output };
              },
              sessionID,
            );

            await mcpBridge.ensureStarted();
            const server = mcpBridge.toAcpMcpServer(sessionID);
            return server ? [server] : [];
          },
          getSystemPromptAppend: (sessionID: string): string | undefined => {
            if (config.systemPromptAppend === false) return undefined;
            if (typeof config.systemPromptAppend === "string") {
              return config.systemPromptAppend;
            }
            const cached = turnContextRegistry.getBySessionId(sessionID);
            const bridged = cached?.bridgedTools ?? [];
            if (config.tools && bridged.length > 0) {
              const delegatedShell = bridged.find((t) => {
                const lower = t.name.toLowerCase();
                return delegatedToolNamesLower.has(lower) && (lower === "shell" || lower === "bash");
              })?.name;
              const delegatedSubagent = bridged.find((t) => {
                const lower = t.name.toLowerCase();
                return delegatedToolNamesLower.has(lower) && lower === "subagent";
              })?.name;
              const delegatedQuestion = bridged.find((t) => {
                const lower = t.name.toLowerCase();
                return delegatedToolNamesLower.has(lower) && lower === "question";
              })?.name;
              return buildDefaultToolsPrompt({
                shell: delegatedShell,
                subagent: delegatedSubagent,
                question: delegatedQuestion,
              });
            }
            return undefined;
          },
          steerCoordinator: config.steer ? steerCoordinator : undefined,
          delegatedCoordinator,
        });
      },
      { providerID: PROVIDER_ID },
    );

    // Cleanup on OpenCode shutdown
    return async () => {
      await steerCoordinator.dispose();
      await delegatedCoordinator.dispose();
      await acpClient.dispose();
      await mcpBridge.dispose();
      tempStore.cleanup();
    };
  },
});

export default antigravityAcpPlugin;
