import { Plugin } from "@opencode/plugin";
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
import {
  handleAcpPermissionRequest,
  type ActiveTurnPermissionContext,
} from "./provider/permissions.js";

const MODELS_CACHE_KEY = "antigravity-acp:models:v1";
const SESSION_KEY_PREFIX = "antigravity-acp:session:";

function buildDefaultToolsPrompt(delegatedShellTool?: string): string {
  if (delegatedShellTool) {
    return [
      "You are running inside OpenCode via ACP.",
      "Additional tools from OpenCode are attached under the `opencode` MCP server.",
      "Prefer your own built-in tools for reading, editing, searching files, and web lookups.",
      `For running shell commands, ALWAYS use the \`${delegatedShellTool}\` tool on the \`opencode\` MCP server (read its schema once and invoke it via \`call_mcp_tool\`) instead of your built-in \`run_command\`.`,
      "This lets OpenCode stream live terminal output, enforce native shell permissions, let the user move long commands to the background with Ctrl+B, and lets you pass `background: true` for long downloads/builds/benchmarks so your turn ends cleanly without blocking the user (keep blocking `timeout` <= 120000 ms).",
      "Use the other `opencode` MCP tools for OpenCode-specific capabilities you do not natively have.",
    ].join(" ");
  }
  return [
    "You are running inside OpenCode via ACP.",
    "Additional tools from OpenCode are attached under the `opencode` MCP server.",
    "Prefer your own built-in tools for reading, editing, searching files, running shell commands, and web lookups; use the `opencode` MCP tools only for capabilities you do not natively have.",
  ].join(" ");
}

function createStorageBackedSessionStore(context: Plugin.Context): SessionStateStore {
  const memoryCache = new Map<string, SyncedSessionState>();

  return {
    async get(sessionID: string): Promise<SyncedSessionState | undefined> {
      const mem = memoryCache.get(sessionID);
      if (mem) return mem;
      try {
        const raw = await context.storage.get(`${SESSION_KEY_PREFIX}${sessionID}`);
        if (raw && typeof raw === "object" && "agySessionId" in raw) {
          const state = raw as unknown as SyncedSessionState;
          memoryCache.set(sessionID, state);
          return state;
        }
      } catch {
        // Ignore storage read errors
      }
      return undefined;
    },

    async set(sessionID: string, state: SyncedSessionState): Promise<void> {
      memoryCache.set(sessionID, state);
      try {
        await context.storage.set(
          `${SESSION_KEY_PREFIX}${sessionID}`,
          state as unknown as Schema.Json,
        );
      } catch {
        // Ignore storage write errors
      }
    },

    async remove(sessionID: string): Promise<void> {
      memoryCache.delete(sessionID);
      try {
        await context.storage.remove(`${SESSION_KEY_PREFIX}${sessionID}`);
      } catch {
        // Ignore storage delete errors
      }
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
    const delegatedToolNamesLower = new Set(config.delegateTools.map((t) => t.toLowerCase()));
    const delegatedCoordinator =
      config.tools && delegatedToolNamesLower.size > 0
        ? new DelegatedToolCoordinator()
        : undefined;

    const needsEventStream = config.steer || delegatedCoordinator !== undefined;
    const steerCoordinator = needsEventStream
      ? new SteerCoordinator({
          onSessionInterrupted: (sessionID) => {
            if (delegatedCoordinator?.hasActiveRun(sessionID)) {
              void delegatedCoordinator.abortRun(sessionID, "Session execution was interrupted by user.");
            }
          },
        })
      : undefined;

    if (steerCoordinator) {
      steerCoordinator.attachEventStream(({ types, signal }) =>
        context.event.subscribe({
          types: [...types],
          signal,
        }) as AsyncIterable<SteerInboxEvent>,
      );
    }

    // Tracks per-session metadata captured from `session.hook("context")` right before `doStream`
    // without cross-session races when parent + subagent sessions run concurrently.
    const turnContextRegistry = new TurnContextRegistry();
    const permissionCtxByAgySession = new Map<string, ActiveTurnPermissionContext>();

    // Route ACP permission requests to OpenCode's permission rules using the exact ACP `sessionId`.
    acpClient.setPermissionHandler(async (params) => {
      const turnCtx =
        (params.sessionId ? permissionCtxByAgySession.get(params.sessionId) : undefined) ??
        (permissionCtxByAgySession.size === 1
          ? permissionCtxByAgySession.values().next().value
          : undefined);
      return handleAcpPermissionRequest(params, context.permission, turnCtx);
    });

    // Load cached models or discover from `agy acp` once.
    let discoveredModels: DiscoveredModel[] = [];
    try {
      const cached = await context.storage.get(MODELS_CACHE_KEY);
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
            MODELS_CACHE_KEY,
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

    // 2. Capture sessionID, agent, variant, and available OpenCode tools right before each turn.
    await context.session.hook(
      "context",
      (event) => {
        const info = {
          sessionID: event.sessionID,
          agent: event.agent,
          variant: event.model.variant,
          tools: event.tools as Record<
            string,
            { description: string; input: Record<string, unknown> }
          >,
        };
        turnContextRegistry.recordContext(info, event.messages as ReadonlyArray<Record<string, unknown>>);

        // Pass sessionID, agent, and variant cleanly through `event.options` into `LanguageModelV3.doStream`
        // under both `TURN_OPTIONS_KEY` and `PROVIDER_ID` so extraction succeeds regardless of how
        // OpenCode namespaces `providerOptions`.
        const turnTag = {
          sessionID: event.sessionID,
          agent: event.agent,
          ...(event.model.variant ? { thoughtLevel: event.model.variant } : {}),
        };
        event.options[TURN_OPTIONS_KEY] = turnTag;
        const existing = (event.options[PROVIDER_ID] as Record<string, unknown> | undefined) ?? {};
        event.options[PROVIDER_ID] = {
          ...existing,
          ...turnTag,
        };
      },
      { providerID: PROVIDER_ID },
    );

    // 3. Keep titles local to avoid burning Antigravity quota on auxiliary requests.
    await context.session.hook(
      "title",
      (event) => {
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
    //     OpenCode persists `providerExecuted: true` tool parts inside assistant messages, which
    //     `google-interactions`, `gemini`, `openai-chat`, `bedrock-converse`, `mistral-chat`,
    //     `cohere-chat`, and `anthropic-messages` reject on cross-provider handoff.
    for (const hookName of ["context", "compaction", "generate", "title"] as const) {
      await context.session.hook(hookName, async (event) => {
        if (event.model.providerID === PROVIDER_ID) return;
        if (hookName === "context" && delegatedCoordinator?.hasActiveRun(event.sessionID)) {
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
            const delegatedHint = delegatedCoordinator?.findSessionByAwaitingToolResults(
              callOptions.prompt,
            );
            const resolved = turnContextRegistry.resolve(callOptions, delegatedHint);
            return {
              sessionID: resolved.sessionID,
              agent: resolved.agent,
              variant: resolved.variant,
              cwd,
            };
          },
          getMcpServers: async (sessionID: string): Promise<McpServer[]> => {
            if (!config.tools) return [];
            const cached = turnContextRegistry.getBySessionId(sessionID);
            if (!cached) return [];
            const bridged = filterBridgedTools(
              cached.tools,
              config.excludeTools,
              config.delegateTools,
            );
            if (bridged.length === 0) return [];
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
                if (
                  delegatedCoordinator &&
                  delegatedToolNamesLower.has(lower) &&
                  delegatedCoordinator.hasActiveRun(sessionID)
                ) {
                  return delegatedCoordinator.delegateToolCall(sessionID, toolName, args, signal);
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
                  callID: `mcp-${Date.now()}` as never,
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
            if (config.tools && cached && Object.keys(cached.tools).length > 0) {
              const bridged = filterBridgedTools(
                cached.tools,
                config.excludeTools,
                config.delegateTools,
              );
              if (bridged.length === 0) return undefined;
              const delegatedShell = bridged.find(
                (t) =>
                  delegatedToolNamesLower.has(t.name.toLowerCase()) &&
                  (t.name.toLowerCase() === "shell" || t.name.toLowerCase() === "bash"),
              )?.name;
              return buildDefaultToolsPrompt(delegatedShell);
            }
            return undefined;
          },
          steerCoordinator: config.steer ? steerCoordinator : undefined,
          delegatedCoordinator,
          onTurnStart: (meta, agySessionId) => {
            permissionCtxByAgySession.set(agySessionId, {
              sessionID: meta.sessionID as never,
              agent: meta.agent,
            });
          },
          onTurnEnd: (_meta, agySessionId) => {
            permissionCtxByAgySession.delete(agySessionId);
          },
        });
      },
      { providerID: PROVIDER_ID },
    );

    // Cleanup on OpenCode shutdown
    return async () => {
      await steerCoordinator?.dispose();
      await delegatedCoordinator?.dispose();
      await acpClient.dispose();
      await mcpBridge.dispose();
      tempStore.cleanup();
    };
  },
});

export default antigravityAcpPlugin;
