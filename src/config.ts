import { z } from "zod";

export const PROVIDER_ID = "antigravity";
export const PLUGIN_ID = "opencode-antigravity-acp";
export const PLUGIN_VERSION = "0.1.0";

const DEFAULT_HANDOFF_MAX_TOKENS = 400_000;
const DEFAULT_INLINE_HANDOFF_MAX_CHARS = 160_000;
const CHARS_PER_TOKEN_ESTIMATE = 4;

/**
 * Parses a human-friendly duration string like "30s", "15m", "1h", or a number of milliseconds.
 * Returns 0 to disable timeout.
 */
export function parseDurationMs(
  value: string | number,
  fallbackMs = 15 * 60 * 1000,
): number {
  if (typeof value === "number") {
    return Number.isFinite(value) && value >= 0 ? Math.floor(value) : fallbackMs;
  }
  const trimmed = value.trim().toLowerCase();
  if (trimmed === "0" || trimmed === "off" || trimmed === "false") return 0;
  const match = /^(\d+(?:\.\d+)?)\s*(ms|s|m|h)?$/.exec(trimmed);
  if (!match) return fallbackMs;
  const amount = Number.parseFloat(match[1]!);
  const unit = match[2] ?? "ms";
  switch (unit) {
    case "h":
      return Math.floor(amount * 60 * 60 * 1000);
    case "m":
      return Math.floor(amount * 60 * 1000);
    case "s":
      return Math.floor(amount * 1000);
    default:
      return Math.floor(amount);
  }
}

export const PluginConfigSchema = z
  .object({
    /** Path or binary name for Antigravity CLI */
    command: z.string().min(1).default("agy"),
    /** Extra CLI flags passed to `agy acp` */
    args: z.array(z.string()).default([]),
    /** Which models to expose: "all" (default) or "gemini" */
    models: z.enum(["all", "gemini"]).default("all"),
    /** Idle timeout before closing agy process (e.g. "15m", "1h", 0 to disable) */
    idleTimeout: z.union([z.string(), z.number()]).default("15m"),
    /** Maximum estimated token budget for mid-session handoff / delta sync */
    handoffMaxTokens: z.number().int().min(1000).max(1_000_000).default(DEFAULT_HANDOFF_MAX_TOKENS),
    /** Optional explicit character cap overriding handoffMaxTokens * 4 */
    handoffMaxChars: z.number().int().min(4000).optional(),
    /** Safe inline character cap for delta prompts sent inside `session/prompt` (below agy's ~191KB user-turn truncation limit) */
    inlineHandoffMaxChars: z.number().int().min(4000).max(175_000).default(DEFAULT_INLINE_HANDOFF_MAX_CHARS),
    /** Expose OpenCode's non-native tools to agy via local HTTP MCP bridge */
    tools: z.boolean().default(true),
    /** Glob-like patterns of OpenCode tool names to exclude from MCP bridge */
    excludeTools: z.array(z.string()).default([]),
    /** Optional extra note appended to agy's system prompt */
    systemPromptAppend: z.union([z.string(), z.boolean()]).default(true),
    /** Disable telemetry flag passed to agy acp */
    disableTelemetry: z.boolean().default(true),
    /**
     * Forward OpenCode's own system prompt (agent definition, instructions) to `agy` inside
     * `systemPrompt.append`. Without it, an OpenCode agent running on Antigravity never sees its role.
     */
    forwardSystemPrompt: z.boolean().default(false),
    /** Enable cooperative Soft-Yield steering when OpenCode enqueues `delivery: "steer"` inbox items mid-turn */
    steer: z.boolean().default(true),
    /** Optional grace timeout (ms or duration string like "15s") before cancelling an in-flight tool on steer; 0 = wait for tool completion (matches native OpenCode) */
    steerToolGraceMs: z.union([z.string(), z.number()]).default(0),
    /**
     * OpenCode tools delegated back to OpenCode's native SessionRunner (`providerExecuted: false`)
     * instead of running inside `agy` or synchronously inside the MCP bridge.
     * Enables live TUI streaming and native `Ctrl+B` backgrounding for `shell` and `subagent`.
     * Set to `[]` to disable delegation.
     */
    delegateTools: z.array(z.string()).default(["shell", "bash", "subagent"]),
  })
  .strict();

export type PluginConfigInput = z.input<typeof PluginConfigSchema>;

export interface PluginConfig {
  readonly command: string;
  readonly args: readonly string[];
  readonly models: "all" | "gemini";
  readonly idleTimeoutMs: number;
  readonly handoffMaxTokens: number;
  readonly handoffMaxChars: number;
  readonly inlineHandoffMaxChars: number;
  readonly tools: boolean;
  readonly excludeTools: readonly string[];
  readonly systemPromptAppend: string | boolean;
  readonly disableTelemetry: boolean;
  readonly forwardSystemPrompt: boolean;
  readonly steer: boolean;
  readonly steerToolGraceMs: number;
  readonly delegateTools: readonly string[];
}

export function resolveConfig(raw: unknown): PluginConfig {
  const parsed = PluginConfigSchema.safeParse(raw ?? {});
  const data = parsed.success ? parsed.data : PluginConfigSchema.parse({});
  const handoffMaxChars =
    data.handoffMaxChars ?? data.handoffMaxTokens * CHARS_PER_TOKEN_ESTIMATE;
  return {
    command: data.command,
    args: data.args,
    models: data.models,
    idleTimeoutMs: parseDurationMs(data.idleTimeout),
    handoffMaxTokens: data.handoffMaxTokens,
    handoffMaxChars,
    inlineHandoffMaxChars: Math.min(data.inlineHandoffMaxChars, handoffMaxChars),
    tools: data.tools,
    excludeTools: data.excludeTools,
    systemPromptAppend: data.systemPromptAppend,
    disableTelemetry: data.disableTelemetry,
    forwardSystemPrompt: data.forwardSystemPrompt,
    steer: data.steer,
    steerToolGraceMs: parseDurationMs(data.steerToolGraceMs, 0),
    delegateTools: data.delegateTools.map((t) => t.trim()).filter(Boolean),
  };
}
