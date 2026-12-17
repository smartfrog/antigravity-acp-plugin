import type { Model } from "@opencode/schema/model";
import type { Provider } from "@opencode/schema/provider";
import { PROVIDER_ID, type PluginConfig } from "../config.js";
import type { AcpClientManager } from "./client.js";

export interface DiscoveredModel {
  readonly id: string;
  readonly name: string;
  readonly variants: readonly string[];
  readonly contextLimit: number;
  readonly outputLimit: number;
}

const DEFAULT_CONTEXT_LIMIT = 1_048_576;
const DEFAULT_OUTPUT_LIMIT = 65_536;
const THOUGHT_VARIANT_ORDER = ["low", "medium", "high", "xhigh", "none", "minimal"] as const;
const THOUGHT_SUFFIX_MATCH_ORDER = ["xhigh", "high", "medium", "low", "none", "minimal"] as const;

/**
 * Parses `session/new` response (`configOptions` + `models.availableModels`) into structured models
 * with their valid thinking variants.
 */
export function parseDiscoveredModels(
  sessionResponse: {
    configOptions?: ReadonlyArray<{
      id: string;
      type?: string;
      options?: ReadonlyArray<{ value?: string; name?: string } | { group?: string; options?: ReadonlyArray<{ value?: string; name?: string }> }>;
    }> | null;
    models?: {
      availableModels?: ReadonlyArray<{ modelId: string; name?: string }>;
    };
  },
  filter: "all" | "gemini",
): DiscoveredModel[] {
  const baseModels = new Map<string, { name: string; variants: Set<string> }>();

  const modelConfig = sessionResponse.configOptions?.find((c) => c.id === "model");
  if (modelConfig && Array.isArray(modelConfig.options)) {
    for (const opt of modelConfig.options) {
      if ("value" in opt && typeof opt.value === "string") {
        baseModels.set(opt.value, {
          name: opt.name ?? opt.value,
          variants: new Set<string>(),
        });
      } else if ("options" in opt && Array.isArray(opt.options)) {
        for (const sub of opt.options) {
          if (typeof sub.value === "string") {
            baseModels.set(sub.value, {
              name: sub.name ?? sub.value,
              variants: new Set<string>(),
            });
          }
        }
      }
    }
  }

  // Pair availableModels (e.g. "gemini-4-neon-high") with base models to know exact supported variants.
  const availableModels = sessionResponse.models?.availableModels ?? [];
  for (const item of availableModels) {
    let matchedBase: string | null = null;
    let matchedVariant: string | null = null;

    for (const baseId of baseModels.keys()) {
      if (item.modelId === baseId) {
        matchedBase = baseId;
        break;
      }
      if (item.modelId.startsWith(`${baseId}-`)) {
        const suffix = item.modelId.slice(baseId.length + 1);
        if ((THOUGHT_VARIANT_ORDER as readonly string[]).includes(suffix)) {
          matchedBase = baseId;
          matchedVariant = suffix;
          break;
        }
      }
    }

    if (matchedBase) {
      if (matchedVariant) {
        baseModels.get(matchedBase)!.variants.add(matchedVariant);
      }
    } else {
      // Fallback if configOptions was absent (`xhigh` checked before `high`)
      const suffixMatch = THOUGHT_SUFFIX_MATCH_ORDER.find((s) => item.modelId.endsWith(`-${s}`));
      if (suffixMatch) {
        const baseId = item.modelId.slice(0, -(suffixMatch.length + 1));
        const cleanName = (item.name ?? baseId).replace(/\s*\([^)]+\)\s*$/, "").trim();
        let entry = baseModels.get(baseId);
        if (!entry) {
          entry = { name: cleanName || baseId, variants: new Set<string>() };
          baseModels.set(baseId, entry);
        }
        entry.variants.add(suffixMatch);
      } else if (!baseModels.has(item.modelId)) {
        baseModels.set(item.modelId, {
          name: item.name ?? item.modelId,
          variants: new Set<string>(),
        });
      }
    }
  }

  const result: DiscoveredModel[] = [];

  for (const [id, info] of baseModels.entries()) {
    if (filter === "gemini" && !id.toLowerCase().startsWith("gemini")) {
      continue;
    }
    const orderedVariants = Array.from(info.variants).sort((a, b) => {
      const ia = (THOUGHT_VARIANT_ORDER as readonly string[]).indexOf(a);
      const ib = (THOUGHT_VARIANT_ORDER as readonly string[]).indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    const isClaude = id.toLowerCase().startsWith("claude");
    result.push({
      id,
      name: info.name,
      variants: orderedVariants,
      contextLimit: isClaude ? 200_000 : DEFAULT_CONTEXT_LIMIT,
      outputLimit: DEFAULT_OUTPUT_LIMIT,
    });
  }

  return result;
}

/**
 * Fallback catalog used only if `agy` hasn't been probed yet and no cache exists.
 */
export function getFallbackModels(filter: "all" | "gemini"): DiscoveredModel[] {
  const all: DiscoveredModel[] = [
    {
      id: "gemini-4-neon",
      name: "Gemini 4 Neon",
      variants: ["low", "medium", "high", "xhigh"],
      contextLimit: DEFAULT_CONTEXT_LIMIT,
      outputLimit: DEFAULT_OUTPUT_LIMIT,
    },
    {
      id: "gemini-4-carbon",
      name: "Gemini 4 Carbon",
      variants: ["low", "medium", "high"],
      contextLimit: DEFAULT_CONTEXT_LIMIT,
      outputLimit: DEFAULT_OUTPUT_LIMIT,
    },
    {
      id: "gemini-4-hydrogen",
      name: "Gemini 4 Hydrogen",
      variants: ["low", "medium", "high", "xhigh"],
      contextLimit: DEFAULT_CONTEXT_LIMIT,
      outputLimit: DEFAULT_OUTPUT_LIMIT,
    },
    {
      id: "claude-opus-5-5",
      name: "Claude Opus 5.5",
      variants: ["low", "medium", "high"],
      contextLimit: 200_000,
      outputLimit: DEFAULT_OUTPUT_LIMIT,
    },
    {
      id: "claude-sonnet-5-5",
      name: "Claude Sonnet 5.5",
      variants: ["low", "medium", "high"],
      contextLimit: 200_000,
      outputLimit: DEFAULT_OUTPUT_LIMIT,
    },
  ];
  return filter === "gemini" ? all.filter((m) => m.id.startsWith("gemini")) : all;
}

/**
 * Probes `agy acp` via `session/new` + `session/close` (zero prompt, zero quota) to discover models.
 */
export async function discoverModelsFromAgy(
  client: AcpClientManager,
  cwd: string,
  config: PluginConfig,
): Promise<DiscoveredModel[]> {
  const session = await client.newSession({ cwd, mcpServers: [] });
  try {
    return parseDiscoveredModels(session, config.models);
  } finally {
    if (session.sessionId) {
      await client.closeSession(session.sessionId);
    }
  }
}

/**
 * Converts discovered models into OpenCode v2 `Provider.Info` and `Model.Info[]`.
 */
export function buildOpenCodeProviderRegistration(models: readonly DiscoveredModel[]): {
  info: Provider.Info;
  models: Model.Info[];
} {
  const providerID = PROVIDER_ID as Provider.ID;
  const info: Provider.Info = {
    id: providerID,
    name: "Google Antigravity (ACP)",
    activation: "enabled",
    package: "aisdk:opencode-antigravity-acp",
  };

  const ocModels: Model.Info[] = models.map((m) => ({
    id: m.id as Model.ID,
    modelID: m.id as Model.ID,
    providerID,
    name: m.name,
    capabilities: {
      tools: true,
      input: ["text", "image", "audio", "pdf"],
      output: ["text"],
    },
    variants: m.variants.map((v) => ({
      id: v as Model.VariantID,
      body: { thoughtLevel: v },
    })),
    time: {
      released: 0,
    },
    cost: [],
    status: "active",
    enabled: true,
    limit: {
      context: m.contextLimit,
      output: m.outputLimit,
    },
  }));

  return { info, models: ocModels };
}
