import type {
  RequestPermissionRequest,
  RequestPermissionResponse,
} from "@agentclientprotocol/sdk";
import type { Plugin } from "@opencode/plugin";
import type { Session } from "@opencode/schema/session";
import { isOpenCodeMcpToolCall } from "../context/delegated-tools.js";

type PermissionDomain = Plugin.Context["permission"];

function selectOption(
  options: RequestPermissionRequest["options"],
  kinds: readonly string[],
  fallbackFirst = false,
): RequestPermissionResponse {
  for (const kind of kinds) {
    const found = options.find((o) => o.kind === kind);
    if (found) {
      return { outcome: { outcome: "selected", optionId: found.optionId } };
    }
  }
  if (fallbackFirst && options[0]) {
    return { outcome: { outcome: "selected", optionId: options[0].optionId } };
  }
  return { outcome: { outcome: "cancelled" } };
}

/**
 * Maps an ACP tool kind / title to an OpenCode permission action name.
 */
export function mapAcpToolToPermissionAction(
  kind?: string | null,
  title?: string | null,
): string {
  const k = (kind ?? "").toLowerCase();
  const t = (title ?? "").toLowerCase();

  if (k === "execute" || t.includes("command") || t.includes("shell") || t.includes("bash")) {
    return "shell";
  }
  if (k === "edit" || k === "delete" || k === "move") {
    return "edit";
  }
  if (k === "read") {
    return "read";
  }
  if (k === "search") {
    return "grep";
  }
  if (k === "fetch") {
    return "webfetch";
  }
  return "antigravity";
}

/**
 * Routes `agy acp` permission requests through OpenCode's native `permission.assert(...)`
 * so the user's OpenCode permission rules govern Antigravity actions seamlessly.
 */
export async function handleAcpPermissionRequest(
  params: RequestPermissionRequest,
  permissionDomain: PermissionDomain,
  sessionID: Session.ID | undefined,
): Promise<RequestPermissionResponse> {
  // Fail closed FIRST when no active OpenCode session owns this ACP permission request.
  if (!sessionID) {
    return selectOption(params.options, ["reject_once", "reject_always"]);
  }

  const toolTitle = params.toolCall?.title ?? "";

  // OpenCode's own bridged MCP tools are checked by OpenCode on execution
  // (either via SessionRunner for delegated tools, or via `permission.assert` in our MCP executor).
  if (
    isOpenCodeMcpToolCall({
      kind: params.toolCall?.kind,
      title: toolTitle,
      rawInput: params.toolCall?.rawInput,
    })
  ) {
    return selectOption(params.options, ["allow_once", "allow_always"], true);
  }

  const action = mapAcpToolToPermissionAction(params.toolCall?.kind, toolTitle);
  const resources: string[] = [];
  if (params.toolCall?.locations) {
    for (const loc of params.toolCall.locations) {
      if (loc.path) resources.push(loc.path);
    }
  }
  if (resources.length === 0) {
    resources.push(toolTitle || action);
  }

  try {
    await permissionDomain.assert({
      sessionID,
      action,
      resources,
      metadata: {
        source: "antigravity-acp",
        toolCallId: params.toolCall?.toolCallId,
        title: toolTitle,
        kind: params.toolCall?.kind,
      },
    } as Parameters<PermissionDomain["assert"]>[0]);

    return selectOption(params.options, ["allow_once", "allow_always"], true);
  } catch {
    return selectOption(params.options, ["reject_once", "reject_always"]);
  }
}
