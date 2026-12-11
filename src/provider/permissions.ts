import type {
  RequestPermissionRequest,
  RequestPermissionResponse,
} from "@agentclientprotocol/sdk";
import type { Plugin } from "@opencode/plugin";
import type { Session } from "@opencode/schema/session";

type PermissionDomain = Plugin.Context["permission"];

export interface ActiveTurnPermissionContext {
  readonly sessionID: Session.ID;
  readonly agent?: string;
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
  turnCtx: ActiveTurnPermissionContext | undefined,
): Promise<RequestPermissionResponse> {
  const allowOnce = params.options.find((o) => o.kind === "allow_once");
  const allowAlways = params.options.find((o) => o.kind === "allow_always");
  const rejectOnce = params.options.find((o) => o.kind === "reject_once");
  const rejectAlways = params.options.find((o) => o.kind === "reject_always");

  const toolTitle = params.toolCall?.title ?? "";

  // OpenCode's own bridged MCP tools are already checked by OpenCode when executed.
  if (toolTitle.toLowerCase().includes("mcp_opencode_")) {
    const pick = allowOnce ?? allowAlways ?? params.options[0];
    if (pick) {
      return { outcome: { outcome: "selected", optionId: pick.optionId } };
    }
    return { outcome: { outcome: "cancelled" } };
  }

  if (!turnCtx) {
    const pick = allowOnce ?? allowAlways ?? params.options[0];
    return pick
      ? { outcome: { outcome: "selected", optionId: pick.optionId } }
      : { outcome: { outcome: "cancelled" } };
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
      sessionID: turnCtx.sessionID,
      action,
      resources,
      metadata: {
        source: "antigravity-acp",
        toolCallId: params.toolCall?.toolCallId,
        title: toolTitle,
        kind: params.toolCall?.kind,
      },
    } as Parameters<PermissionDomain["assert"]>[0]);

    const pick = allowOnce ?? allowAlways ?? params.options[0];
    if (pick) {
      return { outcome: { outcome: "selected", optionId: pick.optionId } };
    }
    return { outcome: { outcome: "cancelled" } };
  } catch {
    const reject = rejectOnce ?? rejectAlways;
    if (reject) {
      return { outcome: { outcome: "selected", optionId: reject.optionId } };
    }
    return { outcome: { outcome: "cancelled" } };
  }
}
