import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomBytes, timingSafeEqual } from "node:crypto";
import type { McpServer } from "@agentclientprotocol/sdk";
import { PLUGIN_VERSION } from "../config.js";

/**
 * Tools that `agy` already implements natively. Excluded from the OpenCode MCP bridge
 * unless explicitly listed in `delegateTools`.
 */
export const AGY_NATIVE_TOOLS = new Set([
  "read",
  "write",
  "edit",
  "patch",
  "glob",
  "grep",
  "shell",
  "bash",
  "webfetch",
  "websearch",
  "web_fetch",
  "web_search",
]);

export interface BridgedToolDefinition {
  readonly name: string;
  readonly description: string;
  readonly inputSchema: Record<string, unknown>;
}

export type BridgedToolExecutor = (
  toolName: string,
  args: Record<string, unknown>,
  signal: AbortSignal,
) => Promise<{ content: string; isError?: boolean }>;

/**
 * Matches a tool name against a simple glob pattern where `*` matches any sequence of characters.
 */
export function matchesGlobPattern(name: string, pattern: string): boolean {
  const escaped = pattern.replace(/[.+?^${}()|[\]\\]/g, "\\$&").replace(/\*/g, ".*");
  return new RegExp(`^${escaped}$`, "i").test(name);
}

/**
 * Filters OpenCode session tools to remove `agy`'s native tools and any user-configured exclusions.
 * Tools explicitly listed in `delegateTools` (e.g. `shell`, `subagent`) are kept so OpenCode can
 * execute them natively (enabling live TUI streaming and `Ctrl+B` backgrounding).
 */
export function filterBridgedTools(
  tools: Record<string, { description: string; input: Record<string, unknown> }>,
  excludePatterns: readonly string[],
  delegateTools: readonly string[] = [],
): BridgedToolDefinition[] {
  const delegatedLower = new Set(delegateTools.map((t) => t.toLowerCase()));
  const result: BridgedToolDefinition[] = [];
  for (const [name, def] of Object.entries(tools)) {
    const lower = name.toLowerCase();
    if (AGY_NATIVE_TOOLS.has(lower) && !delegatedLower.has(lower)) continue;
    if (excludePatterns.some((pat) => matchesGlobPattern(name, pat))) continue;
    const baseDescription = def.description || `OpenCode tool: ${name}`;
    const isDelegatedShell =
      delegatedLower.has(lower) && (lower === "shell" || lower === "bash");
    const isDelegatedSubagent = delegatedLower.has(lower) && lower === "subagent";
    const isDelegatedQuestion = delegatedLower.has(lower) && lower === "question";
    const description = isDelegatedShell
      ? `[PREFERRED FOR SHELL COMMANDS IN OPENCODE] Use this OpenCode \`${name}\` tool instead of your built-in \`run_command\` so OpenCode streams live terminal output and lets the user move long commands to the background with Ctrl+B (keep blocking timeout <= 120000 ms).\n\n${baseDescription}`
      : isDelegatedSubagent
        ? `[PREFERRED FOR SUBAGENTS IN OPENCODE] Use this OpenCode \`${name}\` tool instead of your built-in \`invoke_subagent\`, \`define_subagent\`, or \`swarm\` so subagents run as independent OpenCode child sessions that are never cancelled by follow-up user messages and let your turn end cleanly.\n\n${baseDescription}`
        : isDelegatedQuestion
          ? `[PREFERRED FOR ASKING THE USER IN OPENCODE] Use this OpenCode \`${name}\` tool instead of your built-in \`ask_question\` so OpenCode renders its native interactive question prompt in the UI.\n\n${baseDescription}`
          : baseDescription;
    result.push({
      name,
      description,
      inputSchema:
        def.input && typeof def.input === "object"
          ? def.input
          : { type: "object", properties: {} },
    });
  }
  return result;
}

interface JsonRpcRequest {
  jsonrpc?: string;
  id?: string | number | null;
  method?: string;
  params?: Record<string, unknown>;
}

interface SessionToolBinding {
  readonly tools: readonly BridgedToolDefinition[];
  readonly executor: BridgedToolExecutor;
}

const MAX_BODY_BYTES = 10 * 1024 * 1024; // 10 MB

class PayloadTooLargeError extends Error {}

function sendJson(res: ServerResponse, status: number, body: unknown, close = false): void {
  if (res.writableEnded) return;
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (close) headers.Connection = "close";
  res.writeHead(status, headers);
  res.end(JSON.stringify(body));
}

function rpcError(id: string | number | null, code: number, message: string) {
  return { jsonrpc: "2.0", id, error: { code, message } };
}

/**
 * Lightweight local Streamable HTTP MCP server bound to 127.0.0.1 with an ephemeral bearer token.
 * Exposes OpenCode's tools to `agy acp` using `mcpCapabilities.http: true` with strict per-session
 * routing via `/mcp/:sessionID`.
 */
export class HttpMcpBridge {
  private server: Server | null = null;
  private port = 0;
  private startPromise: Promise<void> | null = null;
  private startGeneration = 0;
  private readonly token = randomBytes(24).toString("hex");
  private readonly expectedAuthBuf = Buffer.from(`Bearer ${this.token}`, "utf8");
  private readonly bindings = new Map<string, SessionToolBinding>();

  updateTools(
    tools: readonly BridgedToolDefinition[],
    executor: BridgedToolExecutor,
    sessionID: string,
  ): void {
    this.bindings.set(sessionID, { tools, executor });
  }

  removeSession(sessionID: string): void {
    this.bindings.delete(sessionID);
  }

  async ensureStarted(): Promise<void> {
    if (this.server && this.port > 0) return;
    if (!this.startPromise) {
      const gen = this.startGeneration;
      this.startPromise = this.startInternal(gen).finally(() => {
        this.startPromise = null;
      });
    }
    await this.startPromise;
  }

  private async startInternal(gen: number): Promise<void> {
    const server = createServer((req, res) => {
      void this.handleRequest(req, res).catch(() => {
        sendJson(res, 500, { error: "Internal Server Error" });
      });
    });

    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        if (gen !== this.startGeneration) {
          server.closeAllConnections?.();
          server.close(() => reject(new Error("HTTP MCP bridge disposed during startup.")));
          return;
        }
        const addr = server.address();
        if (addr && typeof addr === "object") {
          this.port = addr.port;
          this.server = server;
          resolve();
        } else {
          server.close(() => reject(new Error("Failed to bind HTTP MCP bridge port.")));
        }
      });
    });
  }

  private isAuthorized(header: string | undefined): boolean {
    if (typeof header !== "string") return false;
    const provided = Buffer.from(header, "utf8");
    return (
      provided.byteLength === this.expectedAuthBuf.byteLength &&
      timingSafeEqual(provided, this.expectedAuthBuf)
    );
  }

  toAcpMcpServer(sessionID: string): McpServer | null {
    const binding = this.bindings.get(sessionID);
    if (!this.server || this.port === 0 || !binding || binding.tools.length === 0) return null;
    return {
      type: "http",
      name: "opencode",
      url: `http://127.0.0.1:${this.port}/mcp/${encodeURIComponent(sessionID)}`,
      headers: [{ name: "Authorization", value: `Bearer ${this.token}` }],
    };
  }

  private resolveBinding(urlPath: string | undefined): SessionToolBinding | undefined {
    const clean = (urlPath ?? "").split("?")[0] ?? "";
    if (!clean.startsWith("/mcp/")) return undefined;
    const rawId = clean.slice("/mcp/".length);
    if (!rawId) return undefined;
    try {
      return this.bindings.get(decodeURIComponent(rawId));
    } catch {
      return undefined;
    }
  }

  private async handleRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    if (!this.isAuthorized(req.headers.authorization)) {
      sendJson(res, 401, { error: "Unauthorized" });
      return;
    }

    if (req.method !== "POST") {
      sendJson(res, 405, { error: "Method Not Allowed" });
      return;
    }

    let bodyText: string;
    try {
      bodyText = await readBody(req, MAX_BODY_BYTES);
    } catch (error) {
      const tooLarge = error instanceof PayloadTooLargeError;
      sendJson(
        res,
        tooLarge ? 413 : 400,
        { error: error instanceof Error ? error.message : "Bad Request" },
        tooLarge,
      );
      return;
    }

    let parsed: unknown;
    try {
      parsed = JSON.parse(bodyText);
    } catch {
      sendJson(res, 400, rpcError(null, -32700, "Parse error"));
      return;
    }

    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      sendJson(res, 400, rpcError(null, -32600, "Invalid Request"));
      return;
    }

    const rpc = parsed as JsonRpcRequest;

    // Notifications (no id) get 202 Accepted
    if (rpc.id === undefined) {
      if (!res.writableEnded) {
        res.writeHead(202);
        res.end();
      }
      return;
    }

    if (typeof rpc.method !== "string" || !rpc.method) {
      sendJson(res, 400, rpcError(rpc.id, -32600, "Invalid Request"));
      return;
    }

    const binding = this.resolveBinding(req.url);
    const reqAbort = new AbortController();
    res.once("close", () => {
      if (!res.writableEnded) {
        reqAbort.abort();
      }
    });

    try {
      const result = await this.dispatchRpc(rpc, binding, reqAbort.signal);
      sendJson(res, 200, { jsonrpc: "2.0", id: rpc.id, result });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      sendJson(res, 200, rpcError(rpc.id, -32603, message));
    }
  }

  private async dispatchRpc(
    rpc: JsonRpcRequest,
    binding: SessionToolBinding | undefined,
    reqSignal: AbortSignal,
  ): Promise<unknown> {
    switch (rpc.method) {
      case "initialize":
        return {
          protocolVersion: "2025-03-26",
          capabilities: { tools: { listChanged: false } },
          serverInfo: { name: "opencode", version: PLUGIN_VERSION },
        };

      case "ping":
        return {};

      case "tools/list":
        return {
          tools: (binding?.tools ?? []).map((t) => ({
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema,
          })),
        };

      case "tools/call": {
        const name = String(rpc.params?.name ?? "");
        const rawArgs = rpc.params?.arguments;
        const args =
          rawArgs && typeof rawArgs === "object" && !Array.isArray(rawArgs)
            ? (rawArgs as Record<string, unknown>)
            : {};

        if (!binding?.executor) {
          return {
            content: [{ type: "text", text: `Tool executor unavailable for "${name}".` }],
            isError: true,
          };
        }

        const controller = new AbortController();
        const onReqAbort = () => controller.abort();
        reqSignal.addEventListener("abort", onReqAbort, { once: true });
        const timeout = setTimeout(() => controller.abort(), 165_000); // Under agy's 3-minute MCP limit
        timeout.unref?.();
        try {
          const outcome = await binding.executor(name, args, controller.signal);
          return {
            content: [{ type: "text", text: outcome.content }],
            isError: Boolean(outcome.isError),
          };
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          return {
            content: [{ type: "text", text: `Error executing tool "${name}": ${msg}` }],
            isError: true,
          };
        } finally {
          clearTimeout(timeout);
          reqSignal.removeEventListener("abort", onReqAbort);
        }
      }

      default:
        throw new Error(`Unsupported MCP method: ${rpc.method}`);
    }
  }

  async dispose(): Promise<void> {
    this.startGeneration += 1;
    this.bindings.clear();
    const server = this.server;
    this.server = null;
    this.port = 0;
    if (server) {
      server.closeAllConnections?.();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  }
}

function readBody(req: IncomingMessage, maxBytes: number): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let settled = false;

    const fail = (err: Error) => {
      if (settled) return;
      settled = true;
      reject(err);
    };

    req.on("data", (chunk: Buffer) => {
      if (settled) return;
      totalBytes += chunk.byteLength;
      if (totalBytes > maxBytes) {
        chunks.length = 0;
        req.resume();
        fail(new PayloadTooLargeError("Request body too large"));
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      if (settled) return;
      settled = true;
      resolve(Buffer.concat(chunks).toString("utf8"));
    });
    req.on("error", (err) => fail(err));
    req.on("aborted", () => fail(new Error("Request aborted")));
  });
}
