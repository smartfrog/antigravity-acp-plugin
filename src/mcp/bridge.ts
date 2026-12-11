import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomBytes } from "node:crypto";
import type { McpServer } from "@agentclientprotocol/sdk";

/**
 * Tools that `agy` already implements natively. We exclude these from the OpenCode MCP bridge
 * so `agy` uses its own optimized filesystem/shell/search tools without confusion.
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
 */
export function filterBridgedTools(
  tools: Record<string, { description: string; input: Record<string, unknown> }>,
  excludePatterns: readonly string[],
): BridgedToolDefinition[] {
  const result: BridgedToolDefinition[] = [];
  for (const [name, def] of Object.entries(tools)) {
    const lower = name.toLowerCase();
    if (AGY_NATIVE_TOOLS.has(lower)) continue;
    if (excludePatterns.some((pat) => matchesGlobPattern(name, pat))) continue;
    result.push({
      name,
      description: def.description || `OpenCode tool: ${name}`,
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
  method: string;
  params?: Record<string, unknown>;
}

/**
 * Lightweight local Streamable HTTP MCP server bound to 127.0.0.1 with an ephemeral bearer token.
 * Exposes OpenCode's non-native tools to `agy acp` using `mcpCapabilities.http: true`
 * without spawning any child Node.js process.
 */
export class HttpMcpBridge {
  private server: Server | null = null;
  private port = 0;
  private readonly token = randomBytes(24).toString("hex");
  private tools: BridgedToolDefinition[] = [];
  private executor: BridgedToolExecutor | null = null;

  updateTools(tools: BridgedToolDefinition[], executor: BridgedToolExecutor): void {
    this.tools = tools;
    this.executor = executor;
  }

  get hasTools(): boolean {
    return this.tools.length > 0;
  }

  async ensureStarted(): Promise<void> {
    if (this.server && this.port > 0) return;

    const server = createServer((req, res) => {
      void this.handleRequest(req, res);
    });

    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", () => {
        const addr = server.address();
        if (addr && typeof addr === "object") {
          this.port = addr.port;
          this.server = server;
          resolve();
        } else {
          reject(new Error("Failed to bind HTTP MCP bridge port."));
        }
      });
    });
  }

  toAcpMcpServer(): McpServer | null {
    if (!this.server || this.port === 0 || this.tools.length === 0) return null;
    return {
      type: "http",
      name: "opencode",
      url: `http://127.0.0.1:${this.port}/mcp`,
      headers: [{ name: "Authorization", value: `Bearer ${this.token}` }],
    };
  }

  private async handleRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
    if (req.headers.authorization !== `Bearer ${this.token}`) {
      res.writeHead(401, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "Unauthorized" }));
      return;
    }

    if (req.method === "GET") {
      // Optional SSE check — return 405 so client sticks to Streamable HTTP POST JSON-RPC.
      res.writeHead(405, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "Method Not Allowed" }));
      return;
    }

    if (req.method !== "POST") {
      res.writeHead(405);
      res.end();
      return;
    }

    const bodyText = await readBody(req);
    let rpc: JsonRpcRequest;
    try {
      rpc = JSON.parse(bodyText) as JsonRpcRequest;
    } catch {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32700, message: "Parse error" } }));
      return;
    }

    // Notifications (no id) get 202 Accepted
    if (rpc.id === undefined) {
      res.writeHead(202);
      res.end();
      return;
    }

    try {
      const result = await this.dispatchRpc(rpc);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ jsonrpc: "2.0", id: rpc.id, result }));
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          jsonrpc: "2.0",
          id: rpc.id,
          error: { code: -32603, message },
        }),
      );
    }
  }

  private async dispatchRpc(rpc: JsonRpcRequest): Promise<unknown> {
    switch (rpc.method) {
      case "initialize":
        return {
          protocolVersion: "2025-03-26",
          capabilities: { tools: { listChanged: false } },
          serverInfo: { name: "opencode", version: "0.1.0" },
        };

      case "ping":
        return {};

      case "tools/list":
        return {
          tools: this.tools.map((t) => ({
            name: t.name,
            description: t.description,
            inputSchema: t.inputSchema,
          })),
        };

      case "tools/call": {
        const name = String(rpc.params?.name ?? "");
        const args =
          rpc.params?.arguments && typeof rpc.params.arguments === "object"
            ? (rpc.params.arguments as Record<string, unknown>)
            : {};

        if (!this.executor) {
          return {
            content: [{ type: "text", text: `Tool executor unavailable for "${name}".` }],
            isError: true,
          };
        }

        const controller = new AbortController();
        const timeout = setTimeout(() => controller.abort(), 165_000); // Under agy's 3-minute MCP limit
        timeout.unref?.();
        try {
          const outcome = await this.executor(name, args, controller.signal);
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
        }
      }

      default:
        throw new Error(`Unsupported MCP method: ${rpc.method}`);
    }
  }

  async dispose(): Promise<void> {
    const server = this.server;
    this.server = null;
    this.port = 0;
    if (server) {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  }
}

function readBody(req: IncomingMessage): Promise<string> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer) => chunks.push(chunk));
    req.on("end", () => resolve(Buffer.concat(chunks).toString("utf8")));
    req.on("error", reject);
  });
}
