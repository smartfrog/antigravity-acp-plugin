import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { Readable, Writable } from "node:stream";
import {
  client as createAcpClient,
  ndJsonStream,
  PROTOCOL_VERSION,
  type ClientConnection,
  type ContentBlock,
  type InitializeResponse,
  type McpServer,
  type NewSessionResponse,
  type PromptResponse,
  type RequestPermissionRequest,
  type RequestPermissionResponse,
  type SessionNotification,
  type SetSessionConfigOptionResponse,
} from "@agentclientprotocol/sdk";
import { PLUGIN_ID, PLUGIN_VERSION, type PluginConfig } from "../config.js";

export type SessionUpdateHandler = (notification: SessionNotification) => void;
export type PermissionHandler = (
  params: RequestPermissionRequest,
) => Promise<RequestPermissionResponse>;

export interface AcpNewSessionOptions {
  cwd: string;
  mcpServers?: McpServer[];
  systemPromptAppend?: string;
}

export interface AcpResumeSessionOptions {
  sessionId: string;
  cwd: string;
  mcpServers?: McpServer[];
}

export interface AcpForkSessionOptions {
  sessionId: string;
  cwd: string;
  mcpServers?: McpServer[];
}

export type RawSessionResponse = NewSessionResponse & {
  models?: {
    availableModels?: Array<{ modelId: string; name?: string; description?: string }>;
    currentModelId?: string;
  };
};

/**
 * Manages a single `agy acp` subprocess over stdio JSON-RPC using `@agentclientprotocol/sdk` v2.
 * Supports lazy startup, idle timeout shutdown, automatic recovery on crash,
 * per-session update listeners, and permission routing.
 */
export class AcpClientManager {
  private readonly config: PluginConfig;
  private process: ChildProcessWithoutNullStreams | null = null;
  private connection: ClientConnection | null = null;
  private initResponse: InitializeResponse | null = null;
  private startPromise: Promise<void> | null = null;

  private readonly sessionListeners = new Map<string, Set<SessionUpdateHandler>>();
  private readonly sessionPromptChains = new Map<string, Promise<void>>();
  private permissionHandler: PermissionHandler | null = null;
  private activeTurns = 0;
  private idleTimer: NodeJS.Timeout | null = null;
  private stderrTail: string[] = [];

  constructor(config: PluginConfig) {
    this.config = config;
  }

  setPermissionHandler(handler: PermissionHandler): void {
    this.permissionHandler = handler;
  }

  get capabilities(): InitializeResponse["agentCapabilities"] | undefined {
    return this.initResponse?.agentCapabilities;
  }

  get isRunning(): boolean {
    return this.process !== null && this.process.exitCode === null && !this.process.killed;
  }

  /**
   * Ensures `agy acp` is spawned and initialized.
   */
  async ensureStarted(): Promise<InitializeResponse> {
    if (this.isRunning && this.connection && this.initResponse) {
      this.touchActivity();
      return this.initResponse;
    }
    if (!this.startPromise) {
      this.startPromise = this.startInternal().finally(() => {
        this.startPromise = null;
      });
    }
    await this.startPromise;
    if (!this.initResponse) {
      throw new Error("Failed to initialize agy acp server.");
    }
    return this.initResponse;
  }

  private async startInternal(): Promise<void> {
    this.clearIdleTimer();
    this.stderrTail = [];

    const args = ["acp"];
    if (this.config.disableTelemetry && !this.config.args.includes("--disable-telemetry")) {
      args.push("--disable-telemetry");
    }
    args.push(...this.config.args);

    const child = spawn(this.config.command, args, {
      stdio: ["pipe", "pipe", "pipe"],
      env: process.env,
    });

    this.process = child;

    child.stderr.on("data", (chunk: Buffer) => {
      const text = chunk.toString("utf8").trim();
      if (text) {
        this.stderrTail.push(text);
        if (this.stderrTail.length > 20) this.stderrTail.shift();
      }
    });

    child.on("exit", () => {
      if (this.process === child) {
        this.process = null;
        this.connection = null;
        this.initResponse = null;
        this.sessionPromptChains.clear();
        this.clearIdleTimer();
      }
    });

    child.on("error", () => {
      if (this.process === child) {
        this.process = null;
        this.connection = null;
        this.initResponse = null;
        this.sessionPromptChains.clear();
        this.clearIdleTimer();
      }
    });

    const input = Writable.toWeb(child.stdin) as WritableStream<Uint8Array>;
    const output = Readable.toWeb(child.stdout) as ReadableStream<Uint8Array>;
    const stream = ndJsonStream(input, output);

    const app = createAcpClient()
      .onNotification("session/update", (ctx) => {
        const params = ctx.params;
        const listeners = this.sessionListeners.get(params.sessionId);
        if (listeners) {
          for (const listener of listeners) {
            try {
              listener(params);
            } catch {
              // Isolate listener errors so ACP stream continues cleanly.
            }
          }
        }
      })
      .onRequest(
        "session/request_permission",
        async (ctx): Promise<RequestPermissionResponse> => {
          const params = ctx.params;
          if (this.permissionHandler) {
            return this.permissionHandler(params);
          }
          const allowOption =
            params.options.find((o) => o.kind === "allow_once") ??
            params.options.find((o) => o.kind === "allow_always") ??
            params.options[0];
          if (allowOption) {
            return { outcome: { outcome: "selected", optionId: allowOption.optionId } };
          }
          return { outcome: { outcome: "cancelled" } };
        },
      );

    const connection = app.connect(stream);
    this.connection = connection;

    try {
      this.initResponse = await connection.agent.request("initialize", {
        protocolVersion: PROTOCOL_VERSION,
        clientCapabilities: {},
        clientInfo: {
          name: PLUGIN_ID,
          version: PLUGIN_VERSION,
        },
      });
      this.touchActivity();
    } catch (error) {
      await this.stopProcess();
      const stderrMsg = this.stderrTail.join("\n");
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(
        `Failed to start/initialize "${this.config.command} ${args.join(" ")}": ${detail}${
          stderrMsg ? `\nstderr: ${stderrMsg}` : ""
        }`,
      );
    }
  }

  subscribeSession(sessionId: string, handler: SessionUpdateHandler): () => void {
    let set = this.sessionListeners.get(sessionId);
    if (!set) {
      set = new Set();
      this.sessionListeners.set(sessionId, set);
    }
    set.add(handler);
    return () => {
      set?.delete(handler);
      if (set && set.size === 0) {
        this.sessionListeners.delete(sessionId);
      }
    };
  }

  async newSession(options: AcpNewSessionOptions): Promise<RawSessionResponse> {
    await this.ensureStarted();
    this.touchActivity();
    const params: {
      cwd: string;
      mcpServers: McpServer[];
      _meta?: Record<string, unknown>;
    } = {
      cwd: options.cwd,
      mcpServers: options.mcpServers ?? [],
    };
    if (options.systemPromptAppend) {
      params._meta = {
        antigravity: {
          systemPrompt: {
            append: options.systemPromptAppend,
          },
        },
      };
    }
    const result = await this.connection!.agent.request("session/new", params);
    return result as RawSessionResponse;
  }

  async resumeSession(options: AcpResumeSessionOptions): Promise<RawSessionResponse> {
    await this.ensureStarted();
    this.touchActivity();
    return await this.connection!.agent.request<RawSessionResponse>("session/resume", {
      sessionId: options.sessionId,
      cwd: options.cwd,
      mcpServers: options.mcpServers ?? [],
    });
  }

  async forkSession(options: AcpForkSessionOptions): Promise<RawSessionResponse> {
    await this.ensureStarted();
    this.touchActivity();
    return await this.connection!.agent.request<RawSessionResponse>("session/fork", {
      sessionId: options.sessionId,
      cwd: options.cwd,
      mcpServers: options.mcpServers ?? [],
    });
  }

  async closeSession(sessionId: string): Promise<void> {
    if (!this.isRunning || !this.connection) return;
    try {
      await this.connection.agent.request("session/close", { sessionId });
    } catch {
      // Ignore close errors for already-closed sessions.
    }
  }

  async setConfigOption(
    sessionId: string,
    configId: string,
    value: string,
  ): Promise<SetSessionConfigOptionResponse | undefined> {
    if (!this.isRunning || !this.connection) return undefined;
    this.touchActivity();
    try {
      return await this.connection.agent.request("session/set_config_option", {
        sessionId,
        configId,
        value,
      });
    } catch {
      // Some models do not support every config option (e.g., orchestrator has no thought_level).
      return undefined;
    }
  }

  async prompt(
    sessionId: string,
    promptBlocks: ContentBlock[],
    signal?: AbortSignal,
  ): Promise<PromptResponse> {
    if (signal?.aborted) {
      throw new Error("Aborted before prompt started.");
    }

    // Serialize `session/prompt` per ACP session so a follow-up turn (e.g. after Soft-Yield or
    // manual `Esc` cancel) never races with an in-flight `session/cancel` on the same sessionId.
    const previous = this.sessionPromptChains.get(sessionId);
    let releaseTurn!: () => void;
    const turnGate = new Promise<void>((resolve) => {
      releaseTurn = resolve;
    });
    this.sessionPromptChains.set(sessionId, turnGate);

    try {
      if (previous) {
        await waitForPromiseAbortable(previous, signal);
      }
      if (signal?.aborted) {
        throw new Error("Aborted before prompt started.");
      }

      await this.ensureStarted();
      this.activeTurns += 1;
      this.clearIdleTimer();

      const onAbort = () => {
        void this.cancel(sessionId);
      };
      if (signal) {
        if (signal.aborted) {
          this.activeTurns = Math.max(0, this.activeTurns - 1);
          this.touchActivity();
          throw new Error("Aborted before prompt started.");
        }
        signal.addEventListener("abort", onAbort, { once: true });
      }

      try {
        return await this.connection!.agent.request("session/prompt", {
          sessionId,
          prompt: promptBlocks,
        });
      } finally {
        if (signal) {
          signal.removeEventListener("abort", onAbort);
        }
        this.activeTurns = Math.max(0, this.activeTurns - 1);
        this.touchActivity();
      }
    } finally {
      releaseTurn();
      if (this.sessionPromptChains.get(sessionId) === turnGate) {
        this.sessionPromptChains.delete(sessionId);
      }
    }
  }

  async cancel(sessionId: string): Promise<void> {
    if (!this.isRunning || !this.connection) return;
    try {
      await this.connection.agent.notify("session/cancel", { sessionId });
    } catch {
      // Ignore cancel errors if turn already ended.
    }
  }

  private touchActivity(): void {
    this.clearIdleTimer();
    if (this.config.idleTimeoutMs <= 0 || this.activeTurns > 0) return;
    this.idleTimer = setTimeout(() => {
      if (this.activeTurns === 0) {
        void this.stopProcess();
      }
    }, this.config.idleTimeoutMs);
    this.idleTimer.unref?.();
  }

  private clearIdleTimer(): void {
    if (this.idleTimer) {
      clearTimeout(this.idleTimer);
      this.idleTimer = null;
    }
  }

  async stopProcess(): Promise<void> {
    this.clearIdleTimer();
    this.sessionPromptChains.clear();
    const child = this.process;
    this.process = null;
    this.connection = null;
    this.initResponse = null;
    if (child && child.exitCode === null && !child.killed) {
      try {
        child.kill("SIGTERM");
      } catch {
        // Ignore kill error
      }
    }
  }

  async dispose(): Promise<void> {
    this.sessionListeners.clear();
    await this.stopProcess();
  }
}

function waitForPromiseAbortable(promise: Promise<void>, signal?: AbortSignal): Promise<void> {
  if (!signal) return promise.catch(() => {});
  if (signal.aborted) return Promise.resolve();
  return new Promise<void>((resolve) => {
    const onAbort = () => resolve();
    signal.addEventListener("abort", onAbort, { once: true });
    promise.finally(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    });
  });
}
