#!/usr/bin/env node
/**
 * Deterministic fake `agy acp` stdio JSON-RPC server for integration testing.
 * Supports: initialize, session/new, session/resume, session/fork, session/close,
 * session/set_config_option, session/prompt, session/cancel, and request_permission.
 */
import * as readline from "node:readline";

interface JsonRpcMsg {
  jsonrpc: "2.0";
  id?: string | number;
  method?: string;
  params?: Record<string, unknown>;
  result?: unknown;
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
let sessionCounter = 0;
let reqCounter = 1000;
const sessions = new Map<
  string,
  {
    cwd: string;
    model: string;
    thoughtLevel: string;
    history: string[];
    systemPromptAppend: string;
  }
>();

const pendingPermissions = new Map<number, (result: unknown) => void>();

function send(msg: Record<string, unknown>): void {
  process.stdout.write(JSON.stringify({ jsonrpc: "2.0", ...msg }) + "\n");
}

rl.on("line", (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let msg: JsonRpcMsg;
  try {
    msg = JSON.parse(trimmed) as JsonRpcMsg;
  } catch {
    return;
  }

  // Response to our server->client permission request
  if (msg.id !== undefined && !msg.method && typeof msg.id === "number") {
    const resolver = pendingPermissions.get(msg.id);
    if (resolver) {
      pendingPermissions.delete(msg.id);
      resolver(msg.result);
    }
    return;
  }

  switch (msg.method) {
    case "initialize": {
      send({
        id: msg.id,
        result: {
          protocolVersion: 1,
          agentCapabilities: {
            loadSession: true,
            promptCapabilities: { image: true, audio: true, embeddedContext: true },
            sessionCapabilities: { resume: {}, close: {}, fork: {} },
            mcpCapabilities: { http: true },
          },
          agentInfo: { name: "Fake Antigravity ACP", version: "1.5.27-test" },
          authMethods: [],
        },
      });
      break;
    }

    case "session/new": {
      const sessionId = `fake-agy-${++sessionCounter}`;
      const meta = msg.params?._meta as
        | { antigravity?: { systemPrompt?: { append?: string } } }
        | undefined;
      sessions.set(sessionId, {
        cwd: String(msg.params?.cwd ?? process.cwd()),
        model: "gemini-4-neon",
        thoughtLevel: "high",
        history: [],
        systemPromptAppend: meta?.antigravity?.systemPrompt?.append ?? "",
      });
      send({
        id: msg.id,
        result: {
          sessionId,
          models: {
            availableModels: [
              { modelId: "gemini-4-neon-low", name: "Gemini 4 Neon (Low)" },
              { modelId: "gemini-4-neon-medium", name: "Gemini 4 Neon (Medium)" },
              { modelId: "gemini-4-neon-high", name: "Gemini 4 Neon (High)" },
              { modelId: "gemini-4-neon-xhigh", name: "Gemini 4 Neon (XHigh)" },
              { modelId: "claude-opus-5-5-medium", name: "Claude Opus 5.5 (Medium)" },
              { modelId: "claude-opus-5-5-high", name: "Claude Opus 5.5 (High)" },
            ],
            currentModelId: "gemini-4-neon-high",
          },
          configOptions: [
            {
              id: "model",
              name: "Model",
              category: "model",
              type: "select",
              currentValue: "gemini-4-neon",
              options: [
                { value: "gemini-4-neon", name: "Gemini 4 Neon" },
                { value: "claude-opus-5-5", name: "Claude Opus 5.5" },
              ],
            },
            {
              id: "thought_level",
              name: "Thinking Level",
              category: "thought_level",
              type: "select",
              currentValue: "high",
              options: [
                { value: "low", name: "Low" },
                { value: "medium", name: "Medium" },
                { value: "high", name: "High" },
                { value: "xhigh", name: "Extra" },
              ],
            },
          ],
        },
      });
      break;
    }

    case "session/resume": {
      const sessionId = String(msg.params?.sessionId ?? "");
      if (!sessions.has(sessionId)) {
        send({
          id: msg.id,
          error: { code: -32002, message: `Unknown session ${sessionId}` },
        });
      } else {
        send({ id: msg.id, result: { sessionId } });
      }
      break;
    }

    case "session/close": {
      const sessionId = String(msg.params?.sessionId ?? "");
      sessions.delete(sessionId);
      send({ id: msg.id, result: {} });
      break;
    }

    case "session/set_config_option": {
      const sessionId = String(msg.params?.sessionId ?? "");
      const sess = sessions.get(sessionId);
      if (sess) {
        if (msg.params?.configId === "model") sess.model = String(msg.params.value);
        if (msg.params?.configId === "thought_level") sess.thoughtLevel = String(msg.params.value);
      }
      send({ id: msg.id, result: { configOptions: [] } });
      break;
    }

    case "session/prompt": {
      const sessionId = String(msg.params?.sessionId ?? "");
      const sess = sessions.get(sessionId);
      const promptBlocks = Array.isArray(msg.params?.prompt)
        ? (msg.params.prompt as Array<{ type: string; text?: string }>)
        : [];
      const joinedText = promptBlocks
        .filter((b) => b.type === "text" && typeof b.text === "string")
        .map((b) => b.text!)
        .join("\n");

      if (sess) sess.history.push(joinedText);

      void (async () => {
        // Trigger a permission request if the prompt asks for it
        if (joinedText.includes("TRIGGER_PERMISSION")) {
          const permId = ++reqCounter;
          const permPromise = new Promise<unknown>((resolve) => {
            pendingPermissions.set(permId, resolve);
          });
          send({
            id: permId,
            method: "session/request_permission",
            params: {
              sessionId,
              toolCall: {
                toolCallId: "perm-tc-1",
                title: "Run shell command: echo hi",
                kind: "execute",
              },
              options: [
                { optionId: "allow", name: "Allow once", kind: "allow_once" },
                { optionId: "reject", name: "Reject", kind: "reject_once" },
              ],
            },
          });
          await permPromise;
        }

        // Emit thinking chunk
        send({
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "agent_thought_chunk",
              content: { type: "text", text: "Thinking about the request..." },
            },
          },
        });

        // Emit a native tool call + completion
        send({
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "tool_call",
              toolCallId: "tc-read-1",
              title: "read_file",
              kind: "read",
              status: "in_progress",
              rawInput: { path: "README.md" },
            },
          },
        });

        send({
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "tool_call_update",
              toolCallId: "tc-read-1",
              status: "completed",
              content: [{ type: "content", content: { type: "text", text: "file contents" } }],
            },
          },
        });

        // Echo back what we received (including sessionId and turn count) so tests can assert exact handoff/delta behavior
        const sysPart =
          sess?.history.length === 1 && sess.systemPromptAppend
            ? `\n[SYS_APPEND_LEN=${sess.systemPromptAppend.length}] ${sess.systemPromptAppend}`
            : "";
        const reply = `[session=${sessionId} model=${sess?.model}/${sess?.thoughtLevel} turns=${sess?.history.length} promptLen=${joinedText.length}] ECHO: ${joinedText}${sysPart}`;
        send({
          method: "session/update",
          params: {
            sessionId,
            update: {
              sessionUpdate: "agent_message_chunk",
              content: { type: "text", text: reply },
            },
          },
        });

        if (joinedText.includes("MULTI_STEP_USAGE")) {
          // Simulate agy acp emitting per-step context window usage_update notifications
          // followed by a cumulative multi-step PromptResponse.usage (like a 42-step agentic turn).
          for (const used of [0, 9221, 180_000]) {
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "usage_update",
                  used,
                  size: 1_048_576,
                },
              },
            });
          }

          send({
            id: msg.id,
            result: {
              stopReason: "end_turn",
              usage: {
                inputTokens: 200_000,
                cachedReadTokens: 9_685_056,
                cachedWriteTokens: 0,
                outputTokens: 49_684,
                thoughtTokens: 37_638,
                totalTokens: 9_934_740,
              },
            },
          });
          return;
        }

        send({
          id: msg.id,
          result: {
            stopReason: "end_turn",
            usage: { inputTokens: 120, outputTokens: 45, thoughtTokens: 10 },
          },
        });
      })();
      break;
    }

    default:
      if (msg.id !== undefined) {
        send({ id: msg.id, result: {} });
      }
      break;
  }
});
