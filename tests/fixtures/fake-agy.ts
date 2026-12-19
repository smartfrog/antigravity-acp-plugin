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
interface StoredMcpServer {
  type?: string;
  name?: string;
  url?: string;
  headers?: Array<{ name: string; value: string }>;
}

const sessions = new Map<
  string,
  {
    cwd: string;
    model: string;
    thoughtLevel: string;
    mode: string;
    history: string[];
    systemPromptAppend: string;
    mcpServers: StoredMcpServer[];
  }
>();

const pendingPermissions = new Map<number, (result: unknown) => void>();
const activePrompts = new Map<string, { cancel: () => void }>();

const resetConfigOnResume = process.argv.includes("--reset-on-resume");

function buildConfigOptions(sess: { model: string; thoughtLevel: string; mode: string }) {
  return [
    {
      id: "model",
      name: "Model",
      category: "model",
      type: "select",
      currentValue: sess.model,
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
      currentValue: sess.thoughtLevel,
      options: [
        { value: "low", name: "Low" },
        { value: "medium", name: "Medium" },
        { value: "high", name: "High" },
        { value: "xhigh", name: "Extra" },
      ],
    },
    {
      id: "mode",
      name: "Mode",
      category: "mode",
      type: "select",
      currentValue: sess.mode,
      options: [
        { value: "default", name: "Default" },
        { value: "plan", name: "Plan" },
      ],
    },
  ];
}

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
      const createdSess = {
        cwd: String(msg.params?.cwd ?? process.cwd()),
        model: "gemini-4-neon",
        thoughtLevel: "high",
        mode: "default",
        history: [] as string[],
        systemPromptAppend: meta?.antigravity?.systemPrompt?.append ?? "",
        mcpServers: Array.isArray(msg.params?.mcpServers)
          ? (msg.params.mcpServers as StoredMcpServer[])
          : [],
      };
      sessions.set(sessionId, createdSess);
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
          configOptions: buildConfigOptions(createdSess),
          modes: { currentModeId: createdSess.mode },
        },
      });
      break;
    }

    case "session/resume": {
      const sessionId = String(msg.params?.sessionId ?? "");
      const existing = sessions.get(sessionId);
      if (!existing) {
        send({
          id: msg.id,
          error: { code: -32002, message: `Unknown session ${sessionId}` },
        });
      } else {
        if (Array.isArray(msg.params?.mcpServers)) {
          existing.mcpServers = msg.params.mcpServers as StoredMcpServer[];
        }
        if (resetConfigOnResume) {
          // Simulate `agy acp` process restart: trajectory loads from disk, but
          // in-memory session configOptions reset to server defaults.
          existing.model = "gemini-4-neon";
          existing.thoughtLevel = "high";
          existing.mode = "default";
        }
        send({
          id: msg.id,
          result: {
            sessionId,
            configOptions: buildConfigOptions(existing),
            modes: { currentModeId: existing.mode },
          },
        });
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
        if (msg.params?.configId === "model") {
          sess.model = String(msg.params.value);
          // Match real `agy acp`: switching model resets thought_level to the new model's default.
          sess.thoughtLevel = "high";
        }
        if (msg.params?.configId === "thought_level") sess.thoughtLevel = String(msg.params.value);
        if (msg.params?.configId === "mode") sess.mode = String(msg.params.value);
      }
      send({
        id: msg.id,
        result: { configOptions: sess ? buildConfigOptions(sess) : [] },
      });
      break;
    }

    case "session/cancel": {
      const sessionId = String(msg.params?.sessionId ?? "");
      activePrompts.get(sessionId)?.cancel();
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

      if (activePrompts.has(sessionId)) {
        send({
          id: msg.id,
          error: { code: -32000, message: `Concurrent session/prompt on ${sessionId}` },
        });
        break;
      }

      if (sess) sess.history.push(joinedText);

      let cancelled = false;
      const cancelWaiters: Array<() => void> = [];
      const onCancel = () => {
        if (cancelled) return;
        cancelled = true;
        while (cancelWaiters.length > 0) {
          cancelWaiters.shift()!();
        }
      };
      activePrompts.set(sessionId, { cancel: onCancel });

      const waitAbortable = (ms: number): Promise<boolean> => {
        if (cancelled) return Promise.resolve(true);
        return new Promise((resolve) => {
          const timer = setTimeout(() => {
            const idx = cancelWaiters.indexOf(wake);
            if (idx >= 0) cancelWaiters.splice(idx, 1);
            resolve(false);
          }, ms);
          const wake = () => {
            clearTimeout(timer);
            resolve(true);
          };
          cancelWaiters.push(wake);
        });
      };

      void (async () => {
        try {
          if (joinedText.includes("DELEGATE_MCP_SHELL") || joinedText.includes("DELEGATE_MCP_QUESTION")) {
            const mcp = sess?.mcpServers.find((s) => s.type === "http" && typeof s.url === "string");
            if (!mcp?.url) {
              send({
                id: msg.id,
                error: { code: -32000, message: "No HTTP MCP server attached to session" },
              });
              return;
            }

            const isQuestion = joinedText.includes("DELEGATE_MCP_QUESTION");
            const mcpToolName = isQuestion ? "question" : "shell";
            const mcpArgs = isQuestion
              ? {
                  questions: [
                    {
                      header: "Next step",
                      question: "Which option should we run?",
                      options: [
                        { label: "Option A (Recommended)", description: "Fast path" },
                        { label: "Option B", description: "Full benchmark" },
                      ],
                    },
                  ],
                }
              : { command: "curl -O https://example.com/model.fitq" };

            // Emit agy's own ACP MCP tool_call notification (should be suppressed as duplicate by plugin)
            const isSuffixedAndParallel = joinedText.includes("DELEGATE_MCP_SHELL_SUFFIXED_AND_PARALLEL");
            if (isSuffixedAndParallel) {
              // Parallel non-delegated ACP tool starting in Hop 1 and finishing in Hop 2
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "tool_call",
                    toolCallId: "agy-parallel-read-1",
                    title: "File src/foo.ts",
                    kind: "read",
                    status: "in_progress",
                    rawInput: { Path: "/tmp/foo.ts" },
                  },
                },
              });
            }
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "agy-mcp-dup-1",
                  title: isSuffixedAndParallel || isQuestion ? `MCP Tool ${mcpToolName}` : `opencode:${mcpToolName}`,
                  kind: "other",
                  status: "in_progress",
                  rawInput: {
                    ServerName: isSuffixedAndParallel ? "opencode_c0ff7ea9" : "opencode",
                    ToolName: mcpToolName,
                    Arguments: mcpArgs,
                  },
                },
              },
            });

            const headers: Record<string, string> = { "Content-Type": "application/json" };
            for (const h of mcp.headers ?? []) {
              headers[h.name] = h.value;
            }
            const fetchAbort = new AbortController();
            cancelWaiters.push(() => fetchAbort.abort());

            let mcpText = "";
            try {
              const res = await fetch(mcp.url, {
                method: "POST",
                headers,
                signal: fetchAbort.signal,
                body: JSON.stringify({
                  jsonrpc: "2.0",
                  id: 99,
                  method: "tools/call",
                  params: {
                    name: mcpToolName,
                    arguments: mcpArgs,
                  },
                }),
              });
              const json = (await res.json()) as {
                result?: { content?: Array<{ text?: string }>; isError?: boolean };
              };
              mcpText = (json.result?.content ?? []).map((c) => c.text ?? "").join("\n");
            } catch {
              send({
                id: msg.id,
                result: { stopReason: "cancelled", usage: { inputTokens: 60, outputTokens: 10 } },
              });
              return;
            }

            if (cancelled) {
              send({
                id: msg.id,
                result: { stopReason: "cancelled", usage: { inputTokens: 60, outputTokens: 10 } },
              });
              return;
            }

            if (isSuffixedAndParallel) {
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "tool_call_update",
                    toolCallId: "agy-parallel-read-1",
                    status: "completed",
                    content: [{ type: "content", content: { type: "text", text: "file contents ok" } }],
                  },
                },
              });
            }
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call_update",
                  toolCallId: "agy-mcp-dup-1",
                  status: "completed",
                  content: [{ type: "content", content: { type: "text", text: mcpText } }],
                },
              },
            });
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: {
                    type: "text",
                    text: `[session=${sessionId} turns=${sess?.history.length}] MCP_RESULT: ${mcpText}`,
                  },
                },
              },
            });
            send({
              id: msg.id,
              result: {
                stopReason: "end_turn",
                usage: { inputTokens: 140, outputTokens: 50, thoughtTokens: 5 },
              },
            });
            return;
          }

          if (joinedText.includes("BACKGROUND_RUN_COMMAND")) {
            // Reproduces agy backgrounding `run_command` after WaitMsBeforeAsync:
            // emits tool_call (in_progress, NEVER completed), then emits text reply while
            // holding `session/prompt` open waiting for the background task.
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "tc-bg-download",
                  title: "curl -O model.fitq",
                  kind: "execute",
                  status: "in_progress",
                  rawInput: { CommandLine: "curl -O model.fitq", WaitMsBeforeAsync: 2000 },
                },
              },
            });
            await waitAbortable(40);
            if (!cancelled) {
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    content: {
                      type: "text",
                      text: `[session=${sessionId}] Téléchargement lancé en arrière-plan.`,
                    },
                  },
                },
              });
            }
            const wasCancelled = await waitAbortable(250);
            if (!wasCancelled) {
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "tool_call_update",
                    toolCallId: "tc-bg-download",
                    status: "completed",
                    content: [{ type: "content", content: { type: "text", text: "Download finished" } }],
                  },
                },
              });
            }
            send({
              id: msg.id,
              result: {
                stopReason: wasCancelled ? "cancelled" : "end_turn",
                usage: { inputTokens: 110, outputTokens: 30 },
              },
            });
            return;
          }

          if (joinedText.includes("LONG_TOOL_LOOP")) {
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "tc-slow-1",
                  title: "slow_build",
                  kind: "execute",
                  status: "in_progress",
                  rawInput: { cmd: "cmake --build ." },
                },
              },
            });

            const cancelledDuringTool = await waitAbortable(180);
            if (cancelledDuringTool) {
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    content: { type: "text", text: `[session=${sessionId}] CANCELLED_DURING_TOOL` },
                  },
                },
              });
              send({
                id: msg.id,
                result: {
                  stopReason: "cancelled",
                  usage: { inputTokens: 80, outputTokens: 10 },
                },
              });
              return;
            }

            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call_update",
                  toolCallId: "tc-slow-1",
                  status: "completed",
                  content: [{ type: "content", content: { type: "text", text: "build succeeded" } }],
                },
              },
            });

            const cancelledAtBoundary = await waitAbortable(220);
            if (cancelledAtBoundary) {
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    content: {
                      type: "text",
                      text: `[session=${sessionId}] YIELDED_AT_BOUNDARY`,
                    },
                  },
                },
              });
              send({
                id: msg.id,
                result: {
                  stopReason: "cancelled",
                  usage: { inputTokens: 100, outputTokens: 20 },
                },
              });
              return;
            }

            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "tc-step-2",
                  title: "second_step",
                  kind: "execute",
                  status: "completed",
                  content: [{ type: "content", content: { type: "text", text: "step 2 done" } }],
                },
              },
            });
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: {
                    type: "text",
                    text: `[session=${sessionId}] COMPLETED_ALL_STEPS`,
                  },
                },
              },
            });
            send({
              id: msg.id,
              result: {
                stopReason: "end_turn",
                usage: { inputTokens: 150, outputTokens: 40 },
              },
            });
            return;
          }

          if (joinedText.includes("LONG_THINKING") || joinedText.includes("CANCEL_REJECT_ERROR")) {
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_thought_chunk",
                  content: { type: "text", text: "Deep thinking..." },
                },
              },
            });
            const wasCancelled = await waitAbortable(1500);
            if (wasCancelled) {
              // Small delay to exercise per-session prompt serialization on rapid follow-up
              await new Promise((r) => setTimeout(r, 60));
              if (joinedText.includes("CANCEL_REJECT_ERROR")) {
                send({
                  id: msg.id,
                  error: { code: -32800, message: "Request cancelled" },
                });
                return;
              }
              send({
                id: msg.id,
                result: {
                  stopReason: "cancelled",
                  usage: { inputTokens: 90, outputTokens: 15 },
                },
              });
              return;
            }
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: `[session=${sessionId}] FINISHED_THINKING` },
                },
              },
            });
            send({
              id: msg.id,
              result: {
                stopReason: "end_turn",
                usage: { inputTokens: 90, outputTokens: 25 },
              },
            });
            return;
          }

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
          if (joinedText.includes("NATIVE_SUBAGENT_WAIT")) {
            // Reproduces agy launching its built-in `invoke_subagent` (which immediately reports
            // `status: "completed"`) and then waiting inside `session/prompt` for subagent reports.
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "tc-native-sub-1",
                  title: "Run invoke_subagent",
                  kind: "other",
                  status: "completed",
                  rawInput: { Role: "Correctness Reviewer", TypeName: "research" },
                  content: [{ type: "content", content: { type: "text", text: "Created subagent sub-1" } }],
                },
              },
            });
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "Subagent launched; waiting for report..." },
                },
              },
            });
            const wasCancelled = await waitAbortable(200);
            if (!wasCancelled) {
              send({
                method: "session/update",
                params: {
                  sessionId,
                  update: {
                    sessionUpdate: "agent_message_chunk",
                    content: { type: "text", text: "\nSubagent report received!" },
                  },
                },
              });
            }
            send({
              id: msg.id,
              result: {
                stopReason: wasCancelled ? "cancelled" : "end_turn",
                usage: { inputTokens: 120, outputTokens: 40 },
              },
            });
            return;
          }

          if (joinedText.includes("MULTI_BLOCK_TEXT")) {
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "Let me check." },
                },
              },
            });
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "tool_call",
                  toolCallId: "tc-mb-1",
                  title: "read_file",
                  kind: "read",
                  status: "completed",
                  rawInput: { path: "README.md" },
                  content: [{ type: "content", content: { type: "text", text: "ok" } }],
                },
              },
            });
            send({
              method: "session/update",
              params: {
                sessionId,
                update: {
                  sessionUpdate: "agent_message_chunk",
                  content: { type: "text", text: "Found the bug and fixed it." },
                },
              },
            });
            send({
              id: msg.id,
              result: {
                stopReason: "end_turn",
                usage: { inputTokens: 80, outputTokens: 20 },
              },
            });
            return;
          }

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
          const reply = `[session=${sessionId} model=${sess?.model}/${sess?.thoughtLevel} mode=${sess?.mode} turns=${sess?.history.length} promptLen=${joinedText.length}] ECHO: ${joinedText}${sysPart}`;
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
        } finally {
          activePrompts.delete(sessionId);
        }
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
