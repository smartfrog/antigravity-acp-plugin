# opencode-antigravity-acp

**OpenCode v2** plugin for using **Google Antigravity** through its official **ACP** server (`agy acp`), with **full context synchronization** when switching models mid-session.

## Key Features

- **Full context continuity (Context Sync Engine)**:
  - **Mid-session switch** (Model X → Antigravity): automatically injects a structured handoff of the OpenCode conversation history via `systemPrompt.append` on `session/new` (avoiding the ~191 KB single `session/prompt` turn limit), within the configured budget (**400,000 tokens by default**, automatically capped at 60% of the target model's context window).
  - **Round-trip switch** (Antigravity → Model X → Antigravity): resumes the existing `agy` session (`session/resume`) and injects **only the delta** of intermediate turns (or automatically falls back to `handoff-new` via `systemPrompt.append` if the delta exceeds the inline limit).
  - **Consecutive turns on Antigravity**: zero overhead — only the new message is sent.
  - **Revert / Edit / Compaction**: automatic divergence detection and clean rebuild.
  - **Cross-provider handoff compatibility**: automatically folds Antigravity's provider-executed tool history into plain assistant text when switching to external providers (`google-interactions`, `gemini`, `anthropic-messages`, `openai-chat`, `bedrock-converse`, etc.).
- **Cooperative mid-turn steering (`steer` vs `queue`)**: observes OpenCode's `session.inbox.*` events and cleanly yields at the next tool boundary whenever a `delivery: "steer"` item arrives (user steering prompts, completed subagent/shell `<background-result>` notices, compaction, or moves) without killing in-flight tools, resuming the same warm `agy` session with its prompt cache intact. `delivery: "queue"` items wait for `end_turn`, matching native OpenCode behavior.
- **All `agy` models exposed by default** (`models: "all"`, configurable to `"gemini"`) under the `antigravity/*` provider, with thinking levels (`low`, `medium`, `high`, `xhigh`) as OpenCode variants.
- **Local HTTP MCP bridge & native OpenCode `Ctrl+B` delegation**:
  - Exposes your OpenCode tools/plugins/MCP servers to `agy` over a per-session local HTTP MCP server (`127.0.0.1` + ephemeral bearer token, no extra Node.js subprocess).
  - By default (`delegateTools: ["shell", "bash", "subagent"]`), `shell` and `subagent` calls from `agy` are delegated back to OpenCode's native `SessionRunner` (`providerExecuted: false`), giving you live TUI output streaming, native permissions, **`Ctrl+B` backgrounding**, and automatic `<background-result>` notifications without blocking `agy`'s `session/prompt`.
- **Native OpenCode permissions**: `session/request_permission` requests from `agy` are routed to `context.permission.assert`.

## Local Installation in OpenCode v2.5+

1. Build the plugin:
```bash
npm install
npm run build
```

2. Add it to `~/.config/opencode/opencode.json`:
```json
{
  "plugins": [
    {
      "package": "/home/fred/projects/antigravity-acp-plugin",
      "options": {
        "models": "all",
        "handoffMaxTokens": 150000,
        "idleTimeout": "15m",
        "tools": true
      }
    }
  ]
}
```

## Options

| Option | Default | Description |
| --- | --- | --- |
| `command` | `"agy"` | Antigravity CLI binary |
| `args` | `[]` | Additional arguments for `agy acp` |
| `models` | `"all"` | `"all"` (Gemini + Claude) or `"gemini"` |
| `idleTimeout` | `"15m"` | Close the `agy` process after inactivity (`0` to disable) |
| `handoffMaxTokens` | `400000` | Estimated token budget for context handoff (capped at 60% of the target model's context window) |
| `handoffMaxChars` | `handoffMaxTokens * 4` | Explicit character limit |
| `tools` | `true` | Expose non-native OpenCode tools to `agy` via HTTP MCP |
| `delegateTools` | `["shell", "bash", "subagent", "question"]` | OpenCode tools delegated back to OpenCode's native `SessionRunner` (`providerExecuted: false`) for live output streaming, interactive `question` forms, and native `Ctrl+B` backgrounding (`[]` to disable) |
| `excludeTools` | `[]` | Glob patterns of tools to exclude from the MCP bridge |
| `systemPromptAppend` | `true` | Note appended to the `agy` system prompt (`string` or `false`) |
| `disableTelemetry` | `true` | Pass `--disable-telemetry` to `agy acp` |
| `forwardSystemPrompt` | `false` | Forward OpenCode's own system prompt (agent definition, instructions) to `agy`, wrapped in `<opencode_system_prompt>` and appended to `systemPrompt.append`, so an OpenCode agent running on Antigravity keeps its role |
| `steer` | `true` | Cooperatively yield at tool boundaries when OpenCode enqueues `delivery: "steer"` inbox items mid-turn (preserving `delivery: "queue"` until `end_turn`) |
| `steerToolGraceMs` | `0` | Optional grace timeout (ms or duration string like `"15s"`) before cancelling a running tool on steer (`0` waits for tool completion, matching native OpenCode) |

## Development & Tests

```bash
npm run typecheck   # Strict TypeScript check
npm test            # Unit + integration tests (fake-agy stdio)
npm run build       # Bundle dist/index.js
npm run smoke       # Smoke test against real `agy acp` (0 quota consumed)
```
