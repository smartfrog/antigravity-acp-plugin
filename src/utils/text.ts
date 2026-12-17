/**
 * Shared text formatting, safe JSON serialization, AI SDK tool-output rendering,
 * and abortable sleep helpers.
 */

export interface FormattedToolOutcome {
  readonly content: string;
  readonly isError?: boolean;
}

/**
 * Truncates long strings in the middle so both the start (~65%) and end (~35%) remain visible.
 */
export function truncateMiddle(text: string, maxChars: number): string {
  if (text.length <= maxChars) return text;
  const marker = `\n... [truncated ${text.length - maxChars} chars] ...\n`;
  if (maxChars <= marker.length + 8) {
    return text.slice(0, Math.max(0, maxChars));
  }
  const keep = maxChars - marker.length;
  const head = Math.floor(keep * 0.65);
  const tail = keep - head;
  return text.slice(0, head) + marker + text.slice(text.length - tail);
}

/**
 * Safely converts an unknown value to a string without throwing on circular references.
 */
export function safeStringify(value: unknown, space?: number): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value, null, space);
  } catch {
    return String(value);
  }
}

/**
 * Safely serializes tool arguments into a JSON object string (defaulting to `"{}"`).
 */
export function safeJsonInput(value: unknown): string {
  try {
    return JSON.stringify(value ?? {});
  } catch {
    return "{}";
  }
}

/**
 * Formats an AI SDK v3 `LanguageModelV3ToolResultPart["output"]` value into plain text + error flag.
 */
export function formatAiSdkToolOutput(output: unknown, jsonSpace?: number): FormattedToolOutcome {
  if (output == null) return { content: "" };
  if (typeof output === "string") return { content: output };

  if (typeof output === "object" && "type" in output) {
    const typed = output as { type: string; value?: unknown; reason?: string };
    switch (typed.type) {
      case "text":
        return { content: String(typed.value ?? "") };
      case "error":
        return { content: safeStringify(typed.value, jsonSpace), isError: true };
      case "error-text":
        return { content: String(typed.value ?? "Tool failed"), isError: true };
      case "json":
        return { content: safeStringify(typed.value, jsonSpace) };
      case "error-json":
        return { content: safeStringify(typed.value, jsonSpace), isError: true };
      case "execution-denied":
        return {
          content: typed.reason
            ? `Tool execution denied: ${typed.reason}`
            : "Tool execution denied by user.",
          isError: true,
        };
      case "content":
        if (Array.isArray(typed.value)) {
          const pieces: string[] = [];
          for (const item of typed.value) {
            if (item && typeof item === "object") {
              const obj = item as {
                type?: string;
                text?: string;
                mediaType?: string;
                mime?: string;
                name?: string;
              };
              if (obj.type === "text" && typeof obj.text === "string") {
                pieces.push(obj.text);
              } else if (obj.type === "file") {
                const label = obj.name || obj.mime || obj.mediaType || "file";
                pieces.push(`[file: ${label}]`);
              } else if (obj.type) {
                const media = obj.mediaType || obj.mime;
                pieces.push(`[${obj.type}${media ? ` (${media})` : ""}]`);
              }
            }
          }
          return { content: pieces.join("\n") };
        }
        break;
      default:
        break;
    }
  }

  return { content: safeStringify(output, jsonSpace) };
}

/**
 * Resolves after `ms` milliseconds or immediately when `signal` aborts.
 */
export function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    timer.unref?.();
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}
