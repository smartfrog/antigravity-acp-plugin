export type InboxEventType =
  | "session.inbox.enqueued"
  | "session.inbox.delivery.changed"
  | "session.inbox.delivered"
  | "session.inbox.cancelled"
  | "session.step.started"
  | "session.execution.interrupted";

export const STEER_EVENT_TYPES: readonly InboxEventType[] = [
  "session.inbox.enqueued",
  "session.inbox.delivery.changed",
  "session.inbox.delivered",
  "session.inbox.cancelled",
  "session.step.started",
  "session.execution.interrupted",
] as const;

export interface SteerInboxEvent {
  readonly type: string;
  readonly data?: {
    readonly sessionID?: string;
    readonly inboxID?: string;
    readonly delivery?: "steer" | "queue" | string;
    readonly item?: {
      readonly type?: string;
      readonly delivery?: "steer" | "queue" | string;
    };
    readonly model?: {
      readonly providerID?: string;
    };
  };
}

export interface ActiveTurnSteerHandle {
  /**
   * Notifies an active Antigravity turn whether at least one undelivered `delivery: "steer"`
   * inbox item is waiting for the session, and whether at least one of those items is a
   * user-authored prompt (`type === "user"`).
   */
  readonly onSteerStateChange: (hasPendingSteer: boolean, hasUserSteer: boolean) => void;
}

export interface SteerCoordinatorOptions {
  /**
   * Small coalescing window (ms) before notifying an active turn of pending steer items.
   * Serves two purposes:
   * 1. Lets an in-flight `session.inbox.delivered` event for the turn's own starting prompt
   *    drain before we decide an item is still undelivered.
   * 2. Batches bursts (e.g. multiple subagents completing within milliseconds) into one yield.
   */
  readonly debounceMs?: number;
  /** Initial reconnect delay (ms) if the OpenCode event subscription stream ends unexpectedly. */
  readonly reconnectBaseMs?: number;
  /** Maximum reconnect delay (ms). */
  readonly reconnectMaxMs?: number;
  /** Optional callback fired when OpenCode reports `session.execution.interrupted` (e.g. Esc during a delegated tool). */
  readonly onSessionInterrupted?: (sessionID: string) => void;
}

export type EventStreamSubscribe = (options: {
  readonly types: ReadonlyArray<InboxEventType>;
  readonly signal: AbortSignal;
}) => AsyncIterable<SteerInboxEvent>;

interface ActiveTurnEntry {
  readonly handle: ActiveTurnSteerHandle;
  notifiedPending: boolean;
  notifiedUserSteer: boolean;
  debounceTimer: NodeJS.Timeout | null;
}

const DEFAULT_DEBOUNCE_MS = 150;
const DEFAULT_RECONNECT_BASE_MS = 250;
const DEFAULT_RECONNECT_MAX_MS = 5_000;

/**
 * Coordinates OpenCode's `session.inbox.*` lifecycle events with active `agy acp` turns.
 *
 * Behavior matches OpenCode's native agent loop:
 * - Any `delivery: "steer"` item (`user`, `synthetic`, `compaction`, `move`) triggers a
 *   cooperative Soft-Yield notification for an active Antigravity turn on that session.
 * - Any `delivery: "queue"` item is ignored while the turn runs (it waits for `end_turn`).
 * - Cancelling an inbox item or switching it from `"steer"` to `"queue"` clears the pending
 *   yield request if no other steer items remain.
 */
export class SteerCoordinator {
  private readonly debounceMs: number;
  private readonly reconnectBaseMs: number;
  private readonly reconnectMaxMs: number;
  private readonly onSessionInterrupted?: (sessionID: string) => void;

  private readonly pendingSteerBySession = new Map<string, Map<string, string>>();
  private readonly itemTypeByInboxId = new Map<string, string>();
  private readonly activeTurns = new Map<string, ActiveTurnEntry>();

  private abortController: AbortController | null = null;
  private loopPromise: Promise<void> | null = null;
  private disposed = false;

  constructor(options: SteerCoordinatorOptions = {}) {
    this.debounceMs = Math.max(0, options.debounceMs ?? DEFAULT_DEBOUNCE_MS);
    this.reconnectBaseMs = Math.max(10, options.reconnectBaseMs ?? DEFAULT_RECONNECT_BASE_MS);
    this.reconnectMaxMs = Math.max(
      this.reconnectBaseMs,
      options.reconnectMaxMs ?? DEFAULT_RECONNECT_MAX_MS,
    );
    this.onSessionInterrupted = options.onSessionInterrupted;
  }

  /**
   * Starts a background loop consuming OpenCode's filtered `session.inbox.*` / `session.step.started`
   * events with bounded backoff reconnect on transient stream closure.
   */
  attachEventStream(subscribe: EventStreamSubscribe): void {
    if (this.disposed || this.abortController) return;
    const ac = new AbortController();
    this.abortController = ac;
    this.loopPromise = this.runEventLoop(subscribe, ac.signal);
  }

  private async runEventLoop(
    subscribe: EventStreamSubscribe,
    signal: AbortSignal,
  ): Promise<void> {
    let delayMs = this.reconnectBaseMs;
    let isReconnect = false;
    while (!signal.aborted && !this.disposed) {
      let receivedAny = false;
      if (isReconnect) {
        // Clear cached pending IDs across SSE disconnects so we never hold stale IDs
        // whose `delivered`/`cancelled` events were missed while disconnected.
        this.pendingSteerBySession.clear();
        this.itemTypeByInboxId.clear();
      }
      try {
        const iterable = subscribe({
          types: STEER_EVENT_TYPES,
          signal,
        });
        for await (const event of iterable) {
          if (signal.aborted || this.disposed) break;
          receivedAny = true;
          delayMs = this.reconnectBaseMs;
          this.handleEvent(event);
        }
      } catch {
        // Ignore abort errors or transient stream errors and reconnect with backoff.
      }
      if (signal.aborted || this.disposed) break;
      isReconnect = true;
      await sleepAbortable(receivedAny ? this.reconnectBaseMs : delayMs, signal);
      delayMs = Math.min(this.reconnectMaxMs, delayMs * 2);
    }
  }

  /**
   * Processes a single OpenCode session event. Public for deterministic unit testing.
   */
  handleEvent(event: SteerInboxEvent): void {
    if (this.disposed || !event || typeof event !== "object") return;
    const data = event.data;
    const sessionID = data?.sessionID;
    if (typeof sessionID !== "string" || !sessionID) return;

    switch (event.type) {
      case "session.inbox.enqueued": {
        const inboxID = data?.inboxID;
        const delivery = data?.item?.delivery;
        const itemType = typeof data?.item?.type === "string" ? data.item.type : "unknown";
        if (typeof inboxID !== "string" || !inboxID) return;
        this.itemTypeByInboxId.set(inboxID, itemType);
        if (delivery === "steer") {
          this.addPendingSteer(sessionID, inboxID, itemType);
        } else if (delivery === "queue") {
          this.removePendingSteer(sessionID, inboxID, false);
        }
        break;
      }

      case "session.inbox.delivery.changed": {
        const inboxID = data?.inboxID;
        const delivery = data?.delivery;
        if (typeof inboxID !== "string" || !inboxID) return;
        if (delivery === "steer") {
          const itemType = this.itemTypeByInboxId.get(inboxID) ?? "user";
          this.addPendingSteer(sessionID, inboxID, itemType);
        } else if (delivery === "queue") {
          this.removePendingSteer(sessionID, inboxID, false);
        }
        break;
      }

      case "session.inbox.delivered":
      case "session.inbox.cancelled": {
        const inboxID = data?.inboxID;
        if (typeof inboxID !== "string" || !inboxID) return;
        this.removePendingSteer(sessionID, inboxID, true);
        break;
      }

      case "session.step.started": {
        // Re-evaluate pending steer items after step start (at this point in OpenCode's
        // durable event sequence, the starting prompt's `session.inbox.delivered` has already
        // been processed, so any remaining steer ID is genuinely waiting for this turn).
        const entry = this.activeTurns.get(sessionID);
        if (
          entry &&
          this.hasPendingSteer(sessionID) &&
          (!entry.notifiedPending ||
            (this.hasPendingUserSteer(sessionID) && !entry.notifiedUserSteer)) &&
          !entry.debounceTimer
        ) {
          this.scheduleNotifyPending(sessionID, entry);
        }
        break;
      }

      case "session.execution.interrupted": {
        try {
          this.onSessionInterrupted?.(sessionID);
        } catch {
          // Isolate callback errors.
        }
        break;
      }

      default:
        break;
    }
  }

  /**
   * Registers an active Antigravity turn for `sessionID` and returns an idempotent cleanup callback.
   */
  registerTurn(sessionID: string, handle: ActiveTurnSteerHandle): () => void {
    const prev = this.activeTurns.get(sessionID);
    if (prev?.debounceTimer) {
      clearTimeout(prev.debounceTimer);
      prev.debounceTimer = null;
    }

    const entry: ActiveTurnEntry = {
      handle,
      notifiedPending: false,
      notifiedUserSteer: false,
      debounceTimer: null,
    };
    this.activeTurns.set(sessionID, entry);

    if (this.hasPendingSteer(sessionID)) {
      this.scheduleNotifyPending(sessionID, entry);
    }

    return () => {
      const current = this.activeTurns.get(sessionID);
      if (current === entry) {
        if (entry.debounceTimer) {
          clearTimeout(entry.debounceTimer);
          entry.debounceTimer = null;
        }
        this.activeTurns.delete(sessionID);
      }
    };
  }

  hasPendingSteer(sessionID: string): boolean {
    const map = this.pendingSteerBySession.get(sessionID);
    return map !== undefined && map.size > 0;
  }

  hasPendingUserSteer(sessionID: string): boolean {
    const map = this.pendingSteerBySession.get(sessionID);
    if (!map) return false;
    for (const itemType of map.values()) {
      if (itemType === "user") return true;
    }
    return false;
  }

  private addPendingSteer(sessionID: string, inboxID: string, itemType: string): void {
    let map = this.pendingSteerBySession.get(sessionID);
    if (!map) {
      map = new Map();
      this.pendingSteerBySession.set(sessionID, map);
    }
    map.set(inboxID, itemType);

    const entry = this.activeTurns.get(sessionID);
    if (!entry) return;
    const nowHasUserSteer = this.hasPendingUserSteer(sessionID);
    if (entry.notifiedPending && (!nowHasUserSteer || entry.notifiedUserSteer)) return;
    this.scheduleNotifyPending(sessionID, entry);
  }

  private removePendingSteer(sessionID: string, inboxID: string, forgetType: boolean): void {
    if (forgetType) {
      this.itemTypeByInboxId.delete(inboxID);
    }
    const map = this.pendingSteerBySession.get(sessionID);
    if (!map) return;
    map.delete(inboxID);

    const entry = this.activeTurns.get(sessionID);
    if (map.size > 0) {
      const stillHasUserSteer = this.hasPendingUserSteer(sessionID);
      if (entry && entry.notifiedPending && entry.notifiedUserSteer && !stillHasUserSteer) {
        entry.notifiedUserSteer = false;
        try {
          entry.handle.onSteerStateChange(true, false);
        } catch {
          // Isolate callback errors.
        }
      }
      return;
    }

    this.pendingSteerBySession.delete(sessionID);

    if (!entry) return;
    if (entry.debounceTimer) {
      clearTimeout(entry.debounceTimer);
      entry.debounceTimer = null;
    }
    if (entry.notifiedPending) {
      entry.notifiedPending = false;
      entry.notifiedUserSteer = false;
      try {
        entry.handle.onSteerStateChange(false, false);
      } catch {
        // Isolate callback errors.
      }
    }
  }

  private scheduleNotifyPending(sessionID: string, entry: ActiveTurnEntry): void {
    if (entry.debounceTimer) {
      clearTimeout(entry.debounceTimer);
      entry.debounceTimer = null;
    }

    const flush = () => {
      entry.debounceTimer = null;
      if (this.disposed) return;
      if (this.activeTurns.get(sessionID) !== entry) return;
      if (!this.hasPendingSteer(sessionID)) return;
      const hasUserSteer = this.hasPendingUserSteer(sessionID);
      if (entry.notifiedPending && entry.notifiedUserSteer === hasUserSteer) return;
      entry.notifiedPending = true;
      entry.notifiedUserSteer = hasUserSteer;
      try {
        entry.handle.onSteerStateChange(true, hasUserSteer);
      } catch {
        // Isolate callback errors.
      }
    };

    if (this.debounceMs === 0) {
      flush();
      return;
    }

    entry.debounceTimer = setTimeout(flush, this.debounceMs);
    entry.debounceTimer.unref?.();
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    for (const entry of this.activeTurns.values()) {
      if (entry.debounceTimer) {
        clearTimeout(entry.debounceTimer);
        entry.debounceTimer = null;
      }
    }
    this.activeTurns.clear();
    this.pendingSteerBySession.clear();
    this.itemTypeByInboxId.clear();

    if (this.abortController) {
      this.abortController.abort();
      this.abortController = null;
    }
    if (this.loopPromise) {
      await this.loopPromise.catch(() => {});
      this.loopPromise = null;
    }
  }
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  if (signal.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const onAbort = () => {
      clearTimeout(timer);
      resolve();
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    timer.unref?.();
    signal.addEventListener("abort", onAbort, { once: true });
  });
}
