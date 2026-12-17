import { sleepAbortable } from "../utils/text.js";

export const STEER_EVENT_TYPES = [
  "session.inbox.enqueued",
  "session.inbox.delivery.changed",
  "session.inbox.delivered",
  "session.inbox.cancelled",
  "session.execution.succeeded",
  "session.execution.failed",
  "session.execution.interrupted",
  "session.revert.committed",
  "session.idle",
  "session.deleted",
] as const;

export type InboxEventType = (typeof STEER_EVENT_TYPES)[number];

const LIFECYCLE_ONLY_EVENT_TYPES: readonly InboxEventType[] = [
  "session.execution.interrupted",
  "session.deleted",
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
  /** Whether Soft-Yield inbox tracking is enabled (when false, only lifecycle cleanup events are subscribed). */
  readonly steerEnabled?: boolean;
  /**
   * Small coalescing window (ms) before notifying an active turn of pending steer items:
   * lets an in-flight `session.inbox.delivered` for the turn's own starting prompt drain
   * and batches bursts (e.g. multiple subagents finishing together) into a single yield.
   */
  readonly debounceMs?: number;
  readonly reconnectBaseMs?: number;
  readonly reconnectMaxMs?: number;
  /** Fired when OpenCode reports `session.execution.interrupted` (e.g. Esc during a delegated tool). */
  readonly onSessionInterrupted?: (sessionID: string) => void;
  /** Fired when OpenCode reports `session.deleted` so per-session caches can be evicted. */
  readonly onSessionDeleted?: (sessionID: string) => void;
}

export type EventStreamSubscribe = (options: {
  readonly types: ReadonlyArray<InboxEventType>;
  readonly signal: AbortSignal;
}) => AsyncIterable<SteerInboxEvent>;

interface TrackedInboxItem {
  delivery: "steer" | "queue";
  type: string;
}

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
 * Coordinates OpenCode's `session.inbox.*` and session lifecycle events with active `agy acp` turns.
 */
export class SteerCoordinator {
  private readonly steerEnabled: boolean;
  private readonly debounceMs: number;
  private readonly reconnectBaseMs: number;
  private readonly reconnectMaxMs: number;
  private readonly onSessionInterrupted?: (sessionID: string) => void;
  private readonly onSessionDeleted?: (sessionID: string) => void;

  private readonly inboxBySession = new Map<string, Map<string, TrackedInboxItem>>();
  private readonly activeTurns = new Map<string, ActiveTurnEntry>();

  private abortController: AbortController | null = null;
  private loopPromise: Promise<void> | null = null;
  private disposed = false;

  constructor(options: SteerCoordinatorOptions = {}) {
    this.steerEnabled = options.steerEnabled ?? true;
    this.debounceMs = Math.max(0, options.debounceMs ?? DEFAULT_DEBOUNCE_MS);
    this.reconnectBaseMs = Math.max(10, options.reconnectBaseMs ?? DEFAULT_RECONNECT_BASE_MS);
    this.reconnectMaxMs = Math.max(
      this.reconnectBaseMs,
      options.reconnectMaxMs ?? DEFAULT_RECONNECT_MAX_MS,
    );
    this.onSessionInterrupted = options.onSessionInterrupted;
    this.onSessionDeleted = options.onSessionDeleted;
  }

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
    const types = this.steerEnabled ? STEER_EVENT_TYPES : LIFECYCLE_ONLY_EVENT_TYPES;
    while (!signal.aborted && !this.disposed) {
      let receivedAny = false;
      if (isReconnect) {
        // Clear cached inbox state AND reset notified active turns across SSE disconnects so
        // missed cancel/delivery events never leave a turn stuck with stale `steerPending = true`.
        this.inboxBySession.clear();
        for (const entry of this.activeTurns.values()) {
          this.resetTurnNotification(entry);
        }
      }
      try {
        for await (const event of subscribe({ types, signal })) {
          if (signal.aborted || this.disposed) break;
          receivedAny = true;
          delayMs = this.reconnectBaseMs;
          this.handleEvent(event);
        }
      } catch {
        // Ignore abort / transient stream errors and reconnect with bounded backoff.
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
      case "session.execution.interrupted":
        this.safeInvoke(() => this.onSessionInterrupted?.(sessionID));
        return;

      case "session.deleted":
        this.clearSessionPendingSteer(sessionID);
        this.safeInvoke(() => this.onSessionDeleted?.(sessionID));
        return;

      default:
        break;
    }

    if (!this.steerEnabled) return;

    switch (event.type) {
      case "session.inbox.enqueued": {
        const inboxID = data?.inboxID;
        const delivery = data?.item?.delivery;
        if (typeof inboxID !== "string" || !inboxID) return;
        if (delivery !== "steer" && delivery !== "queue") return;
        const itemType = typeof data?.item?.type === "string" ? data.item.type : "unknown";
        this.upsertInboxItem(sessionID, inboxID, delivery, itemType);
        break;
      }

      case "session.inbox.delivery.changed": {
        const inboxID = data?.inboxID;
        const delivery = data?.delivery;
        if (typeof inboxID !== "string" || !inboxID) return;
        if (delivery !== "steer" && delivery !== "queue") return;
        const existingType = this.inboxBySession.get(sessionID)?.get(inboxID)?.type ?? "user";
        this.upsertInboxItem(sessionID, inboxID, delivery, existingType);
        break;
      }

      case "session.inbox.delivered":
      case "session.inbox.cancelled": {
        const inboxID = data?.inboxID;
        if (typeof inboxID !== "string" || !inboxID) return;
        this.deleteInboxItem(sessionID, inboxID);
        break;
      }

      case "session.revert.committed":
      case "session.execution.succeeded":
      case "session.execution.failed":
      case "session.idle":
        this.clearSessionPendingSteer(sessionID);
        break;

      default:
        break;
    }
  }

  registerTurn(sessionID: string, handle: ActiveTurnSteerHandle): () => void {
    if (!this.steerEnabled) return () => {};
    const prev = this.activeTurns.get(sessionID);
    if (prev) this.clearDebounce(prev);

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
      if (this.activeTurns.get(sessionID) === entry) {
        this.clearDebounce(entry);
        this.activeTurns.delete(sessionID);
      }
    };
  }

  hasPendingSteer(sessionID: string): boolean {
    return this.getSteerState(sessionID).hasSteer;
  }

  hasPendingUserSteer(sessionID: string): boolean {
    return this.getSteerState(sessionID).hasUserSteer;
  }

  clearSessionPendingSteer(sessionID: string): void {
    this.inboxBySession.delete(sessionID);
    const entry = this.activeTurns.get(sessionID);
    if (entry) {
      this.resetTurnNotification(entry);
    }
  }

  private getSteerState(sessionID: string): { hasSteer: boolean; hasUserSteer: boolean } {
    const items = this.inboxBySession.get(sessionID);
    if (!items) return { hasSteer: false, hasUserSteer: false };
    let hasSteer = false;
    let hasUserSteer = false;
    for (const item of items.values()) {
      if (item.delivery === "steer") {
        hasSteer = true;
        if (item.type === "user") {
          hasUserSteer = true;
          break;
        }
      }
    }
    return { hasSteer, hasUserSteer };
  }

  private upsertInboxItem(
    sessionID: string,
    inboxID: string,
    delivery: "steer" | "queue",
    type: string,
  ): void {
    let items = this.inboxBySession.get(sessionID);
    if (!items) {
      items = new Map();
      this.inboxBySession.set(sessionID, items);
    }
    items.set(inboxID, { delivery, type });

    const entry = this.activeTurns.get(sessionID);
    if (entry) {
      this.reconcileActiveTurn(sessionID, entry);
    }
  }

  private deleteInboxItem(sessionID: string, inboxID: string): void {
    const items = this.inboxBySession.get(sessionID);
    if (!items) return;
    items.delete(inboxID);
    if (items.size === 0) {
      this.inboxBySession.delete(sessionID);
    }

    const entry = this.activeTurns.get(sessionID);
    if (entry) {
      this.reconcileActiveTurn(sessionID, entry);
    }
  }

  private reconcileActiveTurn(sessionID: string, entry: ActiveTurnEntry): void {
    const { hasSteer, hasUserSteer } = this.getSteerState(sessionID);
    if (!hasSteer) {
      this.resetTurnNotification(entry);
      return;
    }
    if (entry.notifiedPending && entry.notifiedUserSteer && !hasUserSteer) {
      entry.notifiedUserSteer = false;
      this.safeInvoke(() => entry.handle.onSteerStateChange(true, false));
      return;
    }
    if (!entry.notifiedPending || (hasUserSteer && !entry.notifiedUserSteer)) {
      this.scheduleNotifyPending(sessionID, entry);
    }
  }

  private clearDebounce(entry: ActiveTurnEntry): void {
    if (entry.debounceTimer) {
      clearTimeout(entry.debounceTimer);
      entry.debounceTimer = null;
    }
  }

  private resetTurnNotification(entry: ActiveTurnEntry): void {
    this.clearDebounce(entry);
    if (entry.notifiedPending) {
      entry.notifiedPending = false;
      entry.notifiedUserSteer = false;
      this.safeInvoke(() => entry.handle.onSteerStateChange(false, false));
    }
  }

  private scheduleNotifyPending(sessionID: string, entry: ActiveTurnEntry): void {
    this.clearDebounce(entry);

    const flush = () => {
      entry.debounceTimer = null;
      if (this.disposed || this.activeTurns.get(sessionID) !== entry) return;
      const { hasSteer, hasUserSteer } = this.getSteerState(sessionID);
      if (!hasSteer) return;
      if (entry.notifiedPending && entry.notifiedUserSteer === hasUserSteer) return;
      entry.notifiedPending = true;
      entry.notifiedUserSteer = hasUserSteer;
      this.safeInvoke(() => entry.handle.onSteerStateChange(true, hasUserSteer));
    };

    if (this.debounceMs === 0) {
      flush();
      return;
    }

    entry.debounceTimer = setTimeout(flush, this.debounceMs);
    entry.debounceTimer.unref?.();
  }

  private safeInvoke(fn: () => void): void {
    try {
      fn();
    } catch {
      // Isolate callback errors.
    }
  }

  async dispose(): Promise<void> {
    this.disposed = true;
    for (const entry of this.activeTurns.values()) {
      this.clearDebounce(entry);
    }
    this.activeTurns.clear();
    this.inboxBySession.clear();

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
