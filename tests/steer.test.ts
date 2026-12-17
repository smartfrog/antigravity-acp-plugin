import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveConfig } from "../src/config.js";
import { SteerCoordinator, type SteerInboxEvent } from "../src/context/steer.js";

describe("SteerCoordinator", () => {
  const coordinators: SteerCoordinator[] = [];

  afterEach(async () => {
    vi.useRealTimers();
    while (coordinators.length > 0) {
      await coordinators.pop()!.dispose();
    }
  });

  function createCoordinator(debounceMs = 50) {
    const coord = new SteerCoordinator({ debounceMs, reconnectBaseMs: 20, reconnectMaxMs: 80 });
    coordinators.push(coord);
    return coord;
  }

  it("does not false-trigger on a turn's own starting prompt (enqueued -> registerTurn -> delivered)", () => {
    vi.useFakeTimers();
    const coord = createCoordinator(100);
    const changes: boolean[] = [];

    // Starting prompt arrives on event stream just before doStream registers the turn,
    // and its `delivered` event arrives 5ms later.
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "m1", item: { type: "user", delivery: "steer" } },
    });
    const unregister = coord.registerTurn("s1", {
      onSteerStateChange: (pending) => changes.push(pending),
    });

    vi.advanceTimersByTime(5);
    coord.handleEvent({
      type: "session.inbox.delivered",
      data: { sessionID: "s1", inboxID: "m1" },
    });

    vi.advanceTimersByTime(200);
    expect(changes).toEqual([]);
    expect(coord.hasPendingSteer("s1")).toBe(false);
    unregister();
  });

  it("triggers on all delivery='steer' item types (user, synthetic, compaction, move) and ignores delivery='queue'", () => {
    vi.useFakeTimers();
    const coord = createCoordinator(40);
    const changes: boolean[] = [];

    const unregister = coord.registerTurn("s1", {
      onSteerStateChange: (pending) => changes.push(pending),
    });

    // Queue item must NOT trigger steering
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "q1", item: { type: "user", delivery: "queue" } },
    });
    vi.advanceTimersByTime(100);
    expect(changes).toEqual([]);

    // Synthetic steer (e.g. completed subagent background-result) DOES trigger
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "syn1", item: { type: "synthetic", delivery: "steer" } },
    });
    vi.advanceTimersByTime(40);
    expect(changes).toEqual([true]);

    // Delivered clears pending state
    coord.handleEvent({
      type: "session.inbox.delivered",
      data: { sessionID: "s1", inboxID: "syn1" },
    });
    expect(changes).toEqual([true, false]);

    // Compaction steer triggers
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "cmp1", item: { type: "compaction", delivery: "steer" } },
    });
    vi.advanceTimersByTime(40);
    expect(changes).toEqual([true, false, true]);

    // Move steer while compaction already pending doesn't double-notify; cancelling compaction keeps pending until move also clears
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "mv1", item: { type: "move", delivery: "steer" } },
    });
    coord.handleEvent({
      type: "session.inbox.cancelled",
      data: { sessionID: "s1", inboxID: "cmp1" },
    });
    expect(changes).toEqual([true, false, true]);

    coord.handleEvent({
      type: "session.inbox.cancelled",
      data: { sessionID: "s1", inboxID: "mv1" },
    });
    expect(changes).toEqual([true, false, true, false]);

    unregister();
  });

  it("coalesces bursts of rapid steer events and handles delivery.changed (queue <-> steer)", () => {
    vi.useFakeTimers();
    const coord = createCoordinator(100);
    const changes: boolean[] = [];

    const unregister = coord.registerTurn("s1", {
      onSteerStateChange: (pending) => changes.push(pending),
    });

    // 3 subagents finishing within 30ms coalesce into a single notification
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "sub1", item: { type: "synthetic", delivery: "steer" } },
    });
    vi.advanceTimersByTime(20);
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "sub2", item: { type: "synthetic", delivery: "steer" } },
    });
    vi.advanceTimersByTime(20);
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "sub3", item: { type: "synthetic", delivery: "steer" } },
    });

    vi.advanceTimersByTime(99);
    expect(changes).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(changes).toEqual([true]);

    // Downgrading all 3 to "queue" clears steering
    for (const id of ["sub1", "sub2", "sub3"]) {
      coord.handleEvent({
        type: "session.inbox.delivery.changed",
        data: { sessionID: "s1", inboxID: id, delivery: "queue" },
      });
    }
    expect(changes).toEqual([true, false]);

    // Promoting one back from "queue" to "steer" triggers steering again
    coord.handleEvent({
      type: "session.inbox.delivery.changed",
      data: { sessionID: "s1", inboxID: "sub2", delivery: "steer" },
    });
    vi.advanceTimersByTime(100);
    expect(changes).toEqual([true, false, true]);

    unregister();
  });

  it("cancels pending notification if inbox item is cancelled before debounce expires", () => {
    vi.useFakeTimers();
    const coord = createCoordinator(100);
    const changes: boolean[] = [];

    const unregister = coord.registerTurn("s1", {
      onSteerStateChange: (pending) => changes.push(pending),
    });

    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s1", inboxID: "u1", item: { type: "user", delivery: "steer" } },
    });
    vi.advanceTimersByTime(50);
    coord.handleEvent({
      type: "session.inbox.cancelled",
      data: { sessionID: "s1", inboxID: "u1" },
    });
    vi.advanceTimersByTime(200);
    expect(changes).toEqual([]);
    unregister();
  });

  it("consumes attached event streams, reconnects after transient errors, and clears stale IDs on reconnect", async () => {
    const coord = createCoordinator(0);
    let attempts = 0;
    const changes: boolean[] = [];
    const unregister = coord.registerTurn("s-stream", {
      onSteerStateChange: (pending) => changes.push(pending),
    });

    coord.attachEventStream(({ signal }) => {
      attempts += 1;
      const attempt = attempts;
      return {
        async *[Symbol.asyncIterator]() {
          if (attempt === 1) {
            yield {
              type: "session.inbox.enqueued",
              data: { sessionID: "other-sess", inboxID: "stale-1", item: { type: "user", delivery: "steer" } },
            } as SteerInboxEvent;
            throw new Error("transient SSE drop");
          }
          if (attempt === 2) {
            yield {
              type: "session.inbox.enqueued",
              data: { sessionID: "s-stream", inboxID: "live-1", item: { type: "user", delivery: "steer" } },
            } as SteerInboxEvent;
          }
          await new Promise<void>((resolve) => {
            if (signal.aborted) resolve();
            else signal.addEventListener("abort", () => resolve(), { once: true });
          });
        },
      };
    });

    await vi.waitFor(() => {
      expect(attempts).toBeGreaterThanOrEqual(2);
      expect(changes).toEqual([true]);
    });

    // Stale ID from before reconnect must have been cleared
    expect(coord.hasPendingSteer("other-sess")).toBe(false);
    expect(coord.hasPendingSteer("s-stream")).toBe(true);
    unregister();
  });

  it("resolves steer config options with safe defaults matching native OpenCode", () => {
    const defaults = resolveConfig({});
    expect(defaults.steer).toBe(true);
    expect(defaults.steerToolGraceMs).toBe(0);

    const custom = resolveConfig({ steer: false, steerToolGraceMs: "15s" });
    expect(custom.steer).toBe(false);
    expect(custom.steerToolGraceMs).toBe(15_000);

    const malformed = resolveConfig({ steerToolGraceMs: "not-a-duration" });
    expect(malformed.steerToolGraceMs).toBe(0);
  });

  it("distinguishes user steer from synthetic steer and preserves item type across delivery changes", () => {
    vi.useFakeTimers();
    const coord = createCoordinator(20);
    const changes: Array<{ pending: boolean; user: boolean }> = [];

    const unregister = coord.registerTurn("s-types", {
      onSteerStateChange: (pending, hasUserSteer) =>
        changes.push({ pending, user: hasUserSteer }),
    });

    // Synthetic orchestrator reminder arrives first -> pending=true, user=false
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: {
        sessionID: "s-types",
        inboxID: "syn-loop-1",
        item: { type: "synthetic", delivery: "steer" },
      },
    });
    vi.advanceTimersByTime(20);
    expect(changes).toEqual([{ pending: true, user: false }]);
    expect(coord.hasPendingUserSteer("s-types")).toBe(false);

    // User queued message is later promoted to steer -> re-notifies with user=true
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: {
        sessionID: "s-types",
        inboxID: "u-promoted",
        item: { type: "user", delivery: "queue" },
      },
    });
    coord.handleEvent({
      type: "session.inbox.delivery.changed",
      data: { sessionID: "s-types", inboxID: "u-promoted", delivery: "steer" },
    });
    vi.advanceTimersByTime(20);
    expect(changes).toEqual([
      { pending: true, user: false },
      { pending: true, user: true },
    ]);
    expect(coord.hasPendingUserSteer("s-types")).toBe(true);

    // Cancelling the user item drops user back to false while synthetic remains pending
    coord.handleEvent({
      type: "session.inbox.cancelled",
      data: { sessionID: "s-types", inboxID: "u-promoted" },
    });
    expect(changes).toEqual([
      { pending: true, user: false },
      { pending: true, user: true },
      { pending: true, user: false },
    ]);

    unregister();
  });

  it("clears stale pending steer IDs on session.revert.committed and session.idle (fork+revert regression)", () => {
    vi.useFakeTimers();
    const coord = createCoordinator(50);
    const changes: boolean[] = [];

    // Phantom inbox item enqueued on forked session before a revert commit drops it without cancel event
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s-fork", inboxID: "phantom-1", item: { type: "user", delivery: "steer" } },
    });
    expect(coord.hasPendingSteer("s-fork")).toBe(true);

    coord.handleEvent({
      type: "session.revert.committed",
      data: { sessionID: "s-fork" },
    });
    expect(coord.hasPendingSteer("s-fork")).toBe(false);

    // Subsequent turn on the forked session must NOT self-cancel after debounce!
    const unregister = coord.registerTurn("s-fork", {
      onSteerStateChange: (pending) => changes.push(pending),
    });
    vi.advanceTimersByTime(200);
    expect(changes).toEqual([]);
    unregister();

    // Same protection when `session.idle` arrives
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s-fork", inboxID: "phantom-2", item: { type: "synthetic", delivery: "steer" } },
    });
    coord.handleEvent({
      type: "session.idle",
      data: { sessionID: "s-fork" },
    });
    expect(coord.hasPendingSteer("s-fork")).toBe(false);
  });

  it("fires onSessionDeleted and clears tracked inbox state on session.deleted", () => {
    const deleted: string[] = [];
    const coord = new SteerCoordinator({
      debounceMs: 0,
      onSessionDeleted: (sid) => deleted.push(sid),
    });
    coordinators.push(coord);

    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s-del", inboxID: "u-1", item: { type: "user", delivery: "steer" } },
    });
    expect(coord.hasPendingSteer("s-del")).toBe(true);

    coord.handleEvent({
      type: "session.deleted",
      data: { sessionID: "s-del" },
    });
    expect(coord.hasPendingSteer("s-del")).toBe(false);
    expect(deleted).toEqual(["s-del"]);
  });

  it("preserves valid config fields when an unknown or malformed key is present in opencode.json", () => {
    const withTypo = resolveConfig({
      models: "gemini",
      handoffMaxTokens: 150_000,
      forwardSystemPrompt: true,
      unknownLegacyOption: "ignored",
    });
    expect(withTypo.models).toBe("gemini");
    expect(withTypo.handoffMaxChars).toBe(600_000);
    expect(withTypo.forwardSystemPrompt).toBe(true);

    const withOneBadField = resolveConfig({
      models: "gemini",
      handoffMaxTokens: "not-a-number",
      forwardSystemPrompt: true,
    });
    expect(withOneBadField.models).toBe("gemini");
    expect(withOneBadField.forwardSystemPrompt).toBe(true);
    expect(withOneBadField.handoffMaxChars).toBe(1_600_000);
  });

  it("resets notified active turns on SSE reconnect so stale notifications clear and new steers fire", async () => {
    const coord = createCoordinator(0);
    let attempts = 0;
    const changes: Array<{ pending: boolean; user: boolean }> = [];
    const unregister = coord.registerTurn("s-reconn", {
      onSteerStateChange: (pending, user) => changes.push({ pending, user }),
    });

    coord.attachEventStream(({ signal }) => {
      attempts += 1;
      const attempt = attempts;
      return {
        async *[Symbol.asyncIterator]() {
          if (attempt === 1) {
            yield {
              type: "session.inbox.enqueued",
              data: {
                sessionID: "s-reconn",
                inboxID: "u-before-drop",
                item: { type: "user", delivery: "steer" },
              },
            } as SteerInboxEvent;
            throw new Error("SSE dropped mid-turn");
          }
          if (attempt === 2) {
            yield {
              type: "session.inbox.enqueued",
              data: {
                sessionID: "s-reconn",
                inboxID: "u-after-reconn",
                item: { type: "user", delivery: "steer" },
              },
            } as SteerInboxEvent;
          }
          await new Promise<void>((resolve) => {
            if (signal.aborted) resolve();
            else signal.addEventListener("abort", () => resolve(), { once: true });
          });
        },
      };
    });

    await vi.waitFor(() => {
      expect(attempts).toBeGreaterThanOrEqual(2);
      expect(changes).toEqual([
        { pending: true, user: true },
        { pending: false, user: false },
        { pending: true, user: true },
      ]);
    });
    unregister();
  });

  it("subscribes only to lifecycle events and ignores inbox events when steerEnabled=false", async () => {
    const subscribedTypes: string[][] = [];
    const interrupted: string[] = [];
    const deleted: string[] = [];
    const coord = new SteerCoordinator({
      steerEnabled: false,
      debounceMs: 0,
      onSessionInterrupted: (sid) => interrupted.push(sid),
      onSessionDeleted: (sid) => deleted.push(sid),
    });
    coordinators.push(coord);

    coord.attachEventStream(({ types, signal }) => {
      subscribedTypes.push([...types]);
      return {
        async *[Symbol.asyncIterator]() {
          await new Promise<void>((resolve) => {
            if (signal.aborted) resolve();
            else signal.addEventListener("abort", () => resolve(), { once: true });
          });
        },
      };
    });

    await vi.waitFor(() => {
      expect(subscribedTypes).toHaveLength(1);
    });
    expect(subscribedTypes[0]).toEqual(["session.execution.interrupted", "session.deleted"]);

    // Inbox events are ignored when steerEnabled=false
    coord.handleEvent({
      type: "session.inbox.enqueued",
      data: { sessionID: "s-no-steer", inboxID: "m1", item: { type: "user", delivery: "steer" } },
    });
    expect(coord.hasPendingSteer("s-no-steer")).toBe(false);

    // Lifecycle callbacks still work
    coord.handleEvent({ type: "session.execution.interrupted", data: { sessionID: "s-no-steer" } });
    coord.handleEvent({ type: "session.deleted", data: { sessionID: "s-no-steer" } });
    expect(interrupted).toEqual(["s-no-steer"]);
    expect(deleted).toEqual(["s-no-steer"]);
  });
});
