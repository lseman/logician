import { expect, test } from "bun:test";
import type { Message } from "@logician/log-core";
import {
	GoalController,
	type GoalControllerDependencies,
} from "../../application/services/goal-controller.ts";
import { goalEvidence } from "../../application/services/goal-evaluator.ts";
import {
	type GoalState,
	GoalTracker,
} from "../../features/commands/goal-tracker.ts";

function fixture(overrides: Partial<GoalControllerDependencies> = {}) {
	const saved = new Map<string, GoalState>();
	const messages: Message[] = [];
	const turns: string[] = [];
	const controller = new GoalController({
		sessionId: "first",
		store: {
			load: async id => saved.get(id) ?? null,
			save: async (id, state) => {
				if (state) saved.set(id, state);
				else saved.delete(id);
			},
		},
		messages: () => messages,
		waitForIdle: async signal => signal.throwIfAborted(),
		runTurn: async text => {
			turns.push(text);
			messages.push({ role: "tool", content: "checks passed" });
		},
		evaluate: async () => ({ met: true, reason: "Verified checks" }),
		emit: () => {},
		...overrides,
	});
	return { controller, saved, messages, turns };
}

function gate<T>() {
	let resolve!: (value: T) => void;
	const promise = new Promise<T>(done => {
		resolve = done;
	});
	return { promise, resolve };
}

test("goal starts immediately, continues after NO, and stops after verified YES", async () => {
	let evaluations = 0;
	const { controller, turns, saved } = fixture({
		evaluate: async () => ({
			met: ++evaluations === 2,
			reason: "test results",
		}),
	});
	await controller.command("/goal fix the tests or stop after 3 turns");
	await controller.wait();
	await controller.flush();
	expect(turns).toHaveLength(2);
	expect(turns[0]).toContain("fix the tests");
	expect(controller.tracker.getState()?.status).toBe("achieved");
	expect(saved.get("first")?.turnCount).toBe(2);
});

test("goal stops at the exact attempt budget and cannot resume an exhausted budget", async () => {
	const { controller, turns } = fixture({
		evaluate: async () => ({ met: false, reason: "still failing" }),
	});
	await controller.command("/goal fix tests or stop after 2 turns");
	await controller.wait();
	expect(turns).toHaveLength(2);
	expect(controller.tracker.getState()?.status).toBe("limit_reached");
	await expect(controller.command("/goal resume")).rejects.toThrow(
		"No resumable",
	);
});

test("pause aborts in-flight work and preserves the consumed attempt", async () => {
	const started = gate<AbortSignal>();
	const { controller } = fixture({
		runTurn: async (_text, signal) => {
			started.resolve(signal);
			await new Promise<void>((_resolve, reject) =>
				signal.addEventListener("abort", () => reject(signal.reason), {
					once: true,
				}),
			);
		},
	});
	await controller.command("/goal investigate");
	const signal = await started.promise;
	await controller.command("/goal pause");
	expect(signal.aborted).toBe(true);
	expect(controller.tracker.getState()?.status).toBe("paused");
	expect(controller.tracker.getState()?.turnCount).toBe(1);
	expect(controller.isRunning()).toBe(false);
});

test("obsolete evaluator cannot complete a replacement goal", async () => {
	const evaluating = gate<void>();
	const release = gate<{ met: boolean; reason: string }>();
	let evaluations = 0;
	const { controller } = fixture({
		evaluate: async () => {
			if (++evaluations === 1) {
				evaluating.resolve();
				return release.promise;
			}
			return { met: false, reason: "replacement incomplete" };
		},
	});
	await controller.command("/goal old");
	await evaluating.promise;
	await controller.command("/goal replacement or stop after 1 turn");
	release.resolve({ met: true, reason: "stale" });
	await controller.wait();
	expect(controller.tracker.getState()?.condition).toBe("replacement");
	expect(controller.tracker.getState()?.status).toBe("limit_reached");
});

test("changed tool evidence triggers fresh evaluation before completion", async () => {
	const entered = gate<void>();
	const release = gate<void>();
	let evaluations = 0;
	const { controller, messages } = fixture({
		evaluate: async () => {
			if (++evaluations === 1) {
				entered.resolve();
				await release.promise;
				return { met: true, reason: "old" };
			}
			return { met: false, reason: "new failure" };
		},
	});
	await controller.command("/goal verify or stop after 1 turn");
	await entered.promise;
	messages.push({ role: "tool", content: "FAILED" });
	release.resolve();
	await controller.wait();
	expect(evaluations).toBe(2);
	expect(controller.tracker.getState()?.status).toBe("limit_reached");
});

test("restores session goals paused, and clear removes only the current session", async () => {
	const tracker = new GoalTracker();
	tracker.set("saved objective");
	const state = tracker.getState();
	const { controller, saved, turns } = fixture({
		store: {
			load: async () => state,
			save: async (id, state) => {
				if (state) saved.set(id, state);
				else saved.delete(id);
			},
		},
	});
	await controller.command("/goal status");
	expect(controller.tracker.getState()?.status).toBe("paused");
	expect(turns).toHaveLength(0);
	await controller.command("/goal resume");
	await controller.wait();
	controller.switchSession("second");
	await controller.command("/goal status");
	await controller.command("/goal clear");
	expect(saved.has("first")).toBe(true);
	expect(saved.has("second")).toBe(false);
});

test("invalid goal replacement leaves the current goal intact", async () => {
	const { controller } = fixture();
	await controller.command("/goal valid");
	await controller.wait();
	const id = controller.tracker.getState()?.id;
	await expect(
		controller.command("/goal invalid or stop after 0 turns"),
	).rejects.toThrow("positive");
	expect(controller.tracker.getState()?.id).toBe(id);
});

test("strict decisions and bounded evidence reject misleading completion claims", () => {
	for (const text of [
		"YESTERDAY",
		"YES:",
		"YES: done\nNO: failed",
		"probably YES: done",
	])
		expect(GoalTracker.parseEvaluatorResponse(text).met).toBe(false);
	expect(GoalTracker.parseEvaluatorResponse("YES: tests passed").met).toBe(
		true,
	);
	const messages: Message[] = [
		{ role: "system", content: "private" },
		{ role: "tool", content: `actual tool output ${"x".repeat(1000)}` },
	];
	expect(goalEvidence(messages)).toContain("actual tool output");
	expect(goalEvidence(messages)).not.toContain("private");
	for (const limit of [1, 10, 25, 100])
		expect(goalEvidence(messages, limit).length).toBeLessThanOrEqual(limit);
});

test("blocked and needs-input outcomes pause goals without bypassing the harness with another turn", async () => {
	for (const status of ["blocked", "needs_input", "failed", "cancelled"]) {
		let attempts = 0;
		let evaluations = 0;
		const { controller } = fixture({
			runTurn: async () => {
				attempts++;
				return { status, summary: "User action required" };
			},
			evaluate: async () => {
				evaluations++;
				return { met: true, reason: "unexpected" };
			},
		});
		await controller.command("/goal fix it");
		await controller.wait();
		expect(attempts).toBe(1);
		expect(evaluations).toBe(0);
		expect(controller.tracker.getState()?.status).toBe("paused");
		expect(controller.tracker.getState()?.lastReason).toContain(
			"User action required",
		);
	}
});

test("resumed goals retain the last evaluation checkpoint across disk restore without transcript history", async () => {
	const { mkdtemp, rm } = await import("node:fs/promises");
	const { tmpdir } = await import("node:os");
	const { join } = await import("node:path");
	const { GoalStore } = await import("../../features/commands/goal-store.ts");
	const directory = await mkdtemp(join(tmpdir(), "logician-goal-checkpoint-"));
	try {
		const store = new GoalStore(directory);
		let turns = 0;
		const first = fixture({
			store,
			runTurn: async () =>
				++turns === 1
					? undefined
					: { status: "blocked", summary: "Endpoint offline" },
			evaluate: async () => ({
				met: false,
				reason: "Parser fixed; cancellation regression still fails.",
			}),
		});
		await first.controller.command(
			"/goal repair the harness or stop after 5 turns",
		);
		await first.controller.wait();
		await first.controller.flush();
		const saved = await new GoalStore(directory).load("first");
		expect(saved?.lastReason).toContain("Endpoint offline");
		expect(saved?.lastEvaluationReason).toContain(
			"cancellation regression still fails",
		);
		expect(saved?.lastEvaluatedTurn).toBe(1);
		let resumed = "";
		const second = fixture({
			store: new GoalStore(directory),
			messages: () => [],
			runTurn: async message => {
				resumed = message;
				return { status: "blocked", summary: "Still offline" };
			},
		});
		await second.controller.command("/goal resume");
		await second.controller.wait();
		await second.controller.flush();
		expect(resumed).toContain("repair the harness");
		expect(resumed).toContain("cancellation regression still fails");
		expect(resumed).toContain("revalidate against current state");
		expect(second.controller.tracker.getState()?.turnCount).toBe(3);
	} finally {
		await rm(directory, { recursive: true, force: true });
	}
});

test("a goal turn waits for its admitted attempt to be persisted", async () => {
	const writing = gate<void>();
	const persisted = gate<void>();
	let started = false;
	const { controller } = fixture({
		store: {
			load: async () => null,
			save: async (_id, state) => {
				if (state?.turnCount === 1 && state.status === "active") {
					writing.resolve();
					await persisted.promise;
				}
			},
		},
		runTurn: async () => {
			started = true;
			return { status: "blocked" };
		},
	});
	await controller.command("/goal investigate");
	await writing.promise;
	expect(started).toBe(false);
	persisted.resolve();
	await controller.wait();
	expect(started).toBe(true);
	expect(controller.tracker.getState()?.turnCount).toBe(1);
});

test("failed initial goal persistence pauses without admitting work and explicit resume recovers", async () => {
	let unavailable = true;
	let attempts = 0;
	const { controller } = fixture({
		store: {
			load: async () => null,
			save: async () => {
				if (unavailable) throw new Error("disk full");
			},
		},
		runTurn: async () => {
			attempts++;
		},
	});
	await controller.command("/goal repair");
	await controller.wait();
	await controller.flush();
	expect(attempts).toBe(0);
	expect(controller.tracker.getState()?.status).toBe("paused");
	expect(controller.tracker.getState()?.lastReason).toContain("disk full");
	unavailable = false;
	await controller.command("/goal resume");
	await controller.wait();
	expect(attempts).toBe(1);
	expect(controller.tracker.getState()?.status).toBe("achieved");
});

test("failed attempt-count persistence prevents the external goal turn", async () => {
	let attempts = 0;
	const { controller } = fixture({
		store: {
			load: async () => null,
			save: async (_id, state) => {
				if (state?.turnCount === 1) throw new Error("read-only storage");
			},
		},
		runTurn: async () => {
			attempts++;
		},
	});
	await controller.command("/goal repair");
	await controller.wait();
	await controller.flush();
	expect(attempts).toBe(0);
	expect(controller.tracker.getState()?.turnCount).toBe(1);
	expect(controller.tracker.getState()?.status).toBe("paused");
});

test("failed progress checkpoint persistence stops automatic continuation", async () => {
	let attempts = 0;
	const { controller } = fixture({
		store: {
			load: async () => null,
			save: async (_id, state) => {
				if (state?.lastEvaluatedTurn === 1)
					throw new Error("checkpoint save failed");
			},
		},
		runTurn: async () => {
			attempts++;
		},
		evaluate: async () => ({ met: false, reason: "More work remains" }),
	});
	await controller.command("/goal repair");
	await controller.wait();
	await controller.flush();
	expect(attempts).toBe(1);
	expect(controller.tracker.getState()?.turnCount).toBe(1);
	expect(controller.tracker.getState()?.status).toBe("paused");
});

test("a late failed save cannot pause a replacement goal", async () => {
	const writing = gate<void>();
	const release = gate<void>();
	const replacementAccepted = gate<void>();
	const { controller, turns } = fixture({
		store: {
			load: async () => null,
			save: async (_id, state) => {
				if (state?.condition === "old") {
					writing.resolve();
					await release.promise;
					throw new Error("Old snapshot failed");
				}
			},
		},
	});
	controller.tracker.subscribe(state => {
		if (state?.condition === "replacement") replacementAccepted.resolve();
	});
	const old = controller.command("/goal old");
	await writing.promise;
	const replacement = controller.command("/goal replacement");
	await replacementAccepted.promise;
	release.resolve();
	await Promise.all([old, replacement]);
	await controller.wait();
	expect(controller.tracker.getState()?.condition).toBe("replacement");
	expect(controller.tracker.getState()?.status).toBe("achieved");
	expect(turns).toHaveLength(1);
	expect(turns[0]).toContain("replacement");
});
