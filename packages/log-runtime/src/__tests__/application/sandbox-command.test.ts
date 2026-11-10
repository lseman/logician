import { expect, test } from "bun:test";
import type { RuntimeEvent } from "@logician/log-core/events";
import { SandboxCommand } from "../../application/services/sandbox-command.ts";
import { executionCommand } from "../../features/commands/execution-command.ts";
import { createSandboxTool, type SandboxProfile } from "../../tools/sandbox.ts";

test("sandbox commands preserve the entire shell expression without asking the model", async () => {
	const received: unknown[] = [];
	const events: RuntimeEvent[] = [];
	let profile: SandboxProfile = "code";
	const commands = new SandboxCommand({
		cwd: process.cwd(),
		getProfile: () => profile,
		setProfile: value => {
			profile = value;
		},
		emit: event => events.push(event),
		tool: {
			...createSandboxTool(),
			execute: async args => {
				received.push(args);
				return { content: "hello", isError: false };
			},
		},
	});
	await commands.command('/sandbox echo "hello  world" | cat');
	await commands.command('/sandbox run printf "%s" "ok"');
	expect(received).toEqual([
		{ command: 'echo "hello  world" | cat' },
		{ command: 'printf "%s" "ok"' },
	]);
	await commands.command("/sandbox profile full");
	expect<string>(profile).toBe("full");
	await expect(commands.command("/sandbox profile dev")).rejects.toThrow(
		"Usage",
	);
	expect(
		events.some(event => event.type === "notice" && event.text === "hello"),
	).toBe(true);
});

test("direct sandbox commands are drained on cancellation and reject after shutdown", async () => {
	let entered!: () => void;
	const started = new Promise<void>(resolve => {
		entered = resolve;
	});
	let signal: AbortSignal | undefined;
	const commands = new SandboxCommand({
		cwd: process.cwd(),
		getProfile: () => "code",
		setProfile: () => {},
		emit: () => {},
		tool: {
			...createSandboxTool(),
			execute: async (_args, ctx) => {
				signal = ctx.signal;
				entered();
				await new Promise<void>((_resolve, reject) =>
					ctx.signal?.addEventListener(
						"abort",
						() => reject(ctx.signal?.reason),
						{ once: true },
					),
				);
				return "unexpected";
			},
		},
	});
	const work = commands.command("/sandbox sleep 50");
	await started;
	expect(commands.isActive()).toBe(true);
	await commands.cancel();
	await work;
	expect(signal?.aborted).toBe(true);
	expect(commands.isActive()).toBe(false);
	commands.closeAdmission();
	await expect(commands.command("/sandbox echo no")).rejects.toThrow("stopped");
});

test("none profile executes on host, records status, and never overrides another tool's policy", async () => {
	const host = createSandboxTool(() => "none");
	const isolated = createSandboxTool(() => "full");
	expect(isolated).not.toBe(host);
	const result = await host.execute(
		{ command: "printf host-ok", profile: "full" },
		{ cwd: process.cwd() },
	);
	expect(typeof result).toBe("object");
	if (typeof result !== "string") {
		expect(result.content).toBe("host-ok");
		expect(result.details?.profile).toBe("none");
		expect(result.details?.exitCode).toBe(0);
		expect(result.details?.status).toBe("completed");
	}
	for (const timeout of [-1, 0, Infinity, NaN]) {
		const result = await host.execute(
			{ command: "echo should-not-run", timeout },
			{ cwd: process.cwd() },
		);
		expect(typeof result !== "string" && result.isError).toBe(true);
	}
});

test("Auto status is read-only, supports explicit modes, and validates typos", () => {
	expect(executionCommand("status", "minimal", 10).profile).toBeUndefined();
	expect(executionCommand("on", "minimal").profile).toBe("autonomous");
	expect(executionCommand("off", "autonomous").profile).toBe("minimal");
	expect(executionCommand("toggle", "minimal").profile).toBe("autonomous");
	expect(executionCommand("status", "autonomous", 10).text).toContain(
		"10 iterations",
	);
	expect(() => executionCommand("of", "autonomous")).toThrow("Usage");
});
