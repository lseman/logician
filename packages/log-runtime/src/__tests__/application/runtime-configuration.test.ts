import { describe, expect, test } from "bun:test";
import type { AgentConfig } from "@logician/log-core";
import type { RuntimeEvent } from "@logician/log-core/events";
import {
	RuntimeConfiguration,
	type RuntimeSettingsSession,
	type RuntimeSettingsTools,
} from "../../application/services/runtime-configuration.ts";

class FakeSession implements RuntimeSettingsSession {
	patches: Partial<AgentConfig>[] = [];
	thinkingLevels: string[] = [];
	autoCompaction: boolean[] = [];
	models = {
		setThinkingLevel: (level: NonNullable<AgentConfig["thinkingLevel"]>) => {
			this.thinkingLevels.push(level);
		},
	};

	configure(patch: Partial<AgentConfig>): void {
		this.patches.push(patch);
	}

	enableAutoCompaction(enabled: boolean): void {
		this.autoCompaction.push(enabled);
	}
}

class FakeTools implements RuntimeSettingsTools {
	graphician: boolean[] = [];
	fffgrep: boolean[] = [];
	setGraphicianEnabled(enabled: boolean): void {
		this.graphician.push(enabled);
	}
	setFffgrepEnabled(enabled: boolean): void {
		this.fffgrep.push(enabled);
	}
}

class FakeMemoriam {
	enabled = true;
	closes = 0;
	isEnabled(): boolean {
		return this.enabled;
	}
	setEnabled(enabled: boolean): void {
		this.enabled = enabled;
		if (!enabled) this.closes++;
	}
}

function createRuntimeConfiguration() {
	const config = {
		baseUrl: "http://localhost",
		model: "test",
		tools: [{ name: "base" }],
		cwd: "/tmp",
		maxIterations: 3,
	} as AgentConfig;
	const session = new FakeSession();
	const tools = new FakeTools();
	const memoriam = new FakeMemoriam();
	const backendLevels: string[] = [];
	const events: RuntimeEvent[] = [];
	let legroomCloses = 0;
	let legroomEnabled = true;
	const runtime = new RuntimeConfiguration({
		config,
		backend: {
			setDefaultThinkingLevel: level => backendLevels.push(level),
		},
		session: () => session,
		sessionId: () => "session-1",
		tools,
		interactions: { mode: "acceptEdits" },
		legroom: {
			isEnabled: () => legroomEnabled,
			setEnabled: enabled => {
				legroomEnabled = enabled;
				if (!enabled) legroomCloses++;
			},
		},
		memoriam,
		defaultTools: () => config.tools,
		setReasoner: () => {},
		emit: event => events.push(event),
		postEditDiagnostics: true,
	});
	return {
		runtime,
		config,
		session,
		tools,
		memoriam,
		backendLevels,
		events,
		legroomCloses: () => legroomCloses,
	};
}

describe("RuntimeConfiguration", () => {
	test("propagates model settings to config, session, and backend", () => {
		const state = createRuntimeConfiguration();
		state.runtime.update({ thinkingLevel: "high", temperature: 0.2 });
		expect(state.config.thinkingLevel).toBe("high");
		expect(state.config.temperature).toBe(0.2);
		expect(state.session.thinkingLevels).toEqual(["high"]);
		expect(state.backendLevels).toEqual(["high"]);
		expect(state.session.patches).toContainEqual({ temperature: 0.2 });
	});

	test("updates tool availability and reconfigures the live session", () => {
		const state = createRuntimeConfiguration();
		state.runtime.update({ graphicianEnabled: false, fffgrepEnabled: true });
		expect(state.tools.graphician).toEqual([false]);
		expect(state.tools.fffgrep).toEqual([true]);
		expect(state.session.patches.at(-1)?.tools).toEqual(state.config.tools);
	});

	test("owns feature lifecycle side effects and notices", () => {
		const state = createRuntimeConfiguration();
		state.runtime.update({ memoriamEnabled: false, legroomEnabled: false });
		expect(state.memoriam.enabled).toBe(false);
		expect(state.memoriam.closes).toBe(1);
		expect(state.legroomCloses()).toBe(1);
		expect(state.events).toHaveLength(2);
		expect(state.runtime.read().legroomEnabled).toBe(false);
	});
});

test("RTK setting changes affect bash calls in an already-created session", async () => {
	const { AgentSession } = await import("@logician/log-core/session");
	const { PermissionPolicy } = await import("@logician/log-core/permissions");
	const { mkdtempSync, writeFileSync, rmSync } = await import("node:fs");
	const { tmpdir } = await import("node:os");
	const path = await import("node:path");
	const root = mkdtempSync(path.join(tmpdir(), "logician-rtk-settings-"));
	const originalPath = process.env.PATH;
	writeFileSync(
		path.join(root, "rtk"),
		'#!/bin/sh\nprintf "rtk %s\\n" "$2"\n',
		{ mode: 0o755 },
	);
	process.env.PATH = `${root}${path.delimiter}${originalPath ?? ""}`;
	const commands: unknown[] = [];
	let calls = 0;
	const backend: import("@logician/log-core").LLMBackend = {
		model: "settings-test",
		withModel: () => backend,
		remote: async () => ({ summary: "unused", preserveData: {} }),
		generate: async () => {
			calls++;
			return calls % 2 === 1
				? {
						content: "",
						stopReason: "stop",
						toolCalls: [
							{
								id: `call-${calls}`,
								name: "bash",
								arguments: JSON.stringify({ command: "git status" }),
							},
						],
					}
				: { content: "Done", stopReason: "stop", toolCalls: [] };
		},
	};
	const state = createRuntimeConfiguration();
	const session = new AgentSession({
		backend,
		cwd: root,
		maxIterations: 3,
		config: {
			...state.config,
			cwd: root,
			executionProfile: "minimal",
			runtimeHooksEnabled: false,
			rtkProxyEnabled: false,
			permissions: new PermissionPolicy({ mode: "acceptAll" }),
			tools: [
				{
					name: "bash",
					description: "Capture command",
					parameters: {
						type: "object",
						properties: { command: { type: "string" } },
					},
					execute: async args => {
						commands.push(args.command);
						return "ok";
					},
				},
			],
		},
	});
	state.session.configure = patch => session.configure(patch);
	try {
		await session.prompt("Check status before enabling proxying");
		state.runtime.update({ rtkProxyEnabled: true });
		await session.prompt("Check status with proxying");
		state.runtime.update({ rtkProxyEnabled: false });
		await session.prompt("Check status after disabling proxying");
		expect(commands).toEqual(["git status", "rtk git status", "git status"]);
		expect(state.runtime.read().rtkProxyEnabled).toBe(false);
	} finally {
		if (originalPath === undefined) delete process.env.PATH;
		else process.env.PATH = originalPath;
		rmSync(root, { recursive: true, force: true });
	}
});
