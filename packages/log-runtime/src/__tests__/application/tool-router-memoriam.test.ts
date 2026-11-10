import { test } from "bun:test";
import assert from "node:assert/strict";
import type { Tool } from "@logician/log-core";
import { ToolRouter } from "../../application/support/tool-router.ts";
import type { MemoriamGateway } from "../../features/memoriam/memoriam-gateway.ts";

function makeRouter(opts: { enabled: boolean; tools?: Tool[] }) {
	const created: Array<{ sessionIds?: string[] }> = [];
	let enabled = opts.enabled;
	let sessionId = "session-1";
	let contextChanges = 0;
	const memoriam = {
		isEnabled: () => enabled,
		createMemory: async (
			_content: string,
			options: { sessionIds?: string[] },
		) => {
			created.push(options);
			return {};
		},
	} as unknown as MemoriamGateway;
	const router = new ToolRouter({
		cwd: "/tmp/test",
		sessionId,
		currentSessionId: () => sessionId,
		projectTrusted: true,
		tools: opts.tools,
		memoriam,
		emit: () => {},
		onToolAdded: () => {},
		onContextChanged: () => {
			contextChanges++;
		},
		autoStartMcp: false,
	});
	return {
		router,
		created,
		contextChanges: () => contextChanges,
		setSession: (next: string) => {
			sessionId = next;
		},
		setGatewayEnabled: (next: boolean) => {
			enabled = next;
		},
	};
}

const retainOf = (router: ToolRouter) =>
	router.getDefaultTools().find(tool => tool.name === "retain");

void test("live Memoriam toggles add and remove the retain tool", () => {
	const state = makeRouter({ enabled: false });
	assert.equal(retainOf(state.router), undefined);

	state.setGatewayEnabled(true);
	state.router.setMemoriamEnabled(true);
	assert.ok(retainOf(state.router));
	assert.equal(state.contextChanges(), 1);

	state.setGatewayEnabled(false);
	state.router.setMemoriamEnabled(false);
	assert.equal(retainOf(state.router), undefined);
	assert.equal(state.contextChanges(), 2);
});

void test("retain attributes memories to the current conversation session", async () => {
	const state = makeRouter({ enabled: true });
	state.setSession("session-2");

	await retainOf(state.router)?.execute(
		{ items: [{ content: "durable fact" }] },
		{ cwd: "/tmp/test" },
	);

	assert.deepEqual(state.created[0]?.sessionIds, ["session-2"]);
});

void test("caller-supplied tool sets are not changed by Memoriam toggles", () => {
	const custom: Tool = {
		name: "custom",
		label: "custom",
		description: "custom",
		parameters: { type: "object", properties: {} },
		execute: async () => "",
	};
	const state = makeRouter({ enabled: true, tools: [custom] });

	state.router.setMemoriamEnabled(true);
	assert.equal(retainOf(state.router), undefined);
	assert.equal(state.contextChanges(), 0);
});
