import { test } from "bun:test";
import assert from "node:assert/strict";
import type { LLMBackend } from "@logician/log-core";
import { AgentSession } from "@logician/log-core/session";
import { createTodoHooks } from "../../application/services/todo-hooks.ts";
import { TodoTracker } from "../../application/todo-tracker.ts";

function tracker(steer: (text: string) => void = () => {}) {
	return new TodoTracker({
		getActiveToolNames: () => ["todo", "write", "read"],
		getMutatingToolNames: () => ["write"],
		getCurrentPromptText: () => "implement the feature",
		isFirstTurn: () => true,
		isPlanMode: () => false,
		modelSupportsToolChoice: () => true,
		steer,
	});
}

test("todo hooks preserve host startup messages, prompt override, diagnostics and stop decisions", async () => {
	const owner = tracker();
	let diagnosed = false;
	const hooks = createTodoHooks(owner, () => {}, {
		beforeAgentStart: async () => ({
			systemPrompt: "host policy",
			messages: [{ role: "user", content: "host context" }],
		}),
		afterToolCall: async () => {
			diagnosed = true;
			return { content: "diagnostic failure", isError: true };
		},
		shouldStopAfterTurn: async () => true,
	});
	const before = await hooks?.beforeAgentStart?.({
		prompt: "implement",
		systemPrompt: "original",
		messages: [],
	});
	assert.equal(before?.systemPrompt, "host policy");
	assert.ok(
		before?.messages?.some(
			message => "content" in message && message.content === "host context",
		),
	);
	assert.ok(
		before?.messages?.some(
			message =>
				"content" in message && String(message.content).includes("MUST call"),
		),
	);
	const after = await hooks?.afterToolCall?.({
		toolCall: { id: "write", name: "write", arguments: "{}" },
		args: {},
		result: "written",
		isError: false,
		iteration: 1,
	});
	assert.equal(diagnosed, true);
	assert.deepEqual(after, { content: "diagnostic failure", isError: true });
	assert.equal(
		await hooks?.shouldStopAfterTurn?.({
			messages: [],
			iteration: 1,
			hadToolCalls: false,
		}),
		true,
	);
});

test("read-only results do not count toward todo mutation nudges", async () => {
	const owner = tracker();
	owner.setPhases([
		{ name: "work", tasks: [{ content: "implement", status: "pending" }] },
	]);
	const hooks = createTodoHooks(owner, () => {}, undefined);
	for (let index = 0; index < 12; index++)
		await hooks?.afterToolCall?.({
			toolCall: { id: String(index), name: "read", arguments: "{}" },
			args: {},
			result: "read",
			isError: false,
			iteration: 1,
		});
	assert.equal(owner.createMidRunNudge(), undefined);
	for (let index = 0; index < 12; index++) owner.onMutatingToolResult("write");
	assert.ok(owner.createMidRunNudge());
});

test("todo completion reminders continue within the same harness run", async () => {
	let session: AgentSession;
	const owner = tracker(text => session.steerQueue(text));
	let calls = 0;
	const backend: LLMBackend = {
		model: "todo-test",
		withModel: () => backend,
		remote: async () => ({ summary: "unused", preserveData: {} }),
		generate: async messages => {
			calls++;
			if (calls === 3)
				assert.match(
					JSON.stringify(messages.at(-1)),
					/still|unfinished|incomplete|remain/i,
				);
			return calls === 1 || calls === 3
				? {
						content: "",
						toolCalls: [
							{
								id: `todo-${calls}`,
								name: "todo",
								arguments: JSON.stringify({ completed: calls === 3 }),
							},
						],
						stopReason: "stop",
					}
				: { content: "Finished", toolCalls: [], stopReason: "stop" };
		},
	};
	session = new AgentSession({
		backend,
		maxIterations: 6,
		config: {
			baseUrl: "http://fake",
			model: "todo-test",
			executionProfile: "minimal",
			proactiveCompactionEnabled: false,
			runtimeHooksEnabled: false,
			hooks: createTodoHooks(owner, () => {}, undefined),
			tools: [
				{
					name: "todo",
					description: "Update tasks",
					parameters: {
						type: "object",
						properties: { completed: { type: "boolean" } },
					},
					execute: async args =>
						JSON.stringify({
							value: {
								phases: [
									{
										name: "work",
										tasks: [
											{
												content: "implement",
												status: args.completed ? "completed" : "pending",
											},
										],
									},
								],
							},
						}),
				},
			],
		},
	});
	await session.prompt("implement the feature");
	assert.equal(calls, 4);
	assert.equal(owner.getPhases()[0]?.tasks[0]?.status, "completed");
	assert.equal(session.phase, "idle");
});

test("todo eagerness uses the current request instead of a stale host prompt", async () => {
	const hooks = createTodoHooks(tracker(), () => {}, undefined);
	const result = await hooks?.beforeAgentStart?.({
		prompt: "How does this work?",
		systemPrompt: "policy",
		messages: [],
	});
	assert.equal(result, undefined);
	const choice = await hooks?.getToolChoice?.({
		messages: [{ role: "user", content: "How does this work?" }],
		iteration: 1,
		availableTools: ["todo"],
	});
	assert.equal(choice, undefined);
});

test("disabled todo configuration removes the tool from the default execution targets", async () => {
	const { createDefaultTools } = await import("../../tools/default-tools.ts");
	assert.equal(
		createDefaultTools({ todoEnabled: false, xdevEnabled: false }).some(
			tool => tool.name === "todo",
		),
		false,
	);
	assert.equal(
		createDefaultTools({ todoEnabled: true, xdevEnabled: false }).some(
			tool => tool.name === "todo",
		),
		true,
	);
});
