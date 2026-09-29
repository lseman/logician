import { describe, expect, it } from "bun:test";
import type {
	AgentEvent,
	AssistantMessage,
	StopReason,
	ToolCall,
	WireMessage,
} from "./index.ts";

describe("wire types", () => {
	it("ToolCall has correct shape", () => {
		const call: ToolCall = {
			id: "call_123",
			name: "read_file",
			arguments: '{"path": "test.txt"}',
		};
		expect(call.id).toBe("call_123");
		expect(call.name).toBe("read_file");
	});

	it("ToolResult has correct shape", () => {
		const result: ToolResult = {
			toolCallId: "call_123",
			content: "file contents",
			details: { size: 100 },
		};
		expect(result.toolCallId).toBe("call_123");
		expect(result.content).toBe("file contents");
	});

	it("StopReason includes all values", () => {
		const reasons: StopReason[] = [
			"stop",
			"length",
			"toolUse",
			"error",
			"aborted",
		];
		expect(reasons).toHaveLength(5);
	});

	it("AgentEvent has correct structure", () => {
		const event: AgentEvent = {
			type: "agent_start",
		};
		expect(event.type).toBe("agent_start");

		const turnEvent: AgentEvent = {
			type: "turn_start",
			turnId: "turn_1",
		};
		expect(turnEvent.turnId).toBe("turn_1");

		const toolEvent: AgentEvent = {
			type: "tool_execution_start",
			toolCallId: "call_123",
			toolName: "read_file",
			args: { path: "test.txt" },
		};
		expect(toolEvent.toolName).toBe("read_file");
	});

	it("WireMessage includes AssistantMessage", () => {
		const msg: AssistantMessage = {
			role: "assistant",
			content: null,
			tool_calls: [
				{
					id: "call_123",
					name: "read_file",
					arguments: '{"path": "test.txt"}',
				},
			],
		};
		const wireMsg: WireMessage = msg;
		expect(wireMsg.role).toBe("assistant");
	});
});
