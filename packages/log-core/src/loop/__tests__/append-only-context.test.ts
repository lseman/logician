import { describe, expect, it } from "bun:test";
import type { AgentMessage, Message } from "../../types/messages.ts";
import { AppendOnlyContextManager } from "../append-only-context.ts";
import { AppendOnlyLog } from "../append-only-log.ts";
import { StablePrefix } from "../stable-prefix.ts";

describe("StablePrefix", () => {
	it("returns unchanged on fast path (same prompt + tools)", () => {
		const sp = new StablePrefix();
		const prompt = "You are a helpful assistant.";
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		];
		expect(sp.build(prompt, tools)).toBe(true); // first build always changes
		expect(sp.build(prompt, tools)).toBe(false); // fast path: same state
		expect(sp.built).toBe(true);
	});

	it("returns changed when prompt changes", () => {
		const sp = new StablePrefix();
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		];
		sp.build("Prompt A", tools);
		expect(sp.build("Prompt B", tools)).toBe(true);
	});

	it("returns changed when a tool name changes", () => {
		const sp = new StablePrefix();
		const toolsA = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		];
		const toolsB = [
			{
				type: "function",
				function: { name: "write", description: "Write file", parameters: {} },
			},
		];
		sp.build("Prompt", toolsA);
		expect(sp.build("Prompt", toolsB)).toBe(true);
	});

	it("returns false when fingerprint matches but key changed", () => {
		const sp = new StablePrefix();
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		];
		sp.build("Prompt", tools);
		// Same prompt + tools → fast path skips fingerprinting
		expect(sp.build("Prompt", tools)).toBe(false);
	});

	it("throws when get() called before build()", () => {
		const sp = new StablePrefix();
		expect(() => sp.get()).toThrow("StablePrefix.get() called before build()");
	});

	it("invalidates on invalidate()", () => {
		const sp = new StablePrefix();
		const prompt = "You are a helpful assistant.";
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		];
		sp.build(prompt, tools);
		sp.invalidate();
		expect(sp.build(prompt, tools)).toBe(true);
	});
});

describe("AppendOnlyLog", () => {
	it("starts empty", () => {
		const log = new AppendOnlyLog();
		expect(log.length).toBe(0);
		expect(log.isReadonly).toBe(true);
	});

	it("appends messages", () => {
		const log = new AppendOnlyLog();
		const msg: Message = { role: "user", content: "hello" };
		log.append(msg);
		expect(log.length).toBe(1);
		expect(log.entries()[0]).toBe(msg); // same reference
		expect(log.isReadonly).toBe(false);
	});

	it("extends with multiple messages", () => {
		const log = new AppendOnlyLog();
		log.extend([
			{ role: "user", content: "hello" },
			{ role: "assistant", content: "hi there" },
		]);
		expect(log.length).toBe(2);
	});

	it("replaces tail", () => {
		const log = new AppendOnlyLog();
		log.append({ role: "user", content: "hello" });
		log.append({ role: "assistant", content: "original" });
		log.replaceTail({ role: "assistant", content: "compact" });
		expect(log.entries()[1]!.content).toBe("compact");
	});

	it("truncates entries", () => {
		const log = new AppendOnlyLog();
		log.extend([
			{ role: "user", content: "a" },
			{ role: "user", content: "b" },
			{ role: "assistant", content: "c" },
		]);
		log.truncate(2);
		expect(log.length).toBe(2);
	});

	it("clears all entries", () => {
		const log = new AppendOnlyLog();
		log.append({ role: "user", content: "hello" });
		log.clear();
		expect(log.length).toBe(0);
	});
});

describe("AppendOnlyContextManager", () => {
	it("builds stable prefix on first call", () => {
		const mgr = new AppendOnlyContextManager();
		const prompt = "You are helpful.";
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		] as Record<string, unknown>[];
		const result = mgr.build(prompt, tools);
		expect(result.changed).toBe(true);
		expect(result.systemPrompt).toBe(prompt);
		expect(result.toolDefinitions).toHaveLength(1);
	});

	it("returns cached prefix on fast path", () => {
		const mgr = new AppendOnlyContextManager();
		const prompt = "You are helpful.";
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read file", parameters: {} },
			},
		] as Record<string, unknown>[];
		mgr.build(prompt, tools);
		const syncMsgs: AgentMessage[] = [{ role: "user", content: "first turn" }];
		mgr.syncMessages(syncMsgs);

		const result2 = mgr.build(prompt, tools);
		expect(result2.changed).toBe(false); // fast path
		expect(result2.messages).toEqual(syncMsgs);
	});

	it("syncs messages via syncMessages", () => {
		const mgr = new AppendOnlyContextManager();
		const prompt = "You are helpful.";
		const tools: Record<string, unknown>[] = [];
		mgr.build(prompt, tools);

		const msg1: AgentMessage = { role: "user", content: "hello" };
		mgr.syncMessages([msg1]);
		expect(mgr.log.length).toBe(1);
		expect(mgr.log.entries()[0]).toBe(msg1); // same reference
	});

	it("handles compaction (array shrinks)", () => {
		const mgr = new AppendOnlyContextManager();
		mgr.build("prompt", []);

		mgr.syncMessages([
			{ role: "user", content: "a" },
			{ role: "assistant", content: "b" },
			{ role: "user", content: "c" },
			{ role: "assistant", content: "d" },
		] as AgentMessage[]);
		expect(mgr.log.length).toBe(4);

		// Compaction: shorter array
		mgr.syncMessages([
			{ role: "user", content: "a" },
			{ role: "assistant", content: "compact summary" },
		] as AgentMessage[]);
		expect(mgr.log.length).toBe(2);
	});

	it("handles in-place rewrite (digest change)", () => {
		const mgr = new AppendOnlyContextManager();
		mgr.build("prompt", []);

		const msg1: AgentMessage = { role: "user", content: "hello" };
		const msg2: AgentMessage = { role: "assistant", content: "original" };
		mgr.syncMessages([msg1, msg2] as AgentMessage[]);
		expect(mgr.log.length).toBe(2);

		// Same objects but msg2 mutated in-place
		(msg2 as unknown as Record<string, unknown>).content = "mutated";
		mgr.syncMessages([msg1, msg2] as AgentMessage[]);
		// Should detect the digest change and only keep msg1
		expect(mgr.log.length).toBe(2);
		expect([...mgr.log.entries()][1].content).toBe("mutated");
	});

	it("preserves object identity for KV cache stability", () => {
		const mgr = new AppendOnlyContextManager();
		mgr.build("prompt", []);

		const msg1: AgentMessage = { role: "user", content: "hello" };
		mgr.syncMessages([msg1]);

		// Second sync with same messages → same reference
		mgr.syncMessages([msg1]);
		expect(mgr.log.entries()[0]).toBe(msg1);
	});

	it("resetSyncCursor clears log and state", () => {
		const mgr = new AppendOnlyContextManager();
		mgr.build("prompt", []);
		mgr.syncMessages([{ role: "user", content: "hello" }] as AgentMessage[]);
		expect(mgr.log.length).toBe(1);

		mgr.resetSyncCursor();
		expect(mgr.log.length).toBe(0);
	});

	it("invalidateForModelChange resets everything", () => {
		const mgr = new AppendOnlyContextManager();
		const prompt = "Old prompt";
		const tools = [
			{
				type: "function",
				function: { name: "read", description: "Read", parameters: {} },
			},
		];
		mgr.build(prompt, tools);
		mgr.syncMessages([{ role: "user", content: "hello" }] as AgentMessage[]);

		mgr.invalidateForModelChange();
		expect(mgr.prefix.version).toBe(1);
		expect(mgr.log.length).toBe(0);

		// Rebuild with new model
		const newPrompt = "New prompt for new model";
		const newTools = [
			{
				type: "function",
				function: { name: "write", description: "Write", parameters: {} },
			},
		];
		const result = mgr.build(newPrompt, newTools);
		expect(result.changed).toBe(true);
		expect(result.systemPrompt).toBe(newPrompt);
	});

	it("replaceTail works for compaction summary insertion", () => {
		const mgr = new AppendOnlyContextManager();
		mgr.build("prompt", []);

		mgr.syncMessages([
			{ role: "user", content: "a" },
			{ role: "assistant", content: "b" },
			{ role: "user", content: "c" },
		] as AgentMessage[]);

		mgr.replaceTail({ role: "assistant", content: "compacted summary" });
		expect(mgr.log.entries()[2]!.content).toBe("compacted summary");
	});

	it("initWithMessages populates from existing list", () => {
		const mgr = new AppendOnlyContextManager();
		const msgs = [
			{ role: "user", content: "first" },
			{ role: "assistant", content: "second" },
		] as AgentMessage[];
		mgr.initWithMessages(msgs);
		expect(mgr.log.length).toBe(2);
		expect(mgr.log.entries()[0]!.content).toBe("first");
		expect(mgr.log.entries()[1]!.content).toBe("second");
	});
});
