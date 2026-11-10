import { expect, test } from "bun:test";
import type { Tool } from "@logician/log-core";
import { InternalUrlRouter } from "../../resources/router.ts";
import { XdDeviceRegistry } from "../../tools/support/xd-device-registry.ts";

function tool(name: string, description = "A connected capability"): Tool {
	return {
		name,
		description,
		parameters: { type: "object", properties: { query: { type: "string" } } },
		execute: async () => "not invoked by discovery",
	};
}
function catalog() {
	const devices = new XdDeviceRegistry();
	const router = new InternalUrlRouter();
	router.register(devices);
	return { devices, router };
}

test("device discovery pages large catalogs and returns ranked schemas without executing tools", async () => {
	const { devices, router } = catalog();
	for (let i = 0; i < 1000; i++)
		devices.mount(tool(`noise_${i}`, "Search unrelated records"));
	devices.mount({
		...tool("issues", "Search open issues and pull requests"),
		origin: { kind: "mcp", server: "github", tool: "search_issues" },
	});
	const page = await router.resolve("xd://");
	expect(page.content).toContain("of 1001 devices");
	expect((page.content.match(/^- xd:\/\//gm) ?? []).length).toBe(20);
	expect(page.content).toContain("Next page: xd://?offset=20&limit=20");
	const result = await router.resolve("xd://?q=github+issues&limit=1");
	expect(result.content).toContain("xd://issues");
	expect(result.content).toContain('Input schema: {"type":"object"');
	expect(result.content).not.toContain("xd://noise");
	expect(devices.resolveCall("issues", '{"query":"bug"}')).toEqual({
		name: "issues",
		arguments: { query: "bug" },
	});
	expect(() => devices.resolveCall("issue", "{}")).toThrow(
		"Unknown xd:// device",
	);
});

test("search index follows replacements, removals, clear, and session isolation", async () => {
	const { devices, router } = catalog();
	devices.mount(tool("item", "find zebras"));
	expect((await router.resolve("xd://?q=zebras")).content).toContain(
		"xd://item",
	);
	devices.mount(tool("item", "find otters"));
	expect((await router.resolve("xd://?q=zebras")).content).toContain(
		"No matching devices",
	);
	expect((await router.resolve("xd://?q=otters")).content).toContain(
		"xd://item",
	);
	const other = catalog();
	expect((await other.router.resolve("xd://?q=otters")).content).toContain(
		"No matching devices",
	);
	devices.unmount("item");
	expect((await router.resolve("xd://?q=otters")).content).toContain(
		"No matching devices",
	);
	devices.mount(tool("item", "otters"));
	devices.clear();
	expect((await router.resolve("xd://")).content).toContain("No devices");
});

test("catalog search bounds output and preserves oversized schemas behind exact reads", async () => {
	const { devices, router } = catalog();
	for (let i = 0; i < 40; i++)
		devices.mount({
			...tool(`search_${i}`, "search ".repeat(400)),
			parameters: { type: "object", description: "x".repeat(50000) },
		});
	const result = await router.resolve("xd://?q=search&limit=40");
	expect(result.content.length).toBeLessThanOrEqual(24000);
	expect(result.content).toContain("for its input schema");
	expect((await router.resolve("xd://search_0")).content).toContain(
		"x".repeat(50000),
	);
	for (const query of [
		"limit=0",
		"limit=41",
		"limit=NaN",
		"offset=-1",
		"offset=9007199254740992",
		`q=${"x".repeat(257)}`,
	])
		await expect(router.resolve(`xd://?${query}`)).rejects.toThrow();
});

test("device completion searches by capability and advertises exact URLs", async () => {
	const { devices, router } = catalog();
	devices.mount(tool("capture_view", "Capture a browser screenshot"));
	expect(await router.complete("xd", "screenshot")).toEqual([
		{ value: "xd://capture_view", description: "Capture a browser screenshot" },
	]);
});
