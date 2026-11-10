import type { Tool } from "@logician/log-core";
import { ToolSearchIndex } from "@logician/log-core/tools-search-index";
import type {
	InternalResource,
	InternalUrl,
	ProtocolHandler,
} from "../../resources/types.ts";

/** Session-owned catalog. Execution stays in the harness's ToolRegistry. */
export class XdDeviceRegistry implements ProtocolHandler {
	readonly scheme = "xd";
	readonly immutable = true;
	private readonly devices = new Map<string, Tool>();
	private readonly searchIndex = new ToolSearchIndex();

	mount(tool: Tool): void {
		if (!tool.name || /[/?#\s]/.test(tool.name)) {
			throw new Error(`Invalid device name: ${tool.name}`);
		}
		this.devices.set(tool.name, tool);
		this.searchIndex.set(tool);
	}

	unmount(name: string): void {
		this.devices.delete(name);
		this.searchIndex.delete(name);
	}

	clear(): void {
		this.devices.clear();
		this.searchIndex.clear();
	}

	list(): Tool[] {
		return [...this.devices.values()].sort((a, b) =>
			a.name.localeCompare(b.name),
		);
	}

	private get(name: string): Tool {
		const tool = this.devices.get(name);
		if (!tool) {
			throw new Error(
				`Unknown xd:// device: ${name}. Use read with path="xd://" to list available devices.`,
			);
		}
		return tool;
	}

	async resolve(url: InternalUrl): Promise<InternalResource> {
		if (url.target === "" || url.target === "/" || url.target.startsWith("?")) {
			return this.catalog(url);
		}
		const tool = this.get(url.target);
		return {
			url: url.href,
			contentType: "text/markdown",
			content: [
				`# Device: xd://${tool.name}`,
				"",
				tool.description,
				"",
				`Invoke with write path="xd://${tool.name}" and content containing a JSON object matching this schema.`,
				"",
				"## Input Schema",
				"```json",
				JSON.stringify(tool.parameters, null, 2),
				"```",
				...(tool.promptGuidelines?.length
					? ["", "## Guidelines", ...tool.promptGuidelines.map(g => `- ${g}`)]
					: []),
			].join("\n"),
		};
	}

	private catalog(url: InternalUrl): InternalResource {
		const params = new URLSearchParams(
			url.target.startsWith("?") ? url.target.slice(1) : "",
		);
		const query = (params.get("q") ?? "").trim();
		if (query.length > 256)
			throw new Error("Device search query must be at most 256 characters.");
		const integer = (key: string, fallback: number, max: number): number => {
			const value = params.get(key);
			if (value === null) return fallback;
			if (
				!/^\d+$/.test(value) ||
				!Number.isSafeInteger(Number(value)) ||
				Number(value) > max ||
				(key === "limit" && Number(value) < 1)
			)
				throw new Error(
					`Device ${key} must be an integer ${key === "limit" ? "1" : "0"}–${max}.`,
				);
			return Number(value);
		};
		const limit = integer("limit", query ? 5 : 20, 40);
		const offset = integer("offset", 0, Number.MAX_SAFE_INTEGER);
		const tools = query ? this.searchIndex.search(query) : this.list();
		const selected = tools.slice(offset, offset + limit);
		const lines = [
			"# Available xd:// devices",
			"",
			`Showing ${selected.length ? offset + 1 : 0}–${selected.length ? Math.min(offset + limit, tools.length) : 0} of ${tools.length}${query ? ` matches for ${JSON.stringify(query)}` : " devices"}.`,
			'Read xd://?q=<keywords> to search by capability or server. Read xd://<name> for a full schema. Invoke with write path="xd://<name>" and JSON object content.',
			"",
		];
		// Reserve every summary/link before spending the remaining space on schemas.
		let used =
			lines.join("\n").length +
			700 +
			selected.reduce((sum, tool) => sum + tool.name.length * 2 + 340, 0);
		for (const tool of selected) {
			const description = (tool.promptSnippet ?? tool.description)
				.replace(/\s+/g, " ")
				.slice(0, 240);
			lines.push(`- xd://${tool.name}: ${description}`);

			// Search returns usable schemas when they fit; oversized schemas retain
			// an exact lookup URL instead of returning broken/truncated JSON.
			if (query) {
				const schema = JSON.stringify(tool.parameters);
				if (used + schema.length + 50 <= 24000) {
					lines.push(`  Input schema: ${schema}`);
					used += schema.length + 18;
				} else lines.push(`  Read xd://${tool.name} for its input schema.`);
			}
		}
		if (offset + limit < tools.length) {
			params.set("offset", String(offset + limit));
			params.set("limit", String(limit));
			lines.push("", `Next page: xd://?${params.toString()}`);
		}
		if (!tools.length)
			lines.push(
				query
					? "No matching devices. Try different keywords or read xd:// to browse."
					: "No devices are mounted in this session.",
			);
		return {
			url: url.href,
			contentType: "text/markdown",
			isDirectory: true,
			content: lines.join("\n"),
		};
	}

	async complete(query: string) {
		const tools = query.trim() ? this.searchIndex.search(query) : this.list();
		return tools.slice(0, 20).map(tool => ({
			value: `xd://${tool.name}`,
			description: (tool.promptSnippet ?? tool.description).slice(0, 160),
		}));
	}

	/** Decode transport only; ToolRegistry prepares and authorizes the target. */
	resolveCall(
		name: string,
		content: unknown,
	): { name: string; arguments: Record<string, unknown> } {
		const tool = this.get(name);
		if (typeof content !== "string")
			throw new Error(
				"Device content must be a JSON object encoded as a string.",
			);
		let args: unknown;
		try {
			args = JSON.parse(content);
		} catch {
			throw new Error(`Invalid JSON for xd://${name}. Expected a JSON object.`);
		}
		if (!args || typeof args !== "object" || Array.isArray(args)) {
			throw new Error(
				`Invalid arguments for xd://${name}. Expected a JSON object.`,
			);
		}
		return { name: tool.name, arguments: args as Record<string, unknown> };
	}
}
