/**
 * Owns the session's tool registry and tool-provided prompt context.
 * The bridge consumes this state but remains responsible for assembling the
 * complete system prompt.
 */

import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { Tool } from "@logician/log-core";
import type { RuntimeEvent } from "@logician/log-core/events";
import type { KernelManager } from "../../features/eval/kernel-manager.ts";
import { HubProcessManager } from "../../features/hub/process-manager.ts";
import type { LspClientPool } from "../../features/lsp/lsp-client-pool.ts";
import {
	McpServerRegistry,
	type McpSnapshotResult,
	type McpToggleResult,
	setMcpRegistryInstance,
} from "../../features/mcp/mcp-server-registry.ts";
import type { MemoriamGateway } from "../../features/memoriam/memoriam-gateway.ts";
import type { Prompt } from "../../features/prompts/loader.ts";
import type { Skill } from "../../features/skills/loader.ts";
import { createReadSkillTool } from "../../features/skills/read-skill-tool.ts";
import { ArtifactRegistry } from "../../resources/artifact-manager.ts";
import { createInternalUrlRouter } from "../../resources/default-router.ts";
import type {
	ProtocolHandler,
	ResolveContext,
	UrlCompletion,
} from "../../resources/types.ts";
import {
	createDefaultTools,
	filterCoreTools,
	isDiscoverableTool,
} from "../../tools/default-tools.ts";
import { graphician } from "../../tools/graphician.ts";
import { createReadTool, read } from "../../tools/read-file.ts";
import { isFffGrepTool } from "../../tools/registry.ts";
import {
	createSandboxTool,
	type SandboxProfile,
	sandbox,
} from "../../tools/sandbox.ts";
import { createGrepTool, grep } from "../../tools/search.ts";
import { XdDeviceRegistry } from "../../tools/support/xd-device-registry.ts";
import { createWriteTool, write } from "../../tools/write-file.ts";
import { resolveWebSearchConfig } from "../environment.ts";
import { ResourceCatalog } from "./resource-catalog.ts";
export interface ToolRouterDeps {
	cwd: string;
	sessionId: string;
	projectTrusted: boolean;
	tools?: Tool[];
	extraTools?: Tool[];
	webSearch?: Partial<{ baseUrl: string; maxResults: number }>;
	graphicianEnabled?: boolean;
	fffgrepEnabled?: boolean;
	emit: (event: RuntimeEvent) => void;
	/** Add a tool to the live default set (propagates into the harness configuration). */
	onToolAdded: (tool: Tool) => void;
	/** MCP/skills context changed (even with no new tools) — bridge should rebuild the system prompt. */
	onContextChanged: () => void;
	/**
	 * Start MCP discovery in the background the moment this router is
	 * constructed, instead of waiting for the first caller that needs it.
	 * Defaults to true for real sessions — this is a construction-time
	 * side-effect switch only. Set false to keep construction free of network/
	 * subprocess side effects — tests that stub `mcpRegistry` or
	 * `loadMcpToolsOnce()` after construction need this, since otherwise the
	 * real load can already be in flight (and win the memoized promise) by
	 * the time the stub is installed.
	 */
	autoStartMcp?: boolean;
	/** Pre-constructed kernel manager for eval/workpool tools. */
	kernelManager?: KernelManager;
	/** Pre-constructed LSP client pool for language server queries. */
	lspPool?: LspClientPool;
	/** Whether xd:// device mounting is enabled (default: true). */
	xdevEnabled?: boolean;
	/** Whether the `todo` tool is included (default: true). */
	todoEnabled?: boolean;
	/** Memoriam gateway; when enabled, adds the `retain` tool. */
	memoriam?: MemoriamGateway;
}

/** Snapshot of MCP/skill state as reported by getState()/init(). */
export interface ToolRouterStatus {
	mcpServerCount: number;
	mcpToolCount: number;
	mcpErrors: string[];
	mcpLoaded: boolean;
	mcpLoading: boolean;
	skillsInjected: boolean;
	skillsVisible: boolean;
	loadedSkills: Skill[];
	enabledPluginRoots: Array<{ name: string; installPath: string }>;
}

// ── Tool providers ───────────────────────────────────────────────────────
// A ToolProvider is a source of dynamically-discovered tools (as opposed to
// the static createDefaultTools() set) that loads asynchronously and
// contributes tools plus a system-prompt context string. MCP fits this
// shape exactly (createMcpProvider() below) and is the reference
// implementation. Skills does not: it carries genuinely different
// per-source state (enabledPluginRoots, per-diagnostic emits, one
// read_skill tool synthesized from the *entire* loaded set rather than
// "the tools this source contributes") that would have to be faked to fit
// ToolProviderResult, so it has its own ResourceCatalog module
// rather than being forced through this interface. Add a source here only
// when it actually matches this shape — a fabricated fit is worse than no
// seam.

/** Result of a ToolProvider's load(): the tools it contributes plus any
 * system-prompt context and diagnostics. Tools/context accumulate into the
 * router's state; errors are surfaced but never block other providers. */
interface ToolProviderResult {
	tools: Tool[];
	/** Text appended to the system prompt (server status, skill catalog, ...). */
	context?: string;
	errors?: string[];
}

export interface ToolProvider {
	readonly id: string;
	/** Run this provider's discovery. Called at most once per ToolRouter
	 * instance (loaded state is tracked by the caller, not the provider). */
	load(): Promise<ToolProviderResult>;
}

export class ToolRouter {
	private readonly cwd: string;
	private readonly sessionId: string;
	private readonly projectTrusted: boolean;
	private readonly emit: (event: RuntimeEvent) => void;
	private readonly onToolAdded: (tool: Tool) => void;
	private readonly onContextChanged: () => void;

	private defaultTools: Tool[];
	private readonly hubManager: HubProcessManager | undefined;
	private sandboxMode: SandboxProfile = "code";
	private readonly resourceRouter = createInternalUrlRouter();
	private readonly devices = new XdDeviceRegistry();
	private readonly xdevEnabled: boolean;
	private readonly mcpRegistry = new McpServerRegistry();
	private readonly mcpProvider: ToolProvider;
	private mcpLoaded = false;
	private disposed = false;
	private mcpLoadPromise: Promise<void> | null = null;
	private mcpServerCount = 0;
	private mcpErrors: string[] = [];
	private disabledFffTools: Tool[] = [];
	private fffgrepEnabled: boolean;
	private mcpSystemContext = "";

	private readonly catalog: ResourceCatalog;

	private static readonly SANDBOX_CYCLE: SandboxProfile[] = [
		"none",
		"code",
		"full",
	];

	constructor(deps: ToolRouterDeps) {
		this.xdevEnabled = deps.xdevEnabled !== false;
		this.cwd = deps.cwd;
		this.sessionId = deps.sessionId;
		setMcpRegistryInstance(this.mcpRegistry);
		this.projectTrusted = deps.projectTrusted;
		this.emit = deps.emit;
		this.onToolAdded = deps.onToolAdded;
		this.onContextChanged = deps.onContextChanged;
		this.catalog = new ResourceCatalog({
			cwd: this.cwd,
			trusted: this.projectTrusted,
			emit: this.emit,
			changed: () => {
				const readSkill = createReadSkillTool(() => this.catalog.skills);
				if (readSkill) this.addTool(readSkill);
				this.onContextChanged();
			},
		});
		this.fffgrepEnabled = deps.fffgrepEnabled !== false;
		const defaultWebSearch = resolveWebSearchConfig();
		const webSearch = {
			baseUrl: deps.webSearch?.baseUrl || defaultWebSearch.baseUrl,
			maxResults: deps.webSearch?.maxResults ?? defaultWebSearch.maxResults,
		};
		this.hubManager = deps.tools?.length
			? undefined
			: new HubProcessManager({
					stateDir: mkdtempSync(join(tmpdir(), "logician-hub-runtime-")),
				});
		this.defaultTools = deps.tools?.length
			? deps.tools
			: createDefaultTools({
					webSearch,
					graphicianEnabled: deps.graphicianEnabled,
					resourceRouter: this.resourceRouter,
					devices: this.devices,
					xdevEnabled: this.xdevEnabled,
					kernelManager: deps.kernelManager,
					hubManager: this.hubManager,
					todoEnabled: deps.todoEnabled,
					memoriam: deps.memoriam,
					sessionId: deps.sessionId,
				});
		if (deps.extraTools?.length) {
			this.defaultTools = [
				...this.defaultTools,
				...deps.extraTools.filter(
					tool =>
						!this.defaultTools.some(existing => existing.name === tool.name),
				),
			];
		}
		if (!this.fffgrepEnabled) {
			this.disabledFffTools = this.defaultTools.filter(isFffGrepTool);
			this.defaultTools = this.defaultTools.filter(
				tool => !isFffGrepTool(tool),
			);
		}
		this.resourceRouter.register(this.devices);
		ArtifactRegistry.instance().init({
			cwd: this.cwd,
			sessionId: this.sessionId,
		});
		// Bind only our built-ins; preserve explicitly supplied custom read/write/grep tools.
		this.defaultTools = this.defaultTools.map(tool =>
			tool === read
				? createReadTool(this.resourceRouter)
				: tool === write
					? createWriteTool(this.devices, this.resourceRouter)
					: tool === sandbox
						? createSandboxTool(() => this.sandboxMode)
						: tool === grep
							? createGrepTool(this.resourceRouter)
							: tool,
		);
		this.syncDevices();
		this.mcpProvider = this.createMcpProvider();

		// Fire-and-forget: start MCP connections as soon as Logician opens,
		// without blocking the first turn. Opt out (autoStartMcp: false) to keep construction
		// free of side effects — see ToolRouterDeps.
		if (deps.autoStartMcp !== false) void this.loadMcpToolsOnce();
	}

	// ── Default tools ────────────────────────────────────────────────────

	getDefaultTools(): Tool[] {
		// Register every execution target, including device aliases. Provider
		// visibility is a separate policy; filtering here made xd:// targets
		// disappear before the harness could prepare and authorize them.
		return this.defaultTools.map(tool =>
			isDiscoverableTool(tool) &&
			!filterCoreTools([tool]).length &&
			tool.deferred === undefined
				? { ...tool, deferred: true }
				: tool,
		);
	}

	/** Register a session-owned internal URL handler (e.g. cfg://). */
	registerResourceHandler(handler: ProtocolHandler): void {
		this.resourceRouter.register(handler);
	}

	// ── Internal URL completion ─────────────────────────────────────────

	/** Schemes whose resource handler supports host/path autocomplete. */
	internalUrlCompletionSchemes(): string[] {
		return this.resourceRouter.completionSchemes();
	}

	/**
	 * Candidates for a `scheme://<query>` token, delegated to the resource
	 * router's handler. Returns null when the scheme has no completions.
	 */
	async completeInternalUrl(
		scheme: string,
		query: string,
		context?: ResolveContext,
	): Promise<UrlCompletion[] | null> {
		return this.resourceRouter.complete(scheme, query, context);
	}

	private syncDevices(): void {
		this.devices.clear();
		if (!this.xdevEnabled) return;
		for (const tool of this.defaultTools) {
			if (isDiscoverableTool(tool)) this.devices.mount(tool);
		}
	}

	setGraphicianEnabled(enabled: boolean): void {
		const hasGraphician = this.defaultTools.some(
			tool => tool.name === graphician.name,
		);
		if (enabled === hasGraphician) return;
		this.defaultTools = enabled
			? [graphician, ...this.defaultTools]
			: this.defaultTools.filter(tool => tool.name !== graphician.name);
		this.syncDevices();
		this.onContextChanged();
	}

	setFffgrepEnabled(enabled: boolean): void {
		if (enabled === this.fffgrepEnabled) return;
		this.fffgrepEnabled = enabled;
		if (enabled) {
			if (!this.disabledFffTools.length) return;
			this.defaultTools = [...this.defaultTools, ...this.disabledFffTools];
			this.disabledFffTools = [];
		} else {
			const fffTools = this.defaultTools.filter(isFffGrepTool);
			if (!fffTools.length) return;
			this.disabledFffTools = fffTools;
			this.defaultTools = this.defaultTools.filter(
				tool => !fffTools.some(fff => fff.name === tool.name),
			);
		}
		this.syncDevices();
		this.onContextChanged();
	}

	/** Append a tool to the router's own set and notify the bridge to propagate it into config/harness/system prompt. */
	private addTool(tool: Tool): void {
		if (this.defaultTools.some(t => t.name === tool.name)) return;
		if (!this.fffgrepEnabled && isFffGrepTool(tool)) {
			this.disabledFffTools = [...this.disabledFffTools, tool];
			return;
		}
		this.defaultTools = [...this.defaultTools, tool];
		if (this.xdevEnabled && isDiscoverableTool(tool)) this.devices.mount(tool);
		this.onToolAdded(tool);
	}

	// ── MCP ──────────────────────────────────────────────────────────────

	isMcpLoaded(): boolean {
		return this.mcpLoaded;
	}

	isMcpLoading(): boolean {
		return !this.disposed && this.mcpLoadPromise !== null && !this.mcpLoaded;
	}

	getMcpServerCount(): number {
		return this.mcpServerCount;
	}

	getMcpToolCount(): number {
		return this.defaultTools.filter(tool => tool.origin?.kind === "mcp").length;
	}

	getMcpErrors(): string[] {
		return this.mcpErrors;
	}

	getMcpSystemContext(): string {
		return this.mcpSystemContext;
	}

	/** Wrap McpServerRegistry as a ToolProvider: its load() resolves servers/tools and
	 * formats connection failures into system-prompt context, so the driver
	 * in loadMcpToolsOnce() only has to apply a ToolProviderResult. */
	private createMcpProvider(): ToolProvider {
		return {
			id: "mcp",
			load: async () => {
				const result = await this.mcpRegistry.load(
					this.cwd,
					this.defaultTools.map(tool => tool.name),
				);
				if (!this.disposed) this.mcpServerCount = result.servers;
				// Tool presence alone doesn't tell the model whether a missing
				// capability was never configured or failed to connect — surface
				// connection failures in the system prompt so it can explain a gap
				// instead of silently working around it or guessing.
				const context = result.errors.length
					? `<mcp-status>\n${result.errors.length} MCP server(s) failed to load:\n${result.errors.map(e => `- ${e}`).join("\n")}\n` +
						"Tools from these servers are unavailable this session.\n</mcp-status>"
					: "";
				return { tools: result.tools, context, errors: result.errors };
			},
		};
	}

	async loadMcpToolsOnce(): Promise<void> {
		if (this.disposed || this.mcpLoaded || process.env.LOGICIAN_MCP === "0")
			return;
		if (!this.mcpLoadPromise) {
			this.mcpLoadPromise = (async () => {
				const result = await this.mcpProvider.load();
				if (this.disposed) return;
				this.mcpErrors = result.errors ?? [];
				this.mcpSystemContext = result.context ?? "";
				if (result.tools.length || this.mcpSystemContext) {
					const existing = new Set(this.defaultTools.map(tool => tool.name));
					const newTools = result.tools.filter(
						tool => !existing.has(tool.name),
					);
					for (const tool of newTools) this.addTool(tool);
					// Tool registration and prompt context are separate projections.
					// Publish context once after the complete batch, including errors
					// returned alongside successfully loaded tools.
					this.onContextChanged();
				}
				this.mcpLoaded = true;
				// Single source of truth for "MCP finished loading," regardless of
				// who triggered it (startup prewarm, a slash command, or the first
				// turn falling back to a lazy load) — the caller doesn't need its
				// own .then() to surface this, and there's no risk of it firing
				// twice for one load since mcpLoadPromise is memoized above.
				this.emit({
					type: "notice",
					level: this.mcpErrors.length ? "warn" : "info",
					label: "MCP",
					text: `Loaded ${this.mcpServerCount} server(s).`,
				});
			})();
		}
		await this.mcpLoadPromise;
	}

	async getMcpSnapshot(): Promise<McpSnapshotResult> {
		return this.mcpRegistry.getSnapshot(this.cwd);
	}

	async setMcpServerEnabled(
		serverName: string,
		enabled: boolean,
	): Promise<McpToggleResult> {
		return this.mcpRegistry.setServerEnabled(serverName, enabled, this.cwd);
	}

	async close(): Promise<void> {
		this.disposed = true;
		this.catalog.reset();
		const results = await Promise.allSettled([
			this.closeMcp(),
			this.hubManager?.close(),
		]);
		const failures = results.filter(result => result.status === "rejected");
		if (failures.length === 1) throw failures[0].reason;
		if (failures.length > 1)
			throw new AggregateError(
				failures.map(result => result.reason),
				"Tool resources failed to close",
			);
	}

	async closeMcp(): Promise<void> {
		await this.mcpRegistry.close();
	}

	// ── Sandbox mode ─────────────────────────────────────────────────────
	// Default profile applied by the sandbox tool when a call omits one.
	// Cycled by the UI (Ctrl+K); "none" is exposed to the user as "off".

	getSandboxMode(): SandboxProfile {
		return this.sandboxMode;
	}

	setSandboxMode(mode: SandboxProfile): void {
		if (!["none", "code", "full"].includes(mode))
			throw new Error("Invalid sandbox profile");
		this.sandboxMode = mode;
		this.emit({
			type: "notice",
			level: "info",
			label: "Sandbox",
			text: `Sandbox command/device profile: ${mode === "none" ? "off (host execution)" : mode}. Ordinary tools use their own execution policies.`,
		});
	}

	cycleSandboxMode(): SandboxProfile {
		const cycle = ToolRouter.SANDBOX_CYCLE;
		const currentIndex = cycle.indexOf(this.getSandboxMode());
		const next = cycle[(currentIndex + 1) % cycle.length];
		this.setSandboxMode(next);
		return next;
	}

	// ── Skills ───────────────────────────────────────────────────────────

	isSkillsInjected(): boolean {
		return this.catalog.skillsReady;
	}

	getSkillsContext(): string | null {
		return this.catalog.context;
	}

	getLoadedSkills(): Skill[] {
		return this.catalog.skills;
	}

	getEnabledPluginRoots(): Array<{ name: string; installPath: string }> {
		return this.catalog.pluginRoots;
	}

	injectSkillsFromPlugins(): Promise<void> {
		if (this.disposed) return Promise.resolve();
		return this.catalog.ensureSkills();
	}
	resetSkillsAndPrompts(): void {
		this.catalog.reset();
	}
	resetInjectedContext(): void {
		this.catalog.reset(false);
	}
	getLoadedPrompts(): Prompt[] {
		return this.catalog.prompts;
	}
	injectPrompts(): Promise<void> {
		if (this.disposed) return Promise.resolve();
		return this.catalog.ensurePrompts();
	}

	// ── Status snapshot (getState()/init()) ─────────────────────────────

	getStatus(): ToolRouterStatus {
		return {
			mcpServerCount: this.mcpServerCount,
			mcpToolCount: this.getMcpToolCount(),
			mcpErrors: this.mcpErrors,
			mcpLoaded: this.mcpLoaded,
			mcpLoading: this.isMcpLoading(),
			skillsInjected: this.catalog.skillsReady,
			skillsVisible: !!this.catalog.context,
			loadedSkills: this.catalog.skills,
			enabledPluginRoots: this.catalog.pluginRoots,
		};
	}
}
