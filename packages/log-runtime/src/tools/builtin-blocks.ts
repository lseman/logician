// ── Built-in Tools Registry ──────────────────────────────────────────────────
// Returns all built-in tools for automatic registration at startup.

import type {
	AgentConfig,
	AgentEvent,
	LLMBackend,
	Tool,
} from "@logician/log-core";
import { ask } from "../features/ask/index.ts";
import { createSubagentConcurrencyLimiter } from "../features/delegation/concurrency-limiter.ts";
import {
	createSpawnAgentsTool,
	createSpawnAgentTool,
	type SpawnAgentDeps,
} from "../features/delegation/definitions.ts";
import { rag_tools } from "../features/rag/index.ts";
import { TaskStore } from "../features/tasks/state.ts";
import { createTodoTool } from "../features/tasks/todo.ts";

interface BuiltinToolsOptions {
	taskStore?: TaskStore | undefined;
	todoEnabled?: boolean;
}

export interface SubagentToolDeps {
	config: () => AgentConfig;
	backend: LLMBackend;
	cwd: string;
	agents: () => import("../features/delegation/agent-catalog.ts").AgentDefinition[];
	emit: (event: AgentEvent) => void;
	/** Max concurrent subagent executions (default: 4). */
	maxParallelAgents?: number;
}

/** Get all built-in tools as an array. */
export function getBuiltInTools(opts: BuiltinToolsOptions = {}): Tool[] {
	const tools: Tool[] = [];
	if (opts.todoEnabled !== false)
		tools.push(createTodoTool(opts.taskStore ?? new TaskStore()));
	tools.push(ask, ...rag_tools);
	return tools;
}

/** Get subagent tools with dependencies. */
export function getBuiltInSubagentTools(deps: SubagentToolDeps): Tool[] {
	const spawnDeps: SpawnAgentDeps = {
		config: deps.config,
		backend: deps.backend,
		cwd: deps.cwd,
		agents: deps.agents,
		emit: deps.emit,
		defaultMaxIterations: deps.config().maxIterations || 30,
		concurrencyLimiter: createSubagentConcurrencyLimiter(
			deps.maxParallelAgents,
		),
	};
	const spawn = createSpawnAgentTool(spawnDeps);
	const spawnMany = createSpawnAgentsTool(spawnDeps);

	return [spawn, spawnMany];
}
