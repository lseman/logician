/**
 * Core agent loop — turn management, provider interaction, tool execution.
 *
 * NOTE: This package is a work-in-progress. Currently re-exports from log-core.
 * Full extraction of the agent loop into this package is pending.
 */

// Re-export core agent loop types from log-core (temporary)
export type {
	RunAgentLoopContext,
	RunAgentLoopConfig,
	Message,
	Tool,
} from "@logician/log-core";
export type { AgentEvent } from "@logician/log-core";
export {
	runAgentLoop,
	STEERING_INTERRUPT_SUMMARY,
} from "@logician/log-core";
