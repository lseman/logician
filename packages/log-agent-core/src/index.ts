/**
 * Core agent loop — turn management, provider interaction, tool execution.
 *
 * This package contains the functional agent loop that drives
 * message generation, tool execution, and context management.
 */

export type {
	RunAgentLoopContext,
	RunAgentLoopConfig,
} from "./agent-harness.ts";
export {
	runAgentLoop,
	STEERING_INTERRUPT_SUMMARY,
	createSteeringInterruptReason,
} from "./agent-harness.ts";
export type { TurnContext } from "./turn-phases.ts";
export {
	INNER_PHASES,
	resolveAcceptance,
	runAcceptanceRepairPhase,
	runPhaseSequence,
	checkRunAbort,
	finishRun,
	finalizeRun,
} from "./turn-phases.ts";
export type { AgentLoopConfig } from "./config.ts";
export type { AgentEventSink, Message, Tool } from "@logician/log-core/types-messages";
