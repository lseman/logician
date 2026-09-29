/**
 * Context compaction — token budget management, summarization, serialization.
 *
 * This package handles context compaction logic including token budget
 * tracking, summarization, and serialization of compacted content.
 */

export type {
	CompactionMode,
	CompactionSettings,
	CompactionSummarizer,
	CompactToFitResult,
} from "./types";
export {
	compactToFit,
	microCompactCompactableMessages,
	pruneHistoricalToolOutputs,
	shakeCompaction,
} from "./engine";
export type {
	CompactionOutcome,
} from "./orchestration";
export {
	runCompaction,
	shouldAutoCompact,
} from "./orchestration";
export type {
	CheckpointTask,
} from "./run-checkpoint";
export {
	resetToRunCheckpoint,
} from "./run-checkpoint";
export {
	serializeConversation,
} from "./serialization";
