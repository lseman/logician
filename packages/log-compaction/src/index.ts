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
} from "./engine.ts";
export {
	compactToFit,
	microCompactCompactableMessages,
	pruneHistoricalToolOutputs,
	shakeCompaction,
} from "./engine.ts";
export type { CompactionOutcome } from "./orchestration.ts";
export {
	runCompaction,
	shouldAutoCompact,
} from "./orchestration.ts";
export { resetToRunCheckpoint } from "./run-checkpoint.ts";
export type { FrameConfig } from "./snapcompact.ts";
export {
	compact as snapcompactCompact,
	computeFrameTokenOverhead,
} from "./snapcompact.ts";
