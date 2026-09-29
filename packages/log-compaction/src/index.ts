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
} from "./types.ts";
export {
	compactToFit,
	microCompactCompactableMessages,
	pruneHistoricalToolOutputs,
	shakeCompaction,
} from "./engine.ts";
export { resolveAgentSettings } from "./settings.ts";
