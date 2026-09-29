/**
 * Core types for context compaction.
 */

// ── Compaction modes ────────────────────────────────────────────────────────

/** How compaction decides what to compact. */
export type CompactionMode =
	| "auto"
	| "budget"
	| "manual"
	| "branch"
	| "turn-boundary";

// ── Compaction settings ─────────────────────────────────────────────────────

/** Configuration for context compaction. */
export interface CompactionSettings {
	/** Maximum context window size in tokens. */
	maxContextSize: number;
	/** Mode for triggering compaction. */
	mode: CompactionMode;
	/** Whether to use provider-native compaction when available. */
	useProviderNative?: boolean;
	/** Provider-specific compaction options. */
	remoteOptions?: {
		endpoint?: string;
		model?: string;
		maxTokens?: number;
		timeoutMs?: number;
	};
}

// ── Compaction result ───────────────────────────────────────────────────────

/** Result of a compaction operation. */
export interface CompactToFitResult {
	/** Number of messages removed during compaction. */
	messagesRemoved: number;
	/** Summary text explaining what was compacted. */
	summary: string;
	/** Token count before compaction. */
	tokensBefore: number;
	/** Token count after compaction. */
	tokensAfter: number;
	/** Whether the compaction was successful. */
	success: boolean;
	/** Optional preserve data for re-rendering. */
	preserveData?: Record<string, unknown>;
}

// ── Compaction summarizer ───────────────────────────────────────────────────

/** Function type for summarizing compacted content. */
export type CompactionSummarizer = (
	compactables: CompactableMessage[],
) => Promise<string>;

/** A message that can be compacted. */
export interface CompactableMessage {
	role: string;
	content?: unknown[] | string | null | undefined;
	usage?: Record<string, number>;
	entryId?: string;
	snapcompact?: Record<string, unknown>;
}
