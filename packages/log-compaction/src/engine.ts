/**
 * Core compaction engine — token budget management, summarization.
 */

import type {
	CompactableMessage,
	CompactionSettings,
	CompactToFitResult,
} from "./types.ts";

/** Default truncation length for summaries. */
export const DEFAULT_TRUNCATION = 2000;

/**
 * Compact messages to fit within a token budget.
 *
 * Removes older messages until the total token count fits within the budget.
 */
export async function compactToFit(
	messages: CompactableMessage[],
	settings: CompactionSettings,
): Promise<CompactToFitResult> {
	const totalTokens = messages.reduce(
		(acc, msg) => acc + (msg.usage?.completionTokens || 0),
		0,
	);

	if (totalTokens <= settings.maxContextSize) {
		return {
			messagesRemoved: 0,
			summary: "No compaction needed — within budget",
			tokensBefore: totalTokens,
			tokensAfter: totalTokens,
			success: true,
		};
	}

	// Remove oldest messages first (turn-boundary aware)
	const removed: CompactableMessage[] = [];
	while (totalTokens > settings.maxContextSize && messages.length > 0) {
		const removedMsg = messages.shift();
		if (removedMsg) {
			removed.push(removedMsg);
		}
	}

	const remainingTokens = messages.reduce(
		(acc, msg) => acc + (msg.usage?.completionTokens || 0),
		0,
	);

	return {
		messagesRemoved: removed.length,
		summary: `CompactToFit: removed ${removed.length} messages (${totalTokens} → ${remainingTokens} tokens)`,
		tokensBefore: totalTokens,
		tokensAfter: remainingTokens,
		success: remainingTokens <= settings.maxContextSize,
	};
}

/**
 * Micro-compact a small batch of messages.
 *
 * Used for compacting individual turns or small message batches.
 */
export function microCompactCompactableMessages(
	messages: CompactableMessage[],
): CompactableMessage[] {
	// Remove tool calls from compactable messages to reduce size
	return messages.map(msg => ({
		...msg,
		content: Array.isArray(msg.content)
			? msg.content.filter(
					c =>
						typeof c !== "object" ||
						(c as Record<string, unknown>)?.type !== "tool_call",
				)
			: msg.content,
	}));
}

/**
 * Prune historical tool outputs from messages.
 *
 * Removes tool result content that is no longer needed for context.
 */
export function pruneHistoricalToolOutputs(
	messages: CompactableMessage[],
): CompactableMessage[] {
	return messages.map(msg => {
		if (msg.role === "tool" && typeof msg.content === "string") {
			// Truncate long tool outputs
			if (msg.content.length > 2000) {
				return {
					...msg,
					content: msg.content.slice(0, 2000) + "\n[...truncated]",
				};
			}
		}
		return msg;
	});
}

/**
 * Shake compaction — remove duplicate or near-duplicate messages.
 *
 * Used as a pre-processing step before full compaction.
 */
export function shakeCompaction(
	messages: CompactableMessage[],
): CompactableMessage[] {
	const seen = new Set<string>();
	const result: CompactableMessage[] = [];

	for (const msg of messages) {
		const key = `${msg.role}:${typeof msg.content === "string" ? msg.content.slice(0, 100) : ""}`;
		if (!seen.has(key)) {
			seen.add(key);
			result.push(msg);
		}
	}

	return result;
}
