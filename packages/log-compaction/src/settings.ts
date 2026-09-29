/**
 * Agent settings resolution for compaction.
 */

import type { CompactionSettings } from "./types.ts";

/** Default compaction settings. */
export const DEFAULT_COMPACTION_SETTINGS: CompactionSettings = {
	maxContextSize: 128000,
	mode: "auto",
};

/** Resolve compaction settings with defaults. */
export function resolveAgentSettings(
	custom: Partial<CompactionSettings> | undefined,
): CompactionSettings {
	return {
		...DEFAULT_COMPACTION_SETTINGS,
		...custom,
	};
}
