// Public compaction-method surface. Declarations and resolution depend in
// one direction so importing metadata never initializes the resolver.

export type { CompactionMethod } from "./methods.ts";
export {
	COMPACTION_METHOD_CHOICES,
	DEFAULT_COMPACTION_METHOD_ORDER,
	getCompactionMethodDescription,
	getCompactionMethodLabel,
	isCompactionMethod,
	resolveCompactionMethodOrder,
	STRATEGY_BY_COMPACTION_METHOD,
} from "./methods.ts";

export type { CompactionCapabilities, CompactionSettings } from "./resolver.ts";
// Re-export resolver functions for convenience
export {
	getFallbackChain,
	isMethodAvailable,
	resolveCompactionMethod,
	shouldUseServerCompaction,
} from "./resolver.ts";
