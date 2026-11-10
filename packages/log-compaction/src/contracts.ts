/**
 * Minimal types needed by compaction — structurally compatible with
 * @logician/log-core types without a dependency on log-core itself.
 */

export interface ToolCall {
	id: string;
	name: string;
	arguments: string;
}

// ── Message types ─────────────────────────────────────────────────────────

export type MessageRole = "system" | "user" | "assistant" | "tool";

export interface Message {
	role: MessageRole;
	content: string | null;
	tool_call_id?: string | undefined;
	tool_calls?: ToolCall[] | undefined;
	details?: Record<string, unknown> | undefined;
	name?: string | undefined;
	timestamp?: number | undefined;
	images?: Array<{ data: string; mimeType: string }> | undefined;
}

/** Loose message type compatible with both Message and AgentMessage. Used by compaction. */
export type CompactableMessage = {
	role: string;
	content?: unknown[] | string | null;
	usage?: Record<string, number>;
	entryId?: string;
	toolCallId?: string;
	snapcompact?: Record<string, unknown>;
};

/** Mutation receipt from file operations. */
export interface MutationReceipt {
	kind: "mutation";
	applied: boolean;
	changed: boolean;
	paths: string[];
	filesAffected: number;
	revisions: Array<{
		path: string;
		beforeHash: string;
		afterHash: string;
	}>;
	error?: string;
}

/** Key under CompactionSummaryMessage.snapcompact. */

/** Compaction summary message. */
export interface CompactionSummaryMessage {
	role: "compactionSummary";
	content: string;
	tokensBefore: number;
	timestamp: number;
	readFiles?: string[];
	modifiedFiles?: string[];
	toolCallId?: string;
	snapcompact?: Record<string, unknown>;
}

/** Branch summary message. */
export interface BranchSummaryMessage {
	role: "branchSummary";
	summary: string;
	fromId: string;
	timestamp: number;
}

/** Bash execution log message. */
export interface BashExecutionMessage {
	role: "bashExecution";
	command: string;
	output: string;
	exitCode: number | undefined;
	cancelled: boolean;
	truncated: boolean;
	fullOutputPath?: string;
	timestamp: number;
}

/** Arbitrary custom message. */
export interface CustomMessage {
	role: "custom";
	content: unknown;
}

/** Custom agent message types — extend via declaration merging. */
export interface CustomAgentMessages {
	compactionSummary: CompactionSummaryMessage;
	branchSummary: BranchSummaryMessage;
	bashExecution: BashExecutionMessage;
	custom: CustomMessage;
}

/** Union of standard Message + custom app messages. */
export type AgentMessage =
	| Message
	| CustomAgentMessages[keyof CustomAgentMessages & string];

/** Truncation config used by compaction. */
export interface TruncationConfig {
	toolResultMaxChars?: number | undefined;
	maxLines?: number | undefined;
	grepLineMaxChars?: number | undefined;
	subagentResultMaxChars?: number | undefined;
	microCompactMaxChars?:
		| { tool?: number; assistant?: number; default?: number }
		| undefined;
	compactionSummaryMaxChars?: number | undefined;
}

export const DEFAULT_TRUNCATION: Required<
	Omit<TruncationConfig, "microCompactMaxChars">
> & {
	microCompactMaxChars: Required<
		NonNullable<TruncationConfig["microCompactMaxChars"]>
	>;
} = {
	toolResultMaxChars: 100_000,
	maxLines: 2000,
	grepLineMaxChars: 500,
	subagentResultMaxChars: 16_000,
	microCompactMaxChars: { tool: 4000, assistant: 10_000, default: 14_000 },
	compactionSummaryMaxChars: 2000,
};

/** Thinking level enum values. */
export const THINKING_LEVELS = [
	"off",
	"minimal",
	"low",
	"medium",
	"high",
	"xhigh",
] as const;
export type ThinkingLevel = (typeof THINKING_LEVELS)[number];

/** LLM response from generate. */
export interface LLMResponse {
	content: string | null;
	toolCalls?: ToolCall[];
	stopReason?: "stop" | "length" | "error";
	errorMessage?: string;
	refusal?: string;
	usage?: {
		promptTokens?: number;
		completionTokens?: number;
		totalTokens?: number;
		cachedTokens?: number;
	};
}

/** Minimal LLMBackend interface — includes generate for compaction summaries. */
/** Generate options compatible with log-core's GenerateOptions. */
export interface GenerateOptions {
	tools?: Record<string, unknown>[];
	temperature?: number;
	maxTokens?: number;
	topP?: number;
	topK?: number;
	minP?: number;
	presencePenalty?: number;
	repetitionPenalty?: number;
	signal?: AbortSignal;
	thinkingLevel?: ThinkingLevel;
	callbacks?: Record<string, unknown>;
	headers?: Record<string, string>;
	timeoutMs?: number;
}

export interface LLMBackend {
	generate(
		messages: Record<string, unknown>[],
		options?: GenerateOptions,
	): Promise<LLMResponse>;

	/** Return a backend bound to a different model. */
	withModel(model: string): LLMBackend;
	/** Clone the backend with both model and provider endpoint when supported. */
	withEndpoint?(model: string, baseUrl: string): LLMBackend;

	/** The model this backend currently targets. */
	readonly model: string;

	remote(
		messages: Record<string, unknown>[],
		options?: {
			endpoint?: string;
			model?: string;
			maxTokens?: number;
			timeoutMs?: number;
			signal?: AbortSignal;
		},
	): Promise<RemoteCompactionResult>;
}

export interface RemoteCompactionResult {
	summary: string;
	tokensBefore: number;
	tokensAfter: number;
	preserve?: Record<string, unknown>;
}

/** Simple token estimation — counts chars and applies a rough multiplier. */
export function estimateTokensHeuristic(json: string): number {
	// Rough heuristic: ~4 chars per token for English text
	return Math.ceil(json.length / 4);
}

/** Estimate tokens for a chat payload using JSON serialization. */
export async function estimateChatPayloadTokens(
	messages: CompactableMessage[],
	_tools?: Record<string, unknown>[],
	_encoding?: string,
): Promise<number> {
	return Promise.resolve(estimateTokensHeuristic(JSON.stringify(messages)));
}

/** Generate compaction summary via LLM. Returns null on failure. */
export async function generateCompactionSummary(
	_backend: LLMBackend,
	messages: Message[],
	_systemMessages: Message[],
	options: GenerateOptions,
): Promise<string | null> {
	try {
		const chatMessages = [
			..._systemMessages,
			{
				role: "user" as const,
				content:
					"Summarize the following conversation history concisely. " +
					"Focus on key decisions, actions taken, files modified, " +
					"and any important context that should be retained. " +
					"Be brief but preserve all actionable information.",
			},
			...messages,
		];

		const genOptions: {
			temperature: number;
			maxTokens: number;
			thinkingLevel?: ThinkingLevel;
		} = {
			temperature: options.temperature ?? 0.3,
			maxTokens: Math.min(2048, (options.maxTokens ?? 4096) / 2),
		};
		if (options.thinkingLevel !== undefined)
			genOptions.thinkingLevel = options.thinkingLevel;
		const response = await _backend.generate(
			chatMessages as unknown as Record<string, unknown>[],
			genOptions,
		);

		return response.content?.trim() || null;
	} catch {
		return null;
	}
}
