import type { OutputGuard } from "@logician/log-core/guards-output-guard";
import type { HarnessInterventionController } from "@logician/log-core/policy-intervention-controller";
import type { AgentRunController } from "@logician/log-core/policy-run-controller";
import type { LLMBackend } from "@logician/log-core/provider-backend";
import type { AcceptanceConfig } from "@logician/log-core/types-acceptance";
import type { AgentConfig } from "@logician/log-core/types-config";
import type { Message } from "@logician/log-core/types-messages";

/** Configuration understood by the agent execution mechanism. */
type AgentLoopOptions = Pick<
	AgentConfig,
	| "acceptance"
	| "allowAllPaths"
	| "allowedPaths"
	| "cacheSize"
	| "cacheTtlMs"
	| "contextWindowTokens"
	| "convertToLlm"
	| "cwd"
	| "executionProfile"
	| "hookSessionId"
	| "hooks"
	| "inferenceMode"
	| "maxIterations"
	| "maxRetries"
	| "maxTokens"
	| "maxTotalTokens"
	| "model"
	| "models"
	| "onPermissionRequest"
	| "onQuestionRequest"
	| "permissions"
	| "runBudget"
	| "streamOptions"
	| "stopPolicies"
	| "systemPrompt"
	| "taskLedger"
	| "temperature"
	| "thinkingLevel"
	| "toolExecution"
	| "tools"
	| "truncation"
	| "turnTimeoutMs"
	| "verifiedStopEnabled"
>;

export interface AgentLoopConfig extends AgentLoopOptions {
	backend: LLMBackend;
	signal?: AbortSignal;
	onContextCompacted?: (messages: Message[]) => void;
	refreshNextTurnConfig?: () =>
		| Partial<AgentLoopConfig>
		| Promise<Partial<AgentLoopConfig>>;
	outputGuard?: OutputGuard | null;
	getAcceptanceConfig?: () => AcceptanceConfig | undefined;
	interventionController?: HarnessInterventionController;
	runController?: AgentRunController;
	durableBudgetState?: {
		providerCalls: number;
		toolCalls: number;
		tokens: number;
		startedAt?: number | undefined;
	};
	onBudgetConsumed?: (
		resource: "provider_call" | "tool_call" | "token",
		amount: number,
	) => void;
}
