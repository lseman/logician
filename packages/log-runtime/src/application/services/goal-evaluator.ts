import type { LLMBackend, Message } from "@logician/log-core";
import {
	GOAL_EVALUATOR_SYSTEM_PROMPT,
	GoalTracker,
} from "../../features/commands/goal-tracker.ts";

/** Bounded canonical evidence, including tool output rather than UI object strings. */
export function goalEvidence(
	messages: readonly Message[],
	maxCharacters = 24_000,
): string {
	const blocks: string[] = [];
	let remaining = maxCharacters;
	for (let index = messages.length - 1; index >= 0 && remaining > 0; index--) {
		const message = messages[index];
		if (!message || message.role === "system") continue;
		const metadata = message.details
			? Object.fromEntries(
					["exitCode", "status", "isError"]
						.filter(key => message.details?.[key] !== undefined)
						.map(key => [key, message.details?.[key]]),
				)
			: undefined;
		const block = JSON.stringify({
			role: message.role,
			name: message.name,
			toolCallId: message.tool_call_id,
			content: message.content,
			calls: message.tool_calls,
			metadata,
		});
		const omitted = "[Earlier content omitted] ";
		const selected =
			block.length <= remaining
				? block
				: remaining <= omitted.length
					? omitted.slice(0, remaining)
					: omitted + block.slice(-(remaining - omitted.length));
		blocks.unshift(selected);
		remaining -= selected.length + 1;
	}
	return blocks.join("\n");
}

export async function evaluateGoalEvidence(
	backend: LLMBackend,
	condition: string,
	evidence: string,
	signal: AbortSignal,
) {
	const response = await backend.generate(
		[
			{ role: "system", content: GOAL_EVALUATOR_SYSTEM_PROMPT },
			{
				role: "user",
				content: JSON.stringify({ objective: condition, evidence }),
			},
		],
		{ signal, timeoutMs: 15_000, temperature: 0, maxTokens: 256 },
	);
	signal.throwIfAborted();
	return GoalTracker.parseEvaluatorResponse(response.content ?? "");
}
