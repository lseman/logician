import { createToolResultMessage } from "../../providers/messages.ts";
import { EventDelivery } from "../events/delivery.ts";
import { runCancellableHook } from "../hooks.ts";
import {
	CANCELLED_TOOL_RESULT,
	type PreparedToolPlan,
	type ToolBatchControllerOptions,
	type ToolCallOutcome,
} from "./types.ts";
export async function executePreparedTool(
	plan: PreparedToolPlan,
	options: ToolBatchControllerOptions,
	onDeliveryFailure: (error: unknown) => void,
): Promise<ToolCallOutcome> {
	const { registry, signal, iteration, emit } = options;
	const { prepared, args } = plan;
	let resultText =
		plan.immediateContent ??
		(signal?.aborted ? CANCELLED_TOOL_RESULT : undefined);
	let isError = plan.immediateError || resultText === CANCELLED_TOOL_RESULT;
	let explicitIsError: boolean | undefined = isError ? true : undefined;
	let resultDetails: Record<string, unknown> | undefined;
	let terminate = false;
	let accepting = true;
	let executed = false;
	if (resultText === undefined) {
		const updates = new EventDelivery(emit, onDeliveryFailure);
		let result: Awaited<ReturnType<typeof registry.execute>>;
		try {
			result = await registry.execute(
				prepared.call,
				{
					signal,
					onUpdate: partialResult => {
						if (!accepting) return;
						updates.push({
							type: "tool_execution_update",
							toolCallId: prepared.call.id,
							toolName: prepared.call.name,
							args,
							partialResult,
						});
					},
				},
				args,
			);
		} finally {
			accepting = false;
			await updates.drain();
		}

		resultText = result.content;
		isError = result.isError === true;
		explicitIsError = result.isError;
		resultDetails = result.details;
		terminate = result.terminate === true;
		executed = true;
	}
	accepting = false;
	const context = {
		toolCall: prepared.call,
		args,
		result: resultText,
		isError,
		iteration,
	};
	const after = options.hooks?.afterToolCall
		? await runCancellableHook("after tool call", signal, hookSignal =>
				options.hooks?.afterToolCall?.(context, hookSignal),
			)
		: undefined;
	if (after?.content !== undefined) resultText = after.content;
	if (after?.isError !== undefined) {
		isError = after.isError;
		explicitIsError = after.isError;
	}
	await emit({
		type: "tool_call_end",
		toolName: prepared.call.name,
		toolCallId: prepared.call.id,
		result: resultText,
		isError,
	});
	await emit({
		type: "tool_execution_end",
		toolCallId: prepared.call.id,
		toolName: prepared.call.name,
		result: resultText,
		isError,
	});
	return {
		message: createToolResultMessage(
			prepared.call.id,
			prepared.call.name,
			resultText,
			explicitIsError,
			resultDetails,
		),
		terminate: after?.terminate ?? terminate,
		executed,
		toolCallId: prepared.call.id,
	};
}
