import {
	compactToFit,
	estimateCompactionTokens,
} from "@logician/log-compaction/engine";
import type { CompactableMessage, Message } from "../../contracts/messages.ts";
import type { AgentLoopConfig } from "../config.ts";

/** Hosts can own compaction; direct kernel callers still receive native hooks. */
export async function compactLoopContext(
	config: Pick<AgentLoopConfig, "compactContext" | "hooks" | "signal">,
	messages: CompactableMessage[],
	options: Parameters<typeof compactToFit>[1],
): ReturnType<typeof compactToFit> {
	if (config.compactContext) return config.compactContext(messages, options);
	const tokensBefore = estimateCompactionTokens(messages);
	const before = await config.hooks?.beforeCompact?.(
		{ messages: messages as Message[], tokensBefore, reason: "auto" },
		config.signal,
	);
	if (before?.cancel)
		return {
			messages,
			tokensBefore,
			tokensAfter: tokensBefore,
			changed: false,
		};
	const summary = before?.summary;
	return compactToFit(messages, {
		...options,
		...(summary !== undefined ? { summarize: async () => summary } : {}),
	});
}
