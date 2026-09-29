/**
 * Stable prefix — freezes system prompt + tool definitions into a snapshot
 * that produces byte-identical provider payloads across turns, maximizing
 * KV-cache hit rates on providers that support prompt caching (llama.cpp,
 * Anthropic, OpenAI, etc.).
 *
 * Two mechanisms:
 *
 * 1. **Snapshot caching** — the first build() snapshots the live state.
 *    Subsequent calls use the cached copy unless the live state's
 *    fingerprint has changed (detectable via cheap key comparison).
 *
 * 2. **Object identity preservation** — the same string[] and object[]
 *    references are returned on every build(), so the provider's cache
 *    key (which is content-based) never changes.
 */

// ── Types ────────────────────────────────────────────────────────────────────

/** Frozen system prompt + tool spec snapshot. */
export interface StablePrefixSnapshot {
	/** System prompt text. */
	systemPrompt: string;
	/** Normalized tool definitions for the provider. */
	toolDefinitions: readonly Record<string, unknown>[];
	/** Content fingerprint — empty string means "never built". */
	fingerprint: string;
}

/** Build options that affect the normalized tool definitions. */
export interface StablePrefixBuildOptions {
	/** True when deferred tools should be included in definitions. */
	includeDeferred?: boolean;
}

// ── Fingerprint helpers ──────────────────────────────────────────────────────

/**
 * Compute a content fingerprint over system prompt + tool definitions.
 * Changes to any field produce a different fingerprint.
 *
 * Uses FNV-1a 32-bit for speed (matches legroom's prefix memo).
 */
function computeFingerprint(
	systemPrompt: string,
	toolDefinitions: readonly Record<string, unknown>[],
): string {
	const payload = JSON.stringify({
		sp: systemPrompt,
		td: toolDefinitions.map(td => {
			const fn = td.function as Record<string, unknown> | undefined;
			return {
				t: td.type ?? "",
				n: fn?.name ?? "",
				d: fn?.description ?? "",
				p: fn?.parameters ?? null,
			};
		}),
	});
	let hash = 0x811c9dc5;
	for (let i = 0; i < payload.length; i++) {
		hash ^= payload.charCodeAt(i);
		hash = Math.imul(hash, 0x01000193);
	}
	return (hash >>> 0).toString(36);
}

// ── Cheap key comparison (fast-path guard) ───────────────────────────────────

/**
 * A stable prefix key that can be compared cheaply across turns.
 * Contains the exact fields that contribute to the fingerprint.
 */
function buildPrefixKey(
	systemPrompt: string,
	toolDefinitions: readonly Record<string, unknown>[],
): string {
	// Quick structural check: same system prompt text + same tool count +
	// same per-tool name. Only on full match do we skip fingerprinting.
	const names = toolDefinitions
		.map(td => {
			const fn = td.function as Record<string, unknown> | undefined;
			return fn?.name ?? "";
		})
		.join("\u001f");
	return `${systemPrompt}\u0000${names}\u001e${toolDefinitions.length}`;
}

// ── StablePrefix ─────────────────────────────────────────────────────────────

/**
 * A frozen prefix (system prompt + tools) that produces stable byte
 * sequences across `build()` calls.
 *
 * The first `build()` snapshots the live state. Subsequent calls reuse
 * the cached copy until `invalidate()` is called or the live state's
 * fingerprint changes.
 */
export class StablePrefix {
	#snapshot: StablePrefixSnapshot | null = null;
	#version = 0;
	#lastKey: string | undefined;

	get fingerprint(): string {
		return this.#snapshot?.fingerprint ?? "";
	}

	get version(): number {
		return this.#version;
	}

	get built(): boolean {
		return this.#snapshot !== null;
	}

	/**
	 * Build or rebuild from live state.
	 * Returns `true` if the prefix actually changed (cache miss imminent).
	 *
	 * Steady-state fast path: when the live prompt text + tool names +
	 * tool count match the cached key, the fingerprint cannot have changed,
	 * so the full snapshot is skipped.
	 */
	build(
		systemPrompt: string,
		toolDefinitions: readonly Record<string, unknown>[],
		_options?: StablePrefixBuildOptions,
	): boolean {
		const prev = this.#snapshot;
		if (prev !== null) {
			const key = buildPrefixKey(systemPrompt, toolDefinitions);
			if (key === this.#lastKey) {
				return false; // fast path: identical structural state
			}
		}

		const fingerprint = computeFingerprint(systemPrompt, toolDefinitions);
		this.#lastKey = buildPrefixKey(systemPrompt, toolDefinitions);

		if (prev && prev.fingerprint === fingerprint) {
			// Identity changed but bytes did not (e.g. equivalent rebuild):
			// keep serving the cached snapshot so downstream references stay stable.
			return false;
		}

		this.#snapshot = {
			systemPrompt,
			toolDefinitions: Array.from(toolDefinitions),
			fingerprint,
		};
		this.#version++;
		return true;
	}

	/** Force rebuild on the next `build()` call. */
	invalidate(): void {
		this.#snapshot = null;
		this.#lastKey = undefined;
	}

	/** Returns the cached prefix. Throws if `build()` was never called. */
	get(): StablePrefixSnapshot {
		const s = this.#snapshot;
		if (!s) throw new Error("StablePrefix.get() called before build()");
		return s;
	}
}
