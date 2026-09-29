/**
 * Shared utilities for Logician.
 *
 * Common async helpers, retry logic, timing functions, and type guards
 * extracted from various packages for reuse.
 */

// ── Async utilities ─────────────────────────────────────────────────────────

/** Sleep for a given number of milliseconds. */
export function sleep(ms: number): Promise<void> {
	return new Promise(resolve => setTimeout(resolve, ms));
}

/** Retry an async function with exponential backoff. */
export async function retry<T>(
	fn: () => Promise<T>,
	{ maxRetries = 3, baseDelay = 1000, maxDelay = 30000 } = {},
): Promise<T> {
	let lastError: unknown;
	for (let attempt = 0; attempt <= maxRetries; attempt++) {
		try {
			return await fn();
		} catch (error) {
			lastError = error;
			if (attempt < maxRetries) {
				const delay = Math.min(
					baseDelay * 2 ** attempt,
					maxDelay,
				);
				await sleep(delay);
			}
		}
	}
	throw lastError;
}

/** Run multiple async functions concurrently, returning all results. */
export async function concurrently<T>(
	fns: Array<() => Promise<T>>,
): Promise<T[]> {
	return Promise.all(fns.map(fn => fn()));
}

// ── Timing utilities ────────────────────────────────────────────────────────

/** Measure the duration of an async operation. */
export async function measure<T>(fn: () => Promise<T>): Promise<{ result: T; duration: number }> {
	const start = performance.now();
	const result = await fn();
	return { result, duration: performance.now() - start };
}

// ── Type guards ─────────────────────────────────────────────────────────────

/** Check if a value is a plain object. */
export function isPlainObject(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Check if a value is a string. */
export function isString(value: unknown): value is string {
	return typeof value === "string";
}

/** Check if a value is a number. */
export function isNumber(value: unknown): value is number {
	return typeof value === "number" && !Number.isNaN(value);
}

/** Check if a value is an error. */
export function isError(value: unknown): value is Error {
	return value instanceof Error;
}

/** Check if a value is a record with string keys. */
export function isRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null;
}
