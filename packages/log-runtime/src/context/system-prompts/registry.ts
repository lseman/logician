// ── System prompt module registry ────────────────────────────────────────────────
// Maps module IDs to their content. Auto-generated from system-prompts/*.md at
// build time. Each module is a self-contained concern (conventions, identity,
// engineering, tools, etc.) that can be included or excluded at runtime.
//
// Module IDs are the filename without extension, e.g. "00-conventions" → "conventions".
// The numeric prefix preserves assembly order.

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

export interface PromptModule {
	id: string;
	content: string;
}

/**
 * Load all .md files from the system-prompts directory and return them as a
 * map of module ID → content. Files are sorted by their numeric prefix.
 */
function loadModules(): Record<string, string> {
	const files = readdirSync(__dirname).filter(f => f.endsWith(".md"));
	const map: Record<string, string> = {};
	for (const file of files.sort()) {
		const id = file.replace(/\.md$/, "");
		map[id] = readFileSync(join(__dirname, file), "utf-8");
	}
	return map;
}

export const PROMPT_MODULES = loadModules();

/**
 * Get a single module by ID.
 */
export function getModule(id: string): string | undefined {
	return PROMPT_MODULES[id];
}

/**
 * Get all modules in order.
 */
export function getAllModules(): PromptModule[] {
	return Object.entries(PROMPT_MODULES).map(([id, content]) => ({
		id,
		content,
	}));
}
