// ── todo tool — phased task tracking ──────────────────────────────────────────
// Operations: init, start, done, rm, drop, block, unblock, append, view
// Phases group tasks; completion transitions track what changed per update.
//
// Adapted from oh-my-pi's TodoTool: phased snapshots, completion transitions,
// session persistence, markdown round-trip, and robust error handling.

import type { Tool } from "@logician/log-core";
import type { Task, TaskPhase } from "./state.ts";
import { getTasks, mutateTasks } from "./state.ts";

export type { TaskPhase } from "./state.ts";
export { getTasks, onTodosChanged } from "./state.ts";

// ── Types ─────────────────────────────────────────────────────────────────────

export type TodoOp =
	| "init"
	| "start"
	| "done"
	| "rm"
	| "drop"
	| "block"
	| "unblock"
	| "append"
	| "view";

/** Minimum overlap (after normalization) required for a substring match. */
const TODO_DESCRIPTION_MIN_OVERLAP = 6;

/** One-based ASCII roman numeral for display (I, II, III, IV, …). */
function phaseRomanNumeral(oneBasedIndex: number): string {
	const numerals = [
		"",
		"I",
		"II",
		"III",
		"IV",
		"V",
		"VI",
		"VII",
		"VIII",
		"IX",
		"X",
	];
	if (oneBasedIndex > 0 && oneBasedIndex <= 10) return numerals[oneBasedIndex];
	const tens = Math.floor((oneBasedIndex - 1) / 10);
	const ones = (oneBasedIndex - 1) % 10;
	const tensStr = tens > 0 ? "X".repeat(tens) : "";
	const onesStr = ones > 0 ? numerals[ones + 1] : "";
	return `${tensStr}${onesStr}`;
}

/** Format phase display name with roman numeral. */
function formatPhaseDisplayName(name: string, oneBasedIndex: number): string {
	return `${phaseRomanNumeral(oneBasedIndex)}. ${name}`;
}

/** Format progress for a phase header: `(N done / M total)`. */
function formatPhaseProgress(phase: TaskPhase): string {
	const done = phase.tasks.filter(
		t => t.status === "completed" || t.status === "abandoned",
	).length;
	return `(${done}/${phase.tasks.length})`;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

const ANSI_CSI_SEQUENCE = new RegExp(
	`${String.fromCharCode(27)}\\[[0-?]*[ -/]*[@-~]`,
	"g",
);

function stripNewlines(s: string): string {
	return s
		.replace(ANSI_CSI_SEQUENCE, "")
		.replace(/[\p{Cc}\p{Cf}]/gu, " ")
		.replace(/\s+/g, " ")
		.trim();
}

function normalizeForTodoMatch(value: string): string {
	return value.toLowerCase().replace(/[^a-z0-9]/g, "");
}

/**
 * Report whether `content` likely names the same work as any entry in
 * `descriptions`. Uses normalized substring matching to avoid false
 * collisions on common words.
 */
export function todoMatchesAnyDescription(
	content: string,
	descriptions: readonly string[],
): boolean {
	const normalized = normalizeForTodoMatch(content);
	if (normalized.length < TODO_DESCRIPTION_MIN_OVERLAP) return false;
	for (const desc of descriptions) {
		if (normalizeForTodoMatch(desc).includes(normalized)) return true;
	}
	return false;
}

function findPhase(phases: TaskPhase[], name: string): TaskPhase | undefined {
	return phases.find(p => p.name === name);
}

function findTaskByContent(
	phases: TaskPhase[],
	content: string,
): { phase: TaskPhase; task: Task } | undefined {
	for (const phase of phases) {
		const task = phase.tasks.find(t => t.content === content);
		if (task) return { phase, task };
	}
	return undefined;
}

// ── Operations ────────────────────────────────────────────────────────────────

function opInit(entry: Record<string, unknown>, errors: string[]): TaskPhase[] {
	const items = entry.items as
		| Array<string | { phase: string; items: string[] }>
		| undefined;
	if (!items || !Array.isArray(items)) {
		errors.push("init requires 'items' array.");
		return [];
	}

	const newPhases: TaskPhase[] = [];
	const phaseNames = new Set<string>();

	for (const item of items) {
		if (typeof item === "string") {
			const name = stripNewlines(item);
			if (!name) continue;
			if (phaseNames.has(name)) {
				errors.push(`Duplicate phase '${name}'.`);
				continue;
			}
			phaseNames.add(name);
			newPhases.push({ name, tasks: [] });
		} else if (typeof item === "object" && item && "phase" in item) {
			const name = stripNewlines(String(item.phase));
			if (!name) continue;
			if (phaseNames.has(name)) {
				errors.push(`Duplicate phase '${name}'.`);
				continue;
			}
			phaseNames.add(name);
			const taskNames = Array.isArray(item.items) ? item.items : [];
			const tasks: Task[] = [];
			for (const t of taskNames) {
				const content = stripNewlines(String(t));
				if (!content) continue;
				tasks.push({ content, status: "pending" });
			}
			newPhases.push({ name, tasks });
		}
	}

	if (errors.length > 0) return [];
	return newPhases;
}

// ── Batch apply logic ─────────────────────────────────────────────────────────

function resolveTaskOrError(
	phases: TaskPhase[],
	content: string,
	errors: string[],
): { task: Task; phase: TaskPhase } | undefined {
	const result = findTaskByContent(phases, content);
	if (!result) errors.push(`task '${content}' not found.`);
	return result;
}

function resolvePhaseOrError(
	phases: TaskPhase[],
	name: string,
	errors: string[],
): TaskPhase | undefined {
	const phase = findPhase(phases, name);
	if (!phase) errors.push(`phase '${name}' not found.`);
	return phase;
}

function applyParams(
	phases: TaskPhase[],
	entry: Record<string, unknown>,
	errors: string[],
): TaskPhase[] {
	const op = entry.op as TodoOp;
	const phaseName = stripNewlines(String(entry.phase || ""));
	const taskContent = stripNewlines(String(entry.task || ""));
	const blocker = stripNewlines(String(entry.blocker || ""));

	switch (op) {
		case "start": {
			if (!phaseName || !taskContent) {
				errors.push("both 'phase' and 'task' are required.");
				return phases;
			}
			const result = resolveTaskOrError(phases, taskContent, errors);
			if (!result) return phases;
			if (result.task.status === "in_progress") {
				errors.push("Task already in progress.");
				return phases;
			}
			if (result.task.status === "completed") {
				errors.push("Task already completed.");
				return phases;
			}
			result.task.status = "in_progress";
			return phases;
		}

		case "done": {
			if (!taskContent) {
				errors.push("'task' is required.");
				return phases;
			}
			const result = resolveTaskOrError(phases, taskContent, errors);
			if (!result) return phases;
			result.task.status = "completed";
			return phases;
		}

		case "rm": {
			if (!phaseName || !taskContent) {
				errors.push("both 'phase' and 'task' are required.");
				return phases;
			}
			const target = resolvePhaseOrError(phases, phaseName, errors);
			if (!target) return phases;
			const idx = target.tasks.findIndex(t => t.content === taskContent);
			if (idx === -1) {
				errors.push(`task '${taskContent}' not in phase '${phaseName}'.`);
				return phases;
			}
			target.tasks.splice(idx, 1);
			return phases;
		}

		case "drop": {
			if (!phaseName) {
				errors.push("'phase' is required.");
				return phases;
			}
			const idx = phases.findIndex(p => p.name === phaseName);
			if (idx === -1) {
				errors.push(`phase '${phaseName}' not found.`);
				return phases;
			}
			phases.splice(idx, 1);
			return phases;
		}

		case "block": {
			if (!phaseName || !taskContent || !blocker) {
				errors.push("'blocker' is required.");
				return phases;
			}
			const result = resolveTaskOrError(phases, taskContent, errors);
			if (!result) return phases;
			result.task.blocker = blocker;
			result.task.status = "pending";
			return phases;
		}

		case "unblock": {
			if (!taskContent) {
				errors.push("'task' is required.");
				return phases;
			}
			const result = resolveTaskOrError(phases, taskContent, errors);
			if (!result) return phases;
			result.task.blocker = undefined;
			return phases;
		}

		case "append": {
			if (!phaseName || !entry.tasks || !Array.isArray(entry.tasks)) {
				errors.push("'phase' and 'tasks' are required.");
				return phases;
			}
			const taskList = entry.tasks as string[];
			const existingPhase = findPhase(phases, phaseName);
			if (!existingPhase) {
				const newTasks: Task[] = [];
				for (const content of taskList) {
					const cleaned = stripNewlines(String(content));
					if (cleaned) newTasks.push({ content: cleaned, status: "pending" });
				}
				phases.push({ name: phaseName, tasks: newTasks });
				return phases;
			}
			for (const content of taskList) {
				const cleaned = stripNewlines(String(content));
				if (!cleaned) continue;
				if (!existingPhase.tasks.find(ex => ex.content === cleaned)) {
					existingPhase.tasks.push({ content: cleaned, status: "pending" });
				}
			}
			return phases;
		}

		case "init": {
			const newPhases = opInit(entry, errors);
			if (errors.length > 0) return phases;
			return newPhases;
		}

		default:
			errors.push(`unknown op '${op}'.`);
			return phases;
	}
}

// ── Summary formatting ────────────────────────────────────────────────────────

function formatSummary(phases: TaskPhase[], errors: string[]): string {
	if (errors.length > 0) return errors.join("\n");

	if (phases.length === 0) return "No tasks.";

	const lines: string[] = [];
	for (let i = 0; i < phases.length; i++) {
		const phase = phases[i];
		const done = phase.tasks.filter(
			t => t.status === "completed" || t.status === "abandoned",
		).length;
		const active = phase.tasks.filter(t => t.status === "in_progress").length;
		lines.push(
			`${formatPhaseDisplayName(phase.name, i + 1)} ${formatPhaseProgress(phase)} (${done} done, ${active} active)`,
		);
	}
	return lines.join("\n");
}

// ── Markdown round-trip ───────────────────────────────────────────────────────

/** Build the markdown checklist representation of the todo phases. */
export function phasesToMarkdown(phases: TaskPhase[]): string {
	if (phases.length === 0) return "";
	const lines: string[] = [];
	for (const phase of phases) {
		lines.push(`# ${phase.name}`);
		for (const task of phase.tasks) {
			const check = task.status === "completed" ? "[x]" : "[ ]";
			lines.push(
				`- ${check} ${task.content}${task.blocker ? ` (blocked: ${task.blocker})` : ""}`,
			);
		}
		lines.push("");
	}
	return lines.join("\n");
}

/** Parse a markdown checklist back into todo phases. */
export function markdownToPhases(md: string): {
	phases: TaskPhase[];
	errors: string[];
} {
	const phases: TaskPhase[] = [];
	const errors: string[] = [];
	const lines = md.split("\n");
	let currentPhase: TaskPhase | null = null;

	for (const rawLine of lines) {
		const line = rawLine.trim();

		if (line.startsWith("# ")) {
			const name = line.slice(2).trim();
			if (currentPhase) phases.push(currentPhase);
			currentPhase = { name, tasks: [] };
			continue;
		}

		if (!currentPhase) continue;

		const match = line.match(/^- \[([ xX])\] (.+)$/);
		if (match) {
			const done = match[1].toLowerCase() === "x";
			let content = match[2].trim();
			let blocker: string | undefined;

			const blockerMatch = content.match(/^(.+)\s*\(blocked: (.+)\)$/);
			if (blockerMatch) {
				content = blockerMatch[1].trim();
				blocker = blockerMatch[2];
			}

			currentPhase.tasks.push({
				content,
				status: done ? "completed" : "pending",
				...(blocker ? { blocker } : {}),
			});
		}
	}

	if (currentPhase) phases.push(currentPhase);
	return { phases, errors };
}

// ── View operation ────────────────────────────────────────────────────────────

function opView(): string {
	const phases = getTasks();
	if (phases.length === 0) return "No tasks.";

	const lines: string[] = [];
	for (let i = 0; i < phases.length; i++) {
		const phase = phases[i];
		const done = phase.tasks.filter(
			t => t.status === "completed" || t.status === "abandoned",
		).length;
		const active = phase.tasks.filter(t => t.status === "in_progress").length;
		lines.push(
			`${formatPhaseDisplayName(phase.name, i + 1)} ${formatPhaseProgress(phase)} (${done} done, ${active} active)`,
		);
		for (const t of phase.tasks) {
			const mark: Record<string, string> = {
				pending: "○",
				in_progress: "→",
				completed: "✓",
				abandoned: "✕",
				blocked: "◉",
			};
			const dep = t.blocker ? ` [blocked by: ${t.blocker}]` : "";
			const det = t.details ? ` [${t.details}]` : "";
			lines.push(`  ${mark[t.status] ?? "?"} ${t.content}${dep}${det}`);
		}
		lines.push("");
	}
	return lines.join("\n");
}

// ── Tool definition ──────────────────────────────────────────────────────────

/** Read-only task state supplied by an optional capability package. */
interface TaskLedger {
	snapshot(): readonly { id: number; subject: string; status: string }[];
}

export const todo_tool: Tool = {
	readOnly: false,
	executionMode: "sequential",
	name: "todo",
	label: "Todo",
	hookAliases: ["Todo"],
	description:
		"Manage a phased task list for tracking multi-step progress. " +
		"Operations: init (create phases with tasks), start (mark in_progress), done (mark completed), " +
		"rm (remove task), drop (remove phase), block/unblock (set/clear blocker), append (add tasks to phase), view (list all). " +
		"Init takes { phase: string, items: string[] } entries or just phase name strings. " +
		"Use phases to organize work (e.g., 'Foundation', 'Implementation', 'Verification'). " +
		"Use details field for task context and note for supplementary notes.",
	promptSnippet: "Manage phased task list with status tracking",
	promptGuidelines: [
		"Use todo to track multi-step progress; mark in_progress before work, completed immediately when done",
	],
	parameters: {
		type: "object",
		properties: {
			op: {
				type: "string",
				enum: [
					"init",
					"start",
					"done",
					"rm",
					"drop",
					"block",
					"unblock",
					"append",
					"view",
				],
				description: "Operation to apply",
			},
			phase: {
				type: "string",
				description:
					"Phase name (required for start/done/rm/block/unblock/append)",
			},
			task: {
				type: "string",
				description: "Task content (required for start/done/rm/block/unblock)",
			},
			blocker: {
				type: "string",
				description: "Blocker description (required for block)",
			},
			details: {
				type: "string",
				description: "Extra context about the task",
			},
			note: {
				type: "string",
				description: "A note to append to the task",
			},
			tasks: {
				type: "array",
				items: { type: "string" },
				description: "Task content strings (for append or init items)",
			},
			items: {
				type: "array",
				description: "Init items: phase names or { phase, items } objects",
			},
		},
		required: ["op"],
	},
	prepareArguments: (raw): Record<string, unknown> => {
		if (typeof raw === "string") {
			try {
				return JSON.parse(raw);
			} catch {
				return {};
			}
		}
		if (!raw || typeof raw !== "object") return {};
		return raw as Record<string, unknown>;
	},
	execute: async (args): Promise<string> => {
		const entry = (raw => {
			if (typeof raw === "string") {
				try {
					return JSON.parse(raw);
				} catch {
					return {};
				}
			}
			if (!raw || typeof raw !== "object") return {};
			return raw as Record<string, unknown>;
		})(args) as Record<string, unknown>;
		const op = (entry.op as TodoOp) || (entry.action as TodoOp);

		if (!op)
			return "Error: 'op' is required. Use: init, start, done, rm, drop, block, unblock, append, view.";

		if (op === "view") return opView();

		const previousPhases = getTasks();
		const errors: string[] = [];
		const updated = resolveTodoParams(entry, previousPhases.length > 0, errors);
		const effective = errors.length > 0 ? previousPhases : updated;

		if (!errors.length && effective !== previousPhases) {
			mutateTasks(ctx => {
				ctx.phases.length = 0;
				for (const p of effective) {
					ctx.phases.push({
						name: p.name,
						tasks: p.tasks.map(t => ({ ...t })),
					});
				}
				return { value: `Updated ${effective.length} phase(s)`, changed: true };
			});
		}

		if (errors.length > 0) return errors.join("\n");
		return formatSummary(effective, errors);
	},
};

function resolveTodoParams(
	entry: Record<string, unknown>,
	hasExistingPhases: boolean,
	errors: string[],
): TaskPhase[] {
	const op = entry.op as TodoOp;
	if (!op) return getTasks();

	if (!hasExistingPhases) {
		if (entry.items && Array.isArray(entry.items)) {
			return applyParams(getTasks(), { ...entry, op: "init" }, errors);
		}
		if (entry.tasks && Array.isArray(entry.tasks) && entry.phase) {
			return applyParams(getTasks(), { ...entry, op: "append" }, errors);
		}
	}

	const phases = getTasks();
	return applyParams(phases, entry, errors);
}

// ── TaskLedger adapter ────────────────────────────────────────────────────────
// Converts phased tasks to the flat TaskLedgerEntry format expected by the
// autonomous policy and continuation logic.

const PHASED_TASK_LEDGER: TaskLedger = {
	snapshot: () => {
		const phases = getTasks();
		const entries: Array<{
			id: number;
			subject: string;
			status: string;
		}> = [];
		let idx = 0;
		for (const phase of phases) {
			for (const task of phase.tasks) {
				entries.push({
					id: idx++,
					subject: `${phase.name}: ${task.content}`,
					status: task.status,
				});
			}
		}
		return entries;
	},
};

export { PHASED_TASK_LEDGER as taskLedger };
