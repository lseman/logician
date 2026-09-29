// ── Shared todo state ─────────────────────────────────────────────────────────
// The todo tool owns mutations; core observes the list to decide whether an
// optional continuation nudge is useful.
//
// Adapted from oh-my-pi's TodoPhase/TodoItem model with:
//   - details/notes fields on tasks for richer metadata
//   - completion transitions tracking (phase + content per update)
//   - session persistence via branch entries

/** Status values for phased todo tasks. */
export type TaskStatus =
	| "pending"
	| "in_progress"
	| "completed"
	| "abandoned"
	| "blocked";

/** A single task in the phased todo list. */
export interface Task {
	content: string;
	status: TaskStatus;
	/** When `status === "blocked"`, a note on what the task is waiting for. */
	blocker?: string;
	/** Extra context about the task (e.g. implementation notes, references). */
	details?: string;
	/** Supplementary notes appended over time. */
	notes?: string[];
}

/** A named phase grouping tasks together. */
export interface TaskPhase {
	name: string;
	tasks: Task[];
}

/** A task that became complete in the latest update. */
export interface TodoCompletionTransition {
	phase: string;
	content: string;
}

let phases: TaskPhase[] = [];
let nextId = 1;
const listeners = new Set<(phases: TaskPhase[]) => void>();

function clonePhases(source: readonly TaskPhase[] = phases): TaskPhase[] {
	return source.map(phase => ({
		name: phase.name,
		tasks: phase.tasks.map(task => ({ ...task })),
	}));
}

export function getTasks(): TaskPhase[] {
	return clonePhases();
}

export function onTodosChanged(cb: (phases: TaskPhase[]) => void): () => void {
	listeners.add(cb);
	return () => listeners.delete(cb);
}

/** All tasks that transitioned to completed between the previous and current snapshot. */
let lastCompletedTransitions: TodoCompletionTransition[] = [];

export function getCompletedTransitions(): readonly TodoCompletionTransition[] {
	return lastCompletedTransitions;
}

export interface TaskMutationContext {
	phases: TaskPhase[];
	allocateId: () => number;
	resetIds: () => void;
}

export interface TaskMutationResult<T> {
	value: T;
	changed: boolean;
}

/**
 * Apply one atomic task-state transaction. Failed/no-op actions discard the
 * draft and allocated ids; successful actions publish one immutable snapshot.
 */
export function mutateTasks<T>(
	mutation: (context: TaskMutationContext) => TaskMutationResult<T>,
): T {
	const draft = clonePhases();
	let draftNextId = nextId;
	const ctx: TaskMutationContext = {
		phases: draft,
		allocateId: () => draftNextId++,
		resetIds: () => {
			draftNextId = 1;
		},
	};
	const result = mutation(ctx);

	if (!result.changed) return result.value;

	// Compute completion transitions: tasks that were not completed before but are now.
	const prevCompleted = new Set<string>();
	const prevPhases = phases;
	for (const phase of prevPhases) {
		for (const task of phase.tasks) {
			if (task.status === "completed") {
				prevCompleted.add(`${phase.name}\u0000${task.content}`);
			}
		}
	}
	const transitions: TodoCompletionTransition[] = [];
	for (const phase of draft) {
		for (const task of phase.tasks) {
			if (
				task.status === "completed" &&
				!prevCompleted.has(`${phase.name}\u0000${task.content}`)
			) {
				transitions.push({ phase: phase.name, content: task.content });
			}
		}
	}
	lastCompletedTransitions = transitions;

	phases = ctx.phases;
	nextId = draftNextId;
	const snapshot = clonePhases();
	for (const listener of listeners) {
		try {
			listener(clonePhases(snapshot));
		} catch (error) {
			console.error("[todo] change listener failed:", error);
		}
	}
	return result.value;
}
