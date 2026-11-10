// ── sandbox tool ────────────────────────────────────────────────────────────────
// Execute commands inside a Bubblewrap-isolated sandbox (Linux only).
// Fails closed when isolation is requested but Bubblewrap is unavailable.

import { spawn } from "node:child_process";
import {
	constants,
	access as fsAccess,
	rm as fsRm,
	mkdtemp,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

import type { Tool, ToolResult } from "@logician/log-core";
import { getShellConfig, getShellEnv } from "../utilities/shell.ts";
import {
	DEFAULT_MAX_BYTES,
	DEFAULT_MAX_LINES,
	type TruncationResult,
} from "../utilities/truncate.ts";

import { detectBwrap } from "./sandbox/detection.ts";

export { detectBwrap } from "./sandbox/detection.ts";

import { type ChildRunOutcome, runChildAndCollect } from "./sandbox/process.ts";

// ── Types ──────────────────────────────────────────────────────────────────────

export interface SandboxDetails {
	bwrapAvailable: boolean;
	bwrapPath: string | null;
	profile: SandboxProfile;
	truncation?: TruncationResult;
	fullOutputPath?: string;
}

export type SandboxProfile = "none" | "code" | "full";

// ── Session default profile ─────────────────────────────────────────────────
// Cycled by the UI (Ctrl+K). Tool arguments cannot weaken this user-controlled
// policy.
let _defaultProfile: SandboxProfile = "code";

export function getDefaultSandboxProfile(): SandboxProfile {
	return _defaultProfile;
}

export function setDefaultSandboxProfile(profile: SandboxProfile): void {
	_defaultProfile = profile;
}

export interface SandboxRunResult {
	content: string;
	exitCode: number | null;
	signal: string | null;
	status: "completed" | "failed" | "timed_out" | "aborted";
	details: SandboxDetails;
}

// ── Bwrap command builder ──────────────────────────────────────────────────────

export function buildBwrapCommand(
	command: string,
	profile: SandboxProfile,
	cwd: string,
	_sandboxTmpdir: string,
): string[] {
	const cmd: string[] = [];

	// Namespace isolation (FULL profile)
	if (profile === "full") {
		cmd.push("--unshare-all");
	} else if (profile === "code") {
		cmd.push("--unshare-net");
	}

	// Session + no new privileges
	cmd.push("--new-session", "--die-with-parent");

	// Root filesystem — read-only bind of host
	cmd.push("--ro-bind", "/", "/");

	// Writable tmpfs
	cmd.push("--tmpfs", "/tmp");
	cmd.push("--tmpfs", "/var/tmp");

	// Minimal /dev (tmpfs-based, no host devices)
	cmd.push("--dev", "/dev");

	// Proc filesystem
	cmd.push("--proc", "/proc");

	// Synthetic home. Mount it at a dedicated path so workspaces living below
	// /home remain visible through the read-only root bind.
	cmd.push("--dir", "/tmp/logician-home");
	cmd.push("--bind", path.join(_sandboxTmpdir, "home"), "/tmp/logician-home");
	cmd.push("--setenv", "HOME", "/tmp/logician-home");

	// Keep workspaces under /tmp visible after mounting private temporary files.
	cmd.push("--ro-bind", cwd, cwd);
	cmd.push("--chdir", cwd);

	// Unmount IPC
	cmd.push("--unshare-ipc");

	// Execute
	cmd.push("--");
	cmd.push("bash", "-c", command);

	return cmd;
}

// ── Execution ──────────────────────────────────────────────────────────────────

async function executeSandboxed(
	command: string,
	profile: SandboxProfile,
	cwd: string,
	timeout: number | undefined,
	ctx: Parameters<Tool["execute"]>[1],
): Promise<SandboxRunResult> {
	ctx.signal?.throwIfAborted();
	const bwrap = await detectBwrap(undefined, ctx.signal);
	if (profile === "none") {
		const outcome = await executeFallback(command, cwd, timeout, ctx);
		return {
			content: outcome.content,
			exitCode: outcome.exitCode,
			signal: outcome.signal,
			status: outcome.status,
			details: {
				bwrapAvailable: bwrap.available,
				bwrapPath: bwrap.path,
				profile,
				...(outcome.truncation ? { truncation: outcome.truncation } : {}),
				...(outcome.fullOutputPath
					? { fullOutputPath: outcome.fullOutputPath }
					: {}),
			},
		};
	}

	if (!bwrap.available || !bwrap.path) {
		return {
			content:
				"Sandbox isolation is unavailable. Install Bubblewrap on Linux or explicitly select the user-controlled 'none' profile to run on the host.",
			exitCode: null,
			signal: null,
			status: "failed",
			details: {
				bwrapAvailable: false,
				bwrapPath: bwrap.path,
				profile,
			},
		};
	}
	const bwrapPath = bwrap.path;

	const sandboxTmpdir = await mkdtemp(path.join(tmpdir(), "logician-sandbox-"));
	try {
		// Create sandbox directory structure
		const { mkdir } = await import("node:fs/promises");
		await mkdir(path.join(sandboxTmpdir, "home"), { recursive: true });

		const bwrapArgs = buildBwrapCommand(command, profile, cwd, sandboxTmpdir);

		ctx.signal?.throwIfAborted();
		const child = spawn(bwrapPath, bwrapArgs, {
			detached: true,
			cwd,
			stdio: ["ignore", "pipe", "pipe"],
			env: sandboxEnvironment(cwd),
		});
		const outcome = await runChildAndCollect(
			child,
			ctx,
			timeout,
			"logician-sandbox",
			"Sandbox error",
		);
		return {
			content: outcome.content,
			exitCode: outcome.exitCode,
			signal: outcome.signal,
			status: outcome.status,
			details: {
				bwrapAvailable: true,
				bwrapPath: bwrap.path,
				profile,
				...(outcome.truncation ? { truncation: outcome.truncation } : {}),
				...(outcome.fullOutputPath
					? { fullOutputPath: outcome.fullOutputPath }
					: {}),
			},
		};
	} finally {
		// Cleanup sandbox directory
		try {
			await fsRm(sandboxTmpdir, { recursive: true, force: true });
		} catch {
			// Cleanup best-effort
		}
	}
}

async function executeFallback(
	command: string,
	cwd: string,
	timeout: number | undefined,
	ctx: Parameters<Tool["execute"]>[1],
): Promise<ChildRunOutcome> {
	const { shell, args: shellArgs } = getShellConfig();
	const child = spawn(shell, [...shellArgs, command], {
		cwd,
		stdio: ["ignore", "pipe", "pipe"],
		env: getShellEnv(cwd),
		detached: process.platform !== "win32",
	});
	return runChildAndCollect(
		child,
		ctx,
		timeout,
		"logician-sandbox-fallback",
		"Sandbox fallback error",
	);
}

// ── Schema ─────────────────────────────────────────────────────────────────────

const sandboxSchema = {
	type: "object",
	properties: {
		command: {
			type: "string",
			description: "Shell command to execute inside the sandbox",
		},
		timeout: {
			type: "number",
			description: "Timeout in seconds (default: 60)",
		},
	},
	required: ["command"],
} as const;

type SandboxArgs = {
	command: string;
	timeout?: number;
};

// ── Tool ───────────────────────────────────────────────────────────────────────

/** Session-owned policy accessor; model arguments cannot override it. */
export function createSandboxTool(
	getProfile: () => SandboxProfile = getDefaultSandboxProfile,
): Tool {
	return {
		name: "sandbox",
		executionMode: "sequential",
		label: "Sandbox",
		description:
			"Execute a command under the session's user-controlled sandbox policy. Isolation fails closed when Bubblewrap is unavailable. " +
			"Profiles: none (no isolation), code (read-only host fs, writable /tmp, no network), full (code + namespaces). " +
			`Output truncated to ${DEFAULT_MAX_LINES} lines or ${DEFAULT_MAX_BYTES / 1024}KB.`,
		promptSnippet:
			"Execute shell commands in a Bubblewrap-isolated sandbox with configurable isolation profiles",
		parameters: sandboxSchema,
		prepareArguments: (raw: unknown): Record<string, unknown> => {
			if (typeof raw === "string") return { command: raw };
			if (!raw || typeof raw !== "object") return {};
			const args = raw as Record<string, unknown>;
			if (args.command === undefined && args.cmd !== undefined) {
				return { ...args, command: args.cmd };
			}
			return args;
		},
		resolveTimeoutMs: (args: Record<string, unknown>) => {
			const timeout = Number((args as SandboxArgs).timeout) || 0;
			return timeout > 0 ? timeout * 1000 + 30_000 : undefined;
		},
		execute: async (
			args: Record<string, unknown>,
			ctx: Parameters<Tool["execute"]>[1],
		): Promise<string | ToolResult> => {
			const cmd = args.command;
			if (!cmd || typeof cmd !== "string") {
				return { content: "Error: command is required.", isError: true };
			}

			const profile = getProfile();
			const timeout = args.timeout === undefined ? 60 : Number(args.timeout);
			if (!Number.isFinite(timeout) || timeout <= 0)
				return {
					content: "Error: timeout must be a positive finite number.",
					isError: true,
				};
			ctx.signal?.throwIfAborted();
			const cwd = ctx.cwd || process.cwd();

			// Validate cwd exists
			try {
				await fsAccess(cwd, constants.F_OK);
			} catch {
				return {
					content: `Error: Working directory does not exist: ${cwd}`,
					isError: true,
				};
			}

			const result = await executeSandboxed(cmd, profile, cwd, timeout, ctx);

			// Append status info
			let content = result.content;
			if (result.status === "timed_out") {
				content += `\n\n[Command timed out after ${(args.timeout as number) ?? 60} seconds]`;
			} else if (result.status === "aborted") {
				content += "\n\n[Command aborted]";
			} else if (
				result.exitCode !== null &&
				result.exitCode !== 0 &&
				result.status !== "failed"
			) {
				content += `\n\n[Command exited with code ${result.exitCode}]`;
			}

			return {
				content,
				isError: result.status !== "completed",
				details: {
					...result.details,
					exitCode: result.exitCode,
					signal: result.signal,
					status: result.status,
				},
			};
		},
	};
}

export const sandbox = createSandboxTool();

function sandboxEnvironment(cwd: string): NodeJS.ProcessEnv {
	const source = getShellEnv(cwd);
	return Object.fromEntries(
		["PATH", "LANG", "LC_ALL", "TERM", "TZ", "TMPDIR"].flatMap(key =>
			source[key] === undefined ? [] : [[key, source[key]]],
		),
	);
}
