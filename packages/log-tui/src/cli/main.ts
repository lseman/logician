import { activateProjectVirtualEnv } from "@logician/log-runtime/shell";

/** Load only the selected command; environment setup belongs to the entry point. */
export async function main(
	args = process.argv.slice(2),
	cwd = process.cwd(),
): Promise<void> {
	activateProjectVirtualEnv(cwd);
	if (args[0] === "exec") {
		const { runExec } = await import("./commands/exec.ts");
		await runExec(args, cwd);
		return;
	}
	if (args[0] === "doctor" || args.includes("--doctor")) {
		const { runDoctor } = await import("./commands/doctor.ts");
		await runDoctor(args, cwd);
		return;
	}
	let resumeSessionId: string | undefined;
	const sessionIndex = args.indexOf("--session");
	if (sessionIndex >= 0 && sessionIndex + 1 < args.length)
		resumeSessionId = args[sessionIndex + 1];
	const { runInteractive } = await import("./commands/interactive.ts");
	await runInteractive(cwd, resumeSessionId);
}
