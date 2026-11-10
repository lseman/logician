import { expect, test } from "bun:test";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { ArtifactRegistry } from "../../resources/artifact-manager.ts";
import { prepareBashOutput } from "../../tools/bash/output.ts";
import { bash } from "../../tools/bash.ts";
import { OutputAccumulator } from "../../utilities/truncate.ts";

test("bash returns a failed tool result when asynchronous output preparation rejects", () => {
	const bashPath = path.resolve(import.meta.dirname, "../../tools/bash.ts");
	const capturePath = path.resolve(
		import.meta.dirname,
		"../../utilities/truncate.ts",
	);
	const child = spawnSync(
		process.execPath,
		[
			"-e",
			`import { bash } from ${JSON.stringify(bashPath)};
import { OutputAccumulator } from ${JSON.stringify(capturePath)};
OutputAccumulator.prototype.closeTempFile = async function () {
 throw new Error('fixture capture failure');
};
const result = await bash.execute({ command: 'printf captured' }, { cwd: process.cwd() });
console.log(JSON.stringify(result));`,
		],
		{ encoding: "utf8", timeout: 3000 },
	);
	expect(child.error).toBeUndefined();
	expect(child.status).toBe(0);
	const result = JSON.parse(child.stdout.trim());
	expect(result.isError).toBe(true);
	expect(result.details.status).toBe("failed");
	expect(result.details.exitCode).toBe(0);
	expect(result.content).toContain("fixture capture failure");
});

test("failed artifact retention preserves truncated output and its full capture", async () => {
	const root = mkdtempSync(
		path.join(tmpdir(), "logician-bash-artifact-failure-"),
	);
	const output = new OutputAccumulator({ maxLines: 2 });
	let capture: string | undefined;
	let commandCapture: string | undefined;
	ArtifactRegistry.resetForTests();
	ArtifactRegistry.instance().init({ cwd: root, sessionId: "test" });
	// A real filesystem error when the artifact manager tries to create its directory.
	writeFileSync(path.join(root, ".logician"), "not a directory");
	try {
		output.append(Buffer.from("first\nsecond\nlast\n"));
		output.finish();
		capture = output.snapshot().fullOutputPath;
		if (!capture) throw new Error("Expected a persisted capture");
		const result = await prepareBashOutput(output, "printf fixture", 7, null);
		expect(result.text).toContain("last");
		expect(result.text).toContain("Command exited with code 7");
		expect(result.text).toContain(`Full output: ${capture}`);
		expect(result.text).not.toContain("local://");
		expect(result.details?.artifactId).toBeUndefined();
		expect(result.details?.fullOutputPath).toBe(capture);
		expect(readFileSync(capture, "utf8")).toBe("first\nsecond\nlast\n");
		const command = await bash.execute(
			{ command: "printf '%s\\n' {1..2500}" },
			{ cwd: root },
		);
		if (typeof command === "string") throw new Error("Expected a tool result");
		expect(command.isError).toBe(false);
		expect(command.details?.exitCode).toBe(0);
		expect(command.details?.status).toBe("completed");
		expect(command.content).toContain("2500");
		expect(command.content).not.toContain("local://");
		const fullPath = command.details?.fullOutputPath;
		if (typeof fullPath !== "string")
			throw new Error("Expected command capture");
		commandCapture = fullPath;
		expect(command.content).toContain(`Full output: ${fullPath}`);
		expect(readFileSync(fullPath, "utf8")).toContain("1\n2\n3\n");
	} finally {
		await output.closeTempFile();
		if (capture) rmSync(capture, { force: true });
		if (commandCapture) rmSync(commandCapture, { force: true });
		ArtifactRegistry.resetForTests();
		rmSync(root, { recursive: true, force: true });
	}
});
