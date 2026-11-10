import { test } from "bun:test";
import assert from "node:assert/strict";
import {
	access,
	chmod,
	mkdtemp,
	readFile,
	rm,
	writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { detectBwrap } from "../../tools/sandbox/detection.ts";

const linuxTest = process.platform === "linux" ? test : test.skip;

linuxTest(
	"sandbox detection yields to the event loop, shares probes, and isolates waiter cancellation",
	async () => {
		const directory = await mkdtemp(
			path.join(tmpdir(), "logician-bwrap-detection-"),
		);
		const executable = path.join(directory, "bwrap");
		const controller = new AbortController();
		let shared: Promise<unknown> | undefined;
		try {
			await writeFile(
				executable,
				'#!/bin/sh\nprintf x >> "$0.calls"\nprintf ready > "$0.ready"\nwhile [ ! -f "$0.release" ]; do /bin/sleep 0.01; done\nprintf "bubblewrap 0.11.0\\n"\n',
			);
			await chmod(executable, 0o700);
			const cancelled = detectBwrap(directory, controller.signal).then(
				() => "resolved",
				() => "aborted",
			);
			let complete = false;
			shared = detectBwrap(directory).then(value => {
				complete = true;
				return value;
			});
			const deadline = Date.now() + 2000;
			let ready = false;
			while (!ready && Date.now() < deadline) {
				try {
					await access(`${executable}.ready`);
					ready = true;
				} catch {
					await Bun.sleep(5);
				}
			}
			assert.equal(ready, true);
			assert.equal(complete, false);
			controller.abort();
			assert.equal(await cancelled, "aborted");
			assert.equal(complete, false);
			await writeFile(`${executable}.release`, "");
			assert.deepEqual(await shared, { available: true, path: executable });
			assert.equal(await readFile(`${executable}.calls`, "utf8"), "x");
		} finally {
			controller.abort();
			await writeFile(`${executable}.release`, "");
			await shared;
			await rm(directory, { recursive: true, force: true });
		}
	},
	10000,
);

linuxTest(
	"sandbox detection refreshes with PATH and rejects an unsupported version",
	async () => {
		const directory = await mkdtemp(
			path.join(tmpdir(), "logician-bwrap-path-"),
		);
		try {
			const executable = path.join(directory, "bwrap");
			assert.deepEqual(await detectBwrap(path.join(directory, "missing")), {
				available: false,
				path: null,
			});
			await writeFile(executable, '#!/bin/sh\nprintf "bubblewrap 0.4.0\\n"\n');
			await chmod(executable, 0o700);
			assert.deepEqual(await detectBwrap(directory), {
				available: false,
				path: executable,
			});
			await writeFile(executable, '#!/bin/sh\nprintf "bubblewrap 0.4.1\\n"\n');
			// A distinct PATH key invalidates the cached availability result.
			assert.deepEqual(
				await detectBwrap(`${directory}${path.delimiter}/nonexistent`),
				{ available: true, path: executable },
			);
		} finally {
			await rm(directory, { recursive: true, force: true });
		}
	},
);
