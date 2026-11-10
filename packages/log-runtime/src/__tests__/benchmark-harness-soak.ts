import { createHash } from "node:crypto";
import {
	appendFile,
	mkdir,
	mkdtemp,
	readdir,
	readFile,
	writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";

const worker = process.argv[2] === "--worker";
const options = worker ? process.argv.slice(3) : process.argv.slice(2);
const directory = worker
	? options.shift()
	: await mkdtemp(path.join(tmpdir(), "logician-harness-soak-"));
if (!directory) throw new Error("Missing soak directory");
const turns = Number(options[0] ?? 120);
const delayMs = Number(options[1] ?? 250);
if (
	!Number.isSafeInteger(turns) ||
	turns < 2 ||
	turns > 1000 ||
	!Number.isSafeInteger(delayMs) ||
	delayMs < 0 ||
	delayMs > 10000
)
	throw new Error(
		"Usage: benchmark-harness-soak.ts [turns:2..1000] [provider-delay-ms:0..10000]",
	);

if (!worker) {
	const child = Bun.spawn(
		[
			process.execPath,
			"run",
			import.meta.filename,
			"--worker",
			directory,
			String(turns),
			String(delayMs),
		],
		{
			cwd: directory,
			env: {
				PATH: process.env.PATH,
				HOME: path.join(directory, "home"),
				TERM: "dumb",
				LOGICIAN_MCP: "0",
				LOGICIAN_HOOKS: "0",
				LOGICIAN_TRUST: "never",
				LOGICIAN_PERSIST_CONFIG: "0",
			},
			stdin: "ignore",
			stdout: "inherit",
			stderr: "inherit",
		},
	);
	const timeout = setTimeout(
		() => child.kill("SIGKILL"),
		turns * (delayMs * 3 + 2000) + 30000,
	);
	try {
		process.exitCode = await child.exited;
	} finally {
		clearTimeout(timeout);
	}
} else {
	const { AgentRuntime } = await import("../application/agent-runtime.ts");
	await mkdir(directory, { recursive: true });
	const journal = path.join(directory, "verified-steps.jsonl");
	let step = 0;
	let requests = 0;
	let maxRequestCharacters = 0;
	let compactions = 0;
	const completed = new Set<number>();
	const samples: Array<{
		step: number;
		rss: number;
		heapUsed: number;
		external: number;
		fileDescriptors: number | null;
	}> = [];
	async function descriptors() {
		try {
			return (await readdir("/proc/self/fd")).length;
		} catch {
			return null;
		}
	}
	const server = Bun.serve({
		hostname: "127.0.0.1",
		port: 0,
		fetch: async request => {
			const url = new URL(request.url);
			if (request.method !== "POST") return Response.json({ n_ctx: 32768 });
			const payload = (await request.json()) as {
				stream?: boolean;
				content?: unknown;
				messages?: unknown[];
			};
			if (url.pathname.endsWith("tokenize"))
				return Response.json({
					tokens: Array.from(
						{ length: Math.ceil(String(payload.content ?? "").length / 4) },
						() => 1,
					),
				});
			requests++;
			const serialized = JSON.stringify(payload.messages ?? []);
			maxRequestCharacters = Math.max(maxRequestCharacters, serialized.length);
			if (!serialized.includes(`Perform harness soak step ${step}.`))
				throw new Error(`Current request lost at step ${step}`);
			await Bun.sleep(delayMs);
			const toolCalls = completed.has(step)
				? undefined
				: [
						{
							id: `soak-${step}`,
							type: "function",
							function: {
								name: "soak_step",
								arguments: JSON.stringify({ step }),
							},
						},
					];
			const content = toolCalls ? null : `Verified step ${step}.`;
			const reason = toolCalls ? "tool_calls" : "stop";
			if (!payload.stream)
				return Response.json({
					model: "scripted-soak",
					choices: [
						{
							index: 0,
							message: {
								role: "assistant",
								content,
								...(toolCalls ? { tool_calls: toolCalls } : {}),
							},
							finish_reason: reason,
						},
					],
				});
			const chunk = {
				id: `response-${requests}`,
				model: "scripted-soak",
				choices: [
					{
						index: 0,
						delta: {
							role: "assistant",
							content,
							...(toolCalls
								? {
										tool_calls: toolCalls.map((call, index) => ({
											...call,
											index,
										})),
									}
								: {}),
						},
						finish_reason: null,
					},
				],
			};
			const end = {
				id: `response-${requests}`,
				model: "scripted-soak",
				choices: [{ index: 0, delta: {}, finish_reason: reason }],
			};
			return new Response(
				`data: ${JSON.stringify(chunk)}\n\ndata: ${JSON.stringify(end)}\n\ndata: [DONE]\n\n`,
				{ headers: { "Content-Type": "text/event-stream" } },
			);
		},
	});
	const runtime = new AgentRuntime({
		cwd: directory,
		baseUrl: `http://127.0.0.1:${server.port}`,
		model: "scripted-soak",
		contextWindowTokens: 32768,
		maxIterations: 5,
		executionProfile: "minimal",
		runtimeHooksEnabled: false,
		autoStartMcp: false,
		todoEnabled: false,
		postEditDiagnostics: false,
		compaction: { enabled: true, mode: "shake", keepRecentTokens: 1000 },
		autoRetryEnabled: false,
		reasoner: "none",
		inferenceMode: "none",
		permissions: { mode: "acceptAll" },
		lsp: { enabled: false },
		repositoryMap: { enabled: false },
		graphicianEnabled: false,
		fffgrepEnabled: false,
		memoriam: { mode: "off" },
		legroom: { mode: "off" },
		xdevEnabled: false,
		eventStream: { historyCapacity: 64 },
		tools: [
			{
				name: "soak_step",
				description: "Record one verified soak step",
				parameters: {
					type: "object",
					properties: { step: { type: "integer" } },
					required: ["step"],
				},
				execute: async args => {
					if (args.step !== step || completed.has(step))
						throw new Error("Duplicate or incorrect tool step");
					const evidence = Array.from({ length: 128 }, (_, index) =>
						createHash("sha256").update(`${step}:${index}`).digest("hex"),
					).join("");
					await appendFile(
						journal,
						`${JSON.stringify({ step, evidenceHash: createHash("sha256").update(evidence).digest("hex") })}\n`,
					);
					completed.add(step);
					return `VERIFIED STEP ${step}\n${evidence}`;
				},
			},
		],
	});
	runtime.events.subscribe(({ event }) => {
		if (event.type === "compaction") compactions++;
	});
	const lag: number[] = [];
	let lastTick = performance.now();
	const ticker = setInterval(() => {
		const now = performance.now();
		if (lag.length < 10000) lag.push(Math.max(0, now - lastTick - 20));
		lastTick = now;
	}, 20);
	const startedAt = new Date().toISOString();
	const start = performance.now();
	let failure: string | undefined;
	try {
		await runtime.init();
		console.log(
			`Soak started: ${turns} turns, ${delayMs} ms scripted provider delay; artifacts ${directory}`,
		);
		for (step = 1; step <= turns; step++) {
			await runtime.sendMessage(
				`Perform harness soak step ${step}. Use soak_step exactly once and verify its result.`,
			);
			if (
				!completed.has(step) ||
				runtime.getRunOutcome()?.status !== "completed" ||
				runtime.isActive()
			)
				throw new Error(`Invalid terminal state at step ${step}`);
			if (step === 1 || step % 10 === 0 || step === turns) {
				const memory = process.memoryUsage();
				samples.push({
					step,
					rss: memory.rss,
					heapUsed: memory.heapUsed,
					external: memory.external,
					fileDescriptors: await descriptors(),
				});
				console.log(
					`Verified ${step}/${turns}; heap ${(memory.heapUsed / 1048576).toFixed(1)} MiB; requests ${requests}`,
				);
			}
		}
	} catch (error) {
		failure = error instanceof Error ? error.message : String(error);
	} finally {
		clearInterval(ticker);
		await runtime.stop();
		server.stop(true);
	}
	const records = (await readFile(journal, "utf8").catch(() => ""))
		.trim()
		.split("\n")
		.filter(Boolean)
		.map(line => JSON.parse(line) as { step: number });
	if (
		records.length !== turns ||
		records.some((record, index) => record.step !== index + 1)
	)
		failure ??= "Journal does not match expected steps";
	const sortedLag = lag.sort((a, b) => a - b);
	const report = {
		kind: "scripted-http-harness-soak",
		startedAt,
		durationMs: Math.round(performance.now() - start),
		turns,
		delayMs,
		requests,
		verifiedSteps: completed.size,
		compactions,
		maxRequestCharacters,
		eventLoopLagMs: {
			p95: sortedLag[Math.floor(sortedLag.length * 0.95)] ?? 0,
			max: sortedLag.at(-1) ?? 0,
		},
		samples,
		finalFileDescriptors: await descriptors(),
		passed: !failure,
		...(failure ? { failure } : {}),
	};
	const reportPath = path.join(directory, "soak-report.json");
	await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
	console.log(
		`Soak ${report.passed ? "passed" : "failed"}: ${report.verifiedSteps}/${turns}; report ${reportPath}`,
	);
	if (failure) {
		console.error(failure);
		process.exitCode = 1;
	}
}
