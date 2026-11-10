import { createHash } from "node:crypto";
import {
	existsSync,
	mkdirSync,
	readdirSync,
	readFileSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const nativeDir = fileURLToPath(new URL("..", import.meta.url));
const root = resolve(nativeDir, "../..");
const cachePath = join(nativeDir, ".cache/release-build.json");

// Include file names as well as contents: additions and deletions invalidate too.
function files(path: string): string[] {
	if (!existsSync(path)) return [];
	if (!statSync(path).isDirectory()) return [path];
	return readdirSync(path)
		.sort()
		.filter(name => name !== "target" && name !== ".git")
		.flatMap(name => files(join(path, name)));
}

const hash = createHash("sha256");
for (const path of [
	"crates",
	"Cargo.toml",
	"Cargo.lock",
	"rust-toolchain.toml",
	".cargo",
	"bun.lock",
	"packages/log-natives/package.json",
	"packages/log-natives/scripts/build-if-needed.ts",
].flatMap(path => files(join(root, path)))) {
	hash.update(path.slice(root.length));
	hash.update("\0");
	hash.update(readFileSync(path));
	hash.update("\0");
}
hash.update(
	JSON.stringify({
		platform: process.platform,
		arch: process.arch,
		bun: process.versions.bun,
		env: Object.fromEntries(
			Object.entries(process.env)
				.filter(([key]) =>
					/^(RUST|CARGO|CC$|CXX$|AR$|CFLAGS$|CXXFLAGS$)/.test(key),
				)
				.sort(),
		),
	}),
);
const fingerprint = hash.digest("hex");

function outputs(): string | undefined {
	const binaries = readdirSync(nativeDir).filter(
		name =>
			name.startsWith(`log-natives.${process.platform}-${process.arch}`) &&
			name.endsWith(".node"),
	);
	const paths = ["index.js", "index.d.ts", ...binaries];
	if (
		!binaries.length ||
		paths.some(path => !existsSync(join(nativeDir, path)))
	)
		return undefined;
	return JSON.stringify(
		paths.sort().map(path => {
			const stat = statSync(join(nativeDir, path));
			return [path, stat.size, stat.mtimeMs];
		}),
	);
}

let cached: { fingerprint?: string; outputs?: string } = {};
try {
	cached = JSON.parse(readFileSync(cachePath, "utf8"));
} catch {
	/* Missing or invalid cache triggers a build. */
}
const currentOutputs = outputs();
if (
	currentOutputs &&
	cached.fingerprint === fingerprint &&
	cached.outputs === currentOutputs
) {
	console.log("Native inputs unchanged; skipping napi build.");
} else {
	const result = Bun.spawnSync([process.execPath, "run", "build"], {
		cwd: nativeDir,
		stdin: "inherit",
		stdout: "inherit",
		stderr: "inherit",
	});
	if (result.exitCode !== 0) process.exit(result.exitCode || 1);
	const builtOutputs = outputs();
	if (!builtOutputs)
		throw new Error("Native build did not produce the expected bindings");
	mkdirSync(dirname(cachePath), { recursive: true });
	writeFileSync(
		cachePath,
		JSON.stringify({ fingerprint, outputs: builtOutputs }),
	);
}
