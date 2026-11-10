import { expect, test } from "bun:test";
import {
	ResourceCatalog,
	type ResourceLoaders,
} from "../../application/support/resource-catalog.ts";
import type { Skill } from "../../features/skills/loader.ts";
import { createReadSkillTool } from "../../features/skills/read-skill-tool.ts";

function skill(content: string): Skill {
	return {
		name: "example",
		source: "path",
		displayName: "Example",
		description: "example skill",
		content,
		filePath: "/skills/example/SKILL.md",
		baseDir: "/skills/example",
		slashName: "example",
		disableModelInvocation: false,
	};
}
function createCatalog(loaders: Partial<ResourceLoaders> = {}) {
	let publications = 0;
	const catalog = new ResourceCatalog(
		{
			cwd: "/tmp",
			trusted: true,
			emit: () => {},
			changed: () => {
				publications++;
			},
		},
		{
			listPlugins: async () => ({ plugins: [] }),
			skills: async () => ({ skills: [], diagnostics: [] }),
			prompts: async () => [],
			commands: async () => [],
			...loaders,
		},
	);
	return { catalog, publications: () => publications };
}

test("concurrent discovery callers join the load instead of observing incomplete state", async () => {
	const reading =
		Promise.withResolvers<Awaited<ReturnType<ResourceLoaders["skills"]>>>();
	const entered = Promise.withResolvers<void>();
	let reads = 0;
	const state = createCatalog({
		skills: async () => {
			reads++;
			entered.resolve();
			return reading.promise;
		},
	});
	let completed = false;
	const first = state.catalog.ensureSkills();
	const second = state.catalog.ensureSkills().then(() => {
		completed = true;
	});
	await entered.promise;
	expect(reads).toBe(1);
	expect(completed).toBe(false);
	expect(state.catalog.skillsReady).toBe(false);
	reading.resolve({ skills: [skill("current")], diagnostics: [] });
	await Promise.all([first, second]);
	expect(state.catalog.skills[0]?.content).toBe("current");
	expect(state.publications()).toBe(1);
});

test("reset prevents a stale read from overwriting a newer resource catalog", async () => {
	const old =
		Promise.withResolvers<Awaited<ReturnType<ResourceLoaders["skills"]>>>();
	const entered = Promise.withResolvers<void>();
	let reads = 0;
	const state = createCatalog({
		skills: async () => {
			if (++reads === 1) {
				entered.resolve();
				return old.promise;
			}
			return { skills: [skill("fresh")], diagnostics: [] };
		},
	});
	const stale = state.catalog.ensureSkills();
	await entered.promise;
	state.catalog.reset();
	await state.catalog.ensureSkills();
	old.resolve({ skills: [skill("obsolete")], diagnostics: [] });
	await stale;
	expect(state.catalog.skills[0]?.content).toBe("fresh");
	expect(state.publications()).toBe(1);
});

test("failed discovery can be retried rather than remaining marked injected", async () => {
	let reads = 0;
	const state = createCatalog({
		skills: async () => {
			if (++reads === 1) throw new Error("unavailable");
			return { skills: [skill("retry")], diagnostics: [] };
		},
	});
	await expect(state.catalog.ensureSkills()).rejects.toThrow("unavailable");
	expect(state.catalog.skillsReady).toBe(false);
	await state.catalog.ensureSkills();
	expect(state.catalog.skills[0]?.content).toBe("retry");
});

test("read_skill follows catalog replacements and no longer serves removed skills", async () => {
	let skills = [skill("original instructions")];
	const tool = createReadSkillTool(() => skills);
	if (!tool) throw new Error("Expected read_skill");
	expect(await tool.execute({ name: "example" }, {})).toContain(
		"original instructions",
	);
	skills = [skill("replacement instructions")];
	expect(await tool.execute({ name: "example" }, {})).toContain(
		"replacement instructions",
	);
	skills = [];
	expect(await tool.execute({ name: "example" }, {})).toContain(
		"Unknown skill",
	);
});

test("reset invalidates prompt discovery in flight", async () => {
	const old =
		Promise.withResolvers<Awaited<ReturnType<ResourceLoaders["prompts"]>>>();
	const entered = Promise.withResolvers<void>();
	let reads = 0;
	const state = createCatalog({
		prompts: async () => {
			if (++reads === 1) {
				entered.resolve();
				return old.promise;
			}
			return [];
		},
	});
	const stale = state.catalog.ensurePrompts();
	await entered.promise;
	state.catalog.reset();
	await state.catalog.ensurePrompts();
	old.resolve([
		{
			name: "obsolete",
			description: "stale",
			content: "obsolete",
			filePath: "/tmp/obsolete.md",
			slashName: "obsolete",
		},
	]);
	await stale;
	expect(state.catalog.prompts).toEqual([]);
});
