import type { Tool } from "../contracts/messages.ts";

function terms(text: string): string[] {
	return (
		text
			.replace(/([\p{Ll}\d])(\p{Lu})/gu, "$1 $2")
			.toLowerCase()
			.match(/[\p{L}\p{N}]+/gu) ?? []
	);
}

interface Document {
	tool: Tool;
	weights: Map<string, number>;
	length: number;
}

/** Incremental lexical index. Search only discovers tools; dispatch remains exact. */
export class ToolSearchIndex {
	private readonly documents = new Map<string, Document>();
	private readonly postings = new Map<string, Map<string, number>>();
	private totalLength = 0;
	set(tool: Tool): void {
		this.delete(tool.name);
		const weights = new Map<string, number>();
		const add = (text: string, weight: number) => {
			for (const term of terms(text))
				weights.set(term, (weights.get(term) ?? 0) + weight);
		};
		add(tool.name, 8);
		add(`${tool.origin?.server ?? ""} ${tool.origin?.tool ?? ""}`, 4);
		add(tool.description.slice(0, 4000), 1);
		add(Object.keys((tool.parameters.properties ?? {}) as object).join(" "), 2);
		const length = weights.size;
		this.documents.set(tool.name, { tool, weights, length });
		this.totalLength += length;
		for (const [term, weight] of weights) {
			let posting = this.postings.get(term);
			if (!posting) {
				posting = new Map();
				this.postings.set(term, posting);
			}
			posting.set(tool.name, weight);
		}
	}
	delete(name: string): void {
		const document = this.documents.get(name);
		if (!document) return;
		this.totalLength -= document.length;
		this.documents.delete(name);
		for (const term of document.weights.keys()) {
			const posting = this.postings.get(term);
			posting?.delete(name);
			if (posting?.size === 0) this.postings.delete(term);
		}
	}
	clear(): void {
		this.documents.clear();
		this.postings.clear();
		this.totalLength = 0;
	}
	search(query: string): Tool[] {
		const tokens = [...new Set(terms(query))].slice(0, 24);
		const scores = new Map<string, { score: number; matched: number }>();
		const average = this.totalLength / Math.max(1, this.documents.size);
		for (const token of tokens) {
			const posting = this.postings.get(token);
			if (!posting) continue;
			const idf = Math.log(
				1 + (this.documents.size - posting.size + 0.5) / (posting.size + 0.5),
			);
			for (const [name, weight] of posting) {
				const document = this.documents.get(name);
				if (!document) continue;
				const previous = scores.get(name) ?? { score: 0, matched: 0 };
				const score =
					(idf * weight * 2.2) /
					(weight +
						1.2 * (0.25 + (0.75 * document.length) / Math.max(1, average)));
				scores.set(name, {
					score: previous.score + score,
					matched: previous.matched + 1,
				});
			}
		}
		return [...scores]
			.sort(
				([a, left], [b, right]) =>
					right.matched - left.matched ||
					right.score - left.score ||
					a.localeCompare(b),
			)
			.flatMap(([name]) => {
				const tool = this.documents.get(name)?.tool;
				return tool ? [tool] : [];
			});
	}
}
