import type { Api, Model } from "@earendil-works/pi-ai";
import { defineTool, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

type SearchBackend = "gemini" | "codex";

interface Citation {
	title: string;
	url: string;
}

interface SearchAnswer {
	backend: SearchBackend;
	model: string;
	query: string;
	text: string;
	citations: Citation[];
}

const DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite";
const DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api";

function resolveCodexResponsesUrl(baseUrl: string | undefined): string {
	const normalized = (baseUrl || DEFAULT_CODEX_BASE_URL).replace(/\/+$/, "");
	if (normalized.endsWith("/codex/responses")) return normalized;
	if (normalized.endsWith("/codex")) return `${normalized}/responses`;
	return `${normalized}/codex/responses`;
}
const DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta";
const MAX_QUERIES = 5;
const MAX_URLS = 5;
const MAX_SSE_BYTES = 4 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 60_000;

function extractAccountIdFromJwt(token: string | undefined): string | undefined {
	if (!token) return undefined;
	const parts = token.split(".");
	if (parts.length < 2) return undefined;
	try {
		const payload = JSON.parse(Buffer.from(parts[1], "base64url").toString("utf8")) as Record<string, unknown>;
		const authClaim = payload["https://api.openai.com/auth"] as Record<string, unknown> | undefined;
		if (typeof authClaim?.chatgpt_account_id === "string" && authClaim.chatgpt_account_id) {
			return authClaim.chatgpt_account_id;
		}
	} catch {
		// Ignore non-JWT tokens
	}
	return undefined;
}

function getAvailableProviderModels(ctx: ExtensionContext, provider: string): Model<Api>[] {
	const available = ctx.modelRegistry.getAvailable?.() ?? ctx.modelRegistry.getAll?.() ?? [];
	return available.filter((m) => m.provider === provider);
}

function pickGeminiModel(ctx: ExtensionContext, overrideId?: string): Model<Api> | undefined {
	const models = getAvailableProviderModels(ctx, "google-ai-plan");
	if (models.length === 0) return undefined;
	if (overrideId) return models.find((m) => m.id === overrideId);
	if (ctx.model?.provider === "google-ai-plan") {
		const fast = models.find((m) => m.id === DEFAULT_GEMINI_MODEL);
		return fast ?? ctx.model;
	}
	return models.find((m) => m.id === DEFAULT_GEMINI_MODEL) ?? models[0];
}

function pickCodexModel(ctx: ExtensionContext, overrideId?: string): Model<Api> | undefined {
	const models = getAvailableProviderModels(ctx, "openai-codex");
	if (models.length === 0) return undefined;
	if (overrideId) return models.find((m) => m.id === overrideId);
	if (ctx.model?.provider === "openai-codex") return ctx.model;
	return (
		models.find((m) => m.id.includes("luna")) ??
		models.find((m) => m.id.includes("mini")) ??
		models[0]
	);
}

async function resolveBearerAndHeaders(
	ctx: ExtensionContext,
	model: Model<Api>,
): Promise<{ token: string; headers: Record<string, string> }> {
	const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(model);
	if (!resolved.ok) {
		throw new Error(resolved.error || `Not authenticated for ${model.provider}. Run /login ${model.provider}.`);
	}
	const headers: Record<string, string> = { ...(resolved.headers ?? {}) };
	const authHeaderKey = Object.keys(headers).find((k) => k.toLowerCase() === "authorization");
	let token = resolved.apiKey ?? "";
	if (!token && authHeaderKey) {
		token = headers[authHeaderKey].replace(/^Bearer\s+/i, "");
	}
	if (!token && !authHeaderKey) {
		throw new Error(`Missing credentials for ${model.provider}. Run /login ${model.provider}.`);
	}
	if (!authHeaderKey && token) {
		headers.Authorization = `Bearer ${token}`;
	}
	return { token, headers };
}

async function readBoundedText(response: Response, maxBytes: number): Promise<string> {
	if (!response.body) return "";
	const reader = response.body.getReader();
	const decoder = new TextDecoder();
	let total = 0;
	let out = "";
	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			total += value.byteLength;
			if (total > maxBytes) {
				await reader.cancel().catch(() => {});
				throw new Error(`Upstream response exceeded ${Math.round(maxBytes / (1024 * 1024))} MiB limit.`);
			}
			out += decoder.decode(value, { stream: true });
		}
		out += decoder.decode();
		return out;
	} finally {
		reader.releaseLock();
	}
}

function dedupeCitations(list: Citation[]): Citation[] {
	const seen = new Set<string>();
	const out: Citation[] = [];
	for (const c of list) {
		const url = c.url.trim();
		if (!url || seen.has(url)) continue;
		seen.add(url);
		out.push({ title: c.title?.trim() || url, url });
	}
	return out;
}

function sanitizeHttpError(status: number, body: string): string {
	const compact = body.replace(/\s+/g, " ").trim().slice(0, 300);
	return `HTTP ${status}: ${compact || "request failed"}`;
}

function combineSignals(signal: AbortSignal | undefined, timeoutMs: number): { signal: AbortSignal; cleanup: () => void } {
	const timeout = AbortSignal.timeout(timeoutMs);
	if (!signal) return { signal: timeout, cleanup: () => {} };
	return { signal: AbortSignal.any([signal, timeout]), cleanup: () => {} };
}

function validatePublicHttpUrl(raw: string): { url: string } | { error: string } {
	let parsed: URL;
	try {
		parsed = new URL(raw);
	} catch {
		return { error: `Invalid URL: ${raw}` };
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		return { error: `Only http:// and https:// URLs are allowed: ${raw}` };
	}
	if (parsed.username || parsed.password) {
		return { error: `URL must not contain credentials: ${raw}` };
	}
	const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
	if (
		host === "localhost" ||
		host.endsWith(".localhost") ||
		host.endsWith(".local") ||
		host === "::1" ||
		/^127\./.test(host) ||
		/^10\./.test(host) ||
		/^192\.168\./.test(host) ||
		/^169\.254\./.test(host) ||
		/^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
		/^0\./.test(host)
	) {
		return { error: `Local/private network URLs are not allowed: ${raw}` };
	}
	return { url: parsed.toString() };
}

async function runGeminiInteractionsTool(
	ctx: ExtensionContext,
	model: Model<Api>,
	toolType: "google_search" | "url_context",
	promptText: string,
	signal?: AbortSignal,
): Promise<{ text: string; citations: Citation[] }> {
	const { headers } = await resolveBearerAndHeaders(ctx, model);
	const baseUrl = (model.baseUrl || DEFAULT_GEMINI_BASE_URL).replace(/\/+$/, "");
	const endpoint = `${baseUrl}/interactions:createPerUserQuota`;

	const body = {
		model: model.id,
		store: false,
		stream: true,
		tools: [{ type: toolType }],
		input: [{ type: "user_input", content: [{ type: "text", text: promptText }] }],
	};

	const { signal: reqSignal } = combineSignals(signal, REQUEST_TIMEOUT_MS);
	const res = await fetch(endpoint, {
		method: "POST",
		headers: {
			...headers,
			"Content-Type": "application/json",
			Accept: "text/event-stream",
		},
		body: JSON.stringify(body),
		signal: reqSignal,
	});

	const rawText = await readBoundedText(res, MAX_SSE_BYTES);
	if (!res.ok) {
		throw new Error(`Gemini ${toolType} failed (${sanitizeHttpError(res.status, rawText)})`);
	}

	let answer = "";
	const citations: Citation[] = [];

	for (const line of rawText.split("\n")) {
		if (!line.startsWith("data:")) continue;
		const payload = line.slice(5).trim();
		if (!payload || payload === "[DONE]") continue;
		try {
			const ev = JSON.parse(payload) as Record<string, unknown>;
			const delta = ev.delta as Record<string, unknown> | undefined;
			if (delta?.type === "text" && typeof delta.text === "string") {
				answer += delta.text;
			}
			if (delta?.type === "text_annotation_delta" && Array.isArray(delta.annotations)) {
				for (const ann of delta.annotations as Record<string, unknown>[]) {
					if (typeof ann?.url === "string") {
						citations.push({
							title: typeof ann.title === "string" ? ann.title : ann.url,
							url: ann.url,
						});
					}
				}
			}
			if (delta?.type === "google_search_result" && Array.isArray(delta.result)) {
				for (const item of delta.result as Record<string, unknown>[]) {
					if (typeof item?.url === "string") {
						citations.push({
							title: typeof item.title === "string" ? item.title : item.url,
							url: item.url,
						});
					}
				}
			}
			if (delta?.type === "url_context_result" && Array.isArray(delta.result)) {
				for (const item of delta.result as Record<string, unknown>[]) {
					if (typeof item?.url === "string") {
						citations.push({
							title: typeof item.status === "string" ? `${item.url} (${item.status})` : item.url,
							url: item.url,
						});
					}
				}
			}
		} catch {
			// Ignore malformed SSE lines
		}
	}

	return { text: answer.trim(), citations: dedupeCitations(citations) };
}

async function runCodexWebSearch(
	ctx: ExtensionContext,
	model: Model<Api>,
	query: string,
	searchContextSize: "low" | "medium" | "high" | undefined,
	signal?: AbortSignal,
): Promise<{ text: string; citations: Citation[] }> {
	const { token, headers } = await resolveBearerAndHeaders(ctx, model);
	const hasAccountHeader = Object.keys(headers).some((k) => k.toLowerCase() === "chatgpt-account-id");
	if (!hasAccountHeader) {
		const accountId = extractAccountIdFromJwt(token);
		if (accountId) headers["chatgpt-account-id"] = accountId;
	}

	const endpoint = resolveCodexResponsesUrl(model.baseUrl);

	const webSearchTool: Record<string, unknown> = { type: "web_search" };
	if (searchContextSize) webSearchTool.search_context_size = searchContextSize;

	const body = {
		model: model.id,
		instructions: "Search the web to answer accurately and concisely with up-to-date facts and citations.",
		input: [{ role: "user", content: query }],
		tools: [webSearchTool],
		store: false,
		stream: true,
	};

	const { signal: reqSignal } = combineSignals(signal, REQUEST_TIMEOUT_MS);
	const res = await fetch(endpoint, {
		method: "POST",
		headers: {
			...headers,
			"Content-Type": "application/json",
			Accept: "text/event-stream",
			"OpenAI-Beta": "responses=experimental",
		},
		body: JSON.stringify(body),
		signal: reqSignal,
	});

	const rawText = await readBoundedText(res, MAX_SSE_BYTES);
	if (!res.ok) {
		throw new Error(`Codex web_search failed (${sanitizeHttpError(res.status, rawText)})`);
	}

	let answer = "";
	const citations: Citation[] = [];

	for (const line of rawText.split("\n")) {
		if (!line.startsWith("data:")) continue;
		const payload = line.slice(5).trim();
		if (!payload || payload === "[DONE]") continue;
		try {
			const ev = JSON.parse(payload) as Record<string, unknown>;
			if (ev.type === "response.output_text.delta" && typeof ev.delta === "string") {
				answer += ev.delta;
			} else if (ev.type === "response.output_text.annotation.added") {
				const ann = ev.annotation as Record<string, unknown> | undefined;
				if (ann?.type === "url_citation" && typeof ann.url === "string") {
					citations.push({
						title: typeof ann.title === "string" ? ann.title : ann.url,
						url: ann.url,
					});
				}
			} else if (ev.type === "response.output_item.done") {
				const item = ev.item as Record<string, unknown> | undefined;
				if (item?.type === "message" && Array.isArray(item.content)) {
					for (const part of item.content as Record<string, unknown>[]) {
						if (!answer && typeof part?.text === "string") answer += part.text;
						if (Array.isArray(part?.annotations)) {
							for (const ann of part.annotations as Record<string, unknown>[]) {
								if (ann?.type === "url_citation" && typeof ann.url === "string") {
									citations.push({
										title: typeof ann.title === "string" ? ann.title : ann.url,
										url: ann.url,
									});
								}
							}
						}
					}
				}
			}
		} catch {
			// Ignore malformed SSE lines
		}
	}

	return { text: answer.trim(), citations: dedupeCitations(citations) };
}

function chooseSearchBackend(
	ctx: ExtensionContext,
	requested: "auto" | "gemini" | "codex" | undefined,
	overrideModel?: string,
): { backend: SearchBackend; model: Model<Api> } {
	const geminiModel = pickGeminiModel(ctx, requested === "gemini" ? overrideModel : undefined);
	const codexModel = pickCodexModel(ctx, requested === "codex" ? overrideModel : undefined);

	if (requested === "gemini") {
		if (!geminiModel) {
			throw new Error(
				overrideModel
					? `Model "${overrideModel}" not found under google-ai-plan.`
					: "google-ai-plan is not logged in. Run /login google-ai-plan.",
			);
		}
		return { backend: "gemini", model: geminiModel };
	}
	if (requested === "codex") {
		if (!codexModel) {
			throw new Error(
				overrideModel
					? `Model "${overrideModel}" not found under openai-codex.`
					: "openai-codex is not logged in. Run /login openai-codex.",
			);
		}
		return { backend: "codex", model: codexModel };
	}

	// Auto: match active conversation provider first, else prefer Gemini (fast flash-lite), fallback Codex.
	if (ctx.model?.provider === "openai-codex" && codexModel) {
		return { backend: "codex", model: codexModel };
	}
	if (geminiModel) {
		return { backend: "gemini", model: geminiModel };
	}
	if (codexModel) {
		return { backend: "codex", model: codexModel };
	}
	throw new Error("Neither google-ai-plan nor openai-codex is logged in. Run /login google-ai-plan or /login openai-codex.");
}

function formatSearchOutput(results: SearchAnswer[]): string {
	return results
		.map((r, i) => {
			const header = results.length > 1 ? `### [${i + 1}] ${r.query} (${r.backend}/${r.model})\n` : "";
			const sources =
				r.citations.length > 0
					? `\n\nSources:\n${r.citations.map((c) => `- [${c.title}](${c.url})`).join("\n")}`
					: "";
			return `${header}${r.text || "(No answer returned)"}${sources}`;
		})
		.join("\n\n---\n\n");
}

const webSearchTool = defineTool({
	name: "web_search",
	label: "Web Search",
	description:
		"Search the live web using Pi's native Google AI Plan (Gemini google_search) or OpenAI Codex (Responses web_search) OAuth login. Zero external API keys required.",
	promptSnippet: "Search the live web via native Gemini or Codex login",
	promptGuidelines: [
		"Use web_search for up-to-date docs, releases, APIs, errors, and live web facts. Pass queries[] to run up to 5 related searches in parallel.",
	],
	parameters: Type.Object({
		query: Type.Optional(Type.String({ description: "Single web search query." })),
		queries: Type.Optional(
			Type.Array(Type.String(), { description: `Up to ${MAX_QUERIES} search queries to run in parallel.` }),
		),
		provider: Type.Optional(
			Type.Union([Type.Literal("auto"), Type.Literal("gemini"), Type.Literal("codex")], {
				description: 'Backend to use: "auto" (default), "gemini" (google-ai-plan), or "codex" (openai-codex).',
			}),
		),
		model: Type.Optional(Type.String({ description: "Optional model ID override for the chosen provider." })),
		searchContextSize: Type.Optional(
			Type.Union([Type.Literal("low"), Type.Literal("medium"), Type.Literal("high")], {
				description: "Optional search context size hint (Codex backend only).",
			}),
		),
	}),

	async execute(_toolCallId, params, signal, _onUpdate, ctx) {
		const rawQueries: string[] = [];
		if (typeof params.query === "string" && params.query.trim()) rawQueries.push(params.query.trim());
		if (Array.isArray(params.queries)) {
			for (const q of params.queries) {
				if (typeof q === "string" && q.trim()) rawQueries.push(q.trim());
			}
		}
		if (rawQueries.length === 0) {
			return { content: [{ type: "text", text: "Provide 'query' or non-empty 'queries'." }], isError: true };
		}
		if (rawQueries.length > MAX_QUERIES) {
			return {
				content: [{ type: "text", text: `At most ${MAX_QUERIES} queries per call (got ${rawQueries.length}).` }],
				isError: true,
			};
		}

		let route: { backend: SearchBackend; model: Model<Api> };
		try {
			route = chooseSearchBackend(ctx, params.provider, params.model);
		} catch (err) {
			return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
		}

		const settled = await Promise.allSettled(
			rawQueries.map(async (q): Promise<SearchAnswer> => {
				const res =
					route.backend === "gemini"
						? await runGeminiInteractionsTool(
								ctx,
								route.model,
								"google_search",
								`Search the web and answer concisely with facts and source links:\n${q}`,
								signal,
							)
						: await runCodexWebSearch(ctx, route.model, q, params.searchContextSize, signal);
				return {
					backend: route.backend,
					model: route.model.id,
					query: q,
					text: res.text,
					citations: res.citations,
				};
			}),
		);

		const successes: SearchAnswer[] = [];
		const errors: string[] = [];
		for (let i = 0; i < settled.length; i++) {
			const s = settled[i];
			if (s.status === "fulfilled") {
				successes.push(s.value);
			} else {
				const msg = s.reason instanceof Error ? s.reason.message : String(s.reason);
				errors.push(`Query "${rawQueries[i]}": ${msg}`);
			}
		}

		if (successes.length === 0) {
			return { content: [{ type: "text", text: errors.join("\n") }], isError: true };
		}

		const output = formatSearchOutput(successes) + (errors.length > 0 ? `\n\nErrors:\n${errors.join("\n")}` : "");
		return {
			content: [{ type: "text", text: output }],
			details: {
				backend: route.backend,
				model: route.model.id,
				queryCount: rawQueries.length,
				failedCount: errors.length,
				citations: successes.flatMap((s) => s.citations),
			},
		};
	},
});

const fetchUrlTool = defineTool({
	name: "fetch_url",
	label: "Fetch URL",
	description:
		"Read and analyze up to 5 public web pages or online PDFs server-side using Gemini's native url_context via your google-ai-plan login.",
	promptSnippet: "Read public web pages or PDFs via Gemini native url_context",
	promptGuidelines: [
		"Use fetch_url to read documentation pages, articles, GitHub pages, or online PDFs via Gemini's server-side url_context.",
	],
	parameters: Type.Object({
		url: Type.Optional(Type.String({ description: "Single public http(s) URL to read." })),
		urls: Type.Optional(Type.Array(Type.String(), { description: `Up to ${MAX_URLS} public http(s) URLs to read together.` })),
		prompt: Type.Optional(
			Type.String({ description: "Optional question or extraction instruction for the fetched page(s)." }),
		),
		model: Type.Optional(Type.String({ description: "Optional google-ai-plan model ID override." })),
	}),

	async execute(_toolCallId, params, signal, _onUpdate, ctx) {
		const rawUrls: string[] = [];
		if (typeof params.url === "string" && params.url.trim()) rawUrls.push(params.url.trim());
		if (Array.isArray(params.urls)) {
			for (const u of params.urls) {
				if (typeof u === "string" && u.trim()) rawUrls.push(u.trim());
			}
		}
		if (rawUrls.length === 0) {
			return { content: [{ type: "text", text: "Provide 'url' or non-empty 'urls'." }], isError: true };
		}
		if (rawUrls.length > MAX_URLS) {
			return {
				content: [{ type: "text", text: `At most ${MAX_URLS} URLs per call (got ${rawUrls.length}).` }],
				isError: true,
			};
		}

		const validUrls: string[] = [];
		for (const u of rawUrls) {
			const check = validatePublicHttpUrl(u);
			if ("error" in check) {
				return { content: [{ type: "text", text: check.error }], isError: true };
			}
			validUrls.push(check.url);
		}

		const model = pickGeminiModel(ctx, params.model);
		if (!model) {
			return {
				content: [
					{
						type: "text",
						text: params.model
							? `Model "${params.model}" not found under google-ai-plan.`
							: "fetch_url requires google-ai-plan login. Run /login google-ai-plan.",
					},
				],
				isError: true,
			};
		}

		const instruction =
			params.prompt?.trim() ||
			"Extract the main content, key facts, code snippets, and structure cleanly in markdown.";
		const promptText = `${instruction}\n\nURLs:\n${validUrls.join("\n")}`;

		try {
			const res = await runGeminiInteractionsTool(ctx, model, "url_context", promptText, signal);
			const sources =
				res.citations.length > 0
					? `\n\nRetrieved URLs:\n${res.citations.map((c) => `- ${c.title}`).join("\n")}`
					: "";
			return {
				content: [{ type: "text", text: `${res.text || "(No content extracted)"}${sources}` }],
				details: {
					backend: "gemini",
					model: model.id,
					urls: validUrls,
					citations: res.citations,
				},
			};
		} catch (err) {
			return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
		}
	},
});

export default function (pi: ExtensionAPI) {
	pi.registerTool(webSearchTool);
	pi.registerTool(fetchUrlTool);
}
