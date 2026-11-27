import { isIP } from "node:net";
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
const DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta";
const MAX_QUERIES = 5;
const MAX_URLS = 5;
const MAX_SSE_BYTES = 4 * 1024 * 1024;
const MAX_ERROR_BODY_BYTES = 64 * 1024;
const MAX_ANSWER_CHARS = 64 * 1024;
const MAX_CITATIONS = 32;
const REQUEST_TIMEOUT_MS = 60_000;

function resolveCodexResponsesUrl(baseUrl: string | undefined): string {
	const normalized = (baseUrl || DEFAULT_CODEX_BASE_URL).replace(/\/+$/, "");
	if (normalized.endsWith("/codex/responses")) return normalized;
	if (normalized.endsWith("/codex")) return `${normalized}/responses`;
	return `${normalized}/codex/responses`;
}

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

/**
 * Never echo raw OAuth / registry error text into tool output or transcripts:
 * refresh failures can include upstream JSON payloads containing tokens.
 */
async function resolveBearerAndHeaders(
	ctx: ExtensionContext,
	model: Model<Api>,
): Promise<{ token: string; headers: Record<string, string> }> {
	const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(model);
	if (!resolved.ok) {
		throw new Error(`Not authenticated for ${model.provider} (token missing or refresh failed). Run /login ${model.provider}.`);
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

function safeCodeToken(val: unknown): string | undefined {
	if (typeof val === "number" && Number.isFinite(val)) return String(val);
	if (typeof val === "string" && /^[a-zA-Z0-9_.-]{1,64}$/.test(val.trim())) return val.trim();
	return undefined;
}

async function formatSafeHttpError(res: Response): Promise<string> {
	const parts: string[] = [`HTTP ${res.status}`];
	const reqId = safeCodeToken(res.headers.get("x-request-id") ?? res.headers.get("request-id"));
	try {
		const raw = await readBoundedText(res, MAX_ERROR_BODY_BYTES);
		const parsed = JSON.parse(raw) as Record<string, unknown>;
		const errObj = (parsed.error && typeof parsed.error === "object" ? parsed.error : parsed) as Record<string, unknown>;
		const code = safeCodeToken(errObj.status) ?? safeCodeToken(errObj.code) ?? safeCodeToken(errObj.type);
		if (code) parts.push(`code=${code}`);
	} catch {
		// Never leak arbitrary non-JSON or verbose error bodies
	}
	if (reqId) parts.push(`req=${reqId}`);
	return parts.join(" ");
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
				throw new Error(`Upstream response exceeded ${Math.round(maxBytes / 1024)} KiB limit.`);
			}
			out += decoder.decode(value, { stream: true });
		}
		out += decoder.decode();
		return out;
	} finally {
		reader.releaseLock();
	}
}

/**
 * Incremental SSE frame consumer: handles multi-line `data:` fields, CRLF/LF delimiters,
 * bounded byte totals, and flushes trailing frames at EOF without buffering the entire stream.
 */
async function consumeSseStream(
	response: Response,
	maxBytes: number,
	onFrame: (eventType: string | undefined, data: string) => void,
): Promise<void> {
	if (!response.body) throw new Error("Upstream SSE response had no body.");
	const reader = response.body.getReader();
	const decoder = new TextDecoder();
	let totalBytes = 0;
	let carry = "";
	let currentEvent: string | undefined;
	let dataLines: string[] = [];

	const dispatchFrame = () => {
		if (dataLines.length === 0) {
			currentEvent = undefined;
			return;
		}
		const payload = dataLines.join("\n");
		const evType = currentEvent;
		currentEvent = undefined;
		dataLines = [];
		onFrame(evType, payload);
	};

	const processLine = (rawLine: string) => {
		const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
		if (line === "") {
			dispatchFrame();
			return;
		}
		if (line.startsWith(":")) return;
		const colonIdx = line.indexOf(":");
		const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
		let value = colonIdx === -1 ? "" : line.slice(colonIdx + 1);
		if (value.startsWith(" ")) value = value.slice(1);
		if (field === "event") currentEvent = value;
		else if (field === "data") dataLines.push(value);
	};

	try {
		while (true) {
			const { done, value } = await reader.read();
			if (done) break;
			totalBytes += value.byteLength;
			if (totalBytes > maxBytes) {
				await reader.cancel().catch(() => {});
				throw new Error(`Upstream SSE stream exceeded ${Math.round(maxBytes / (1024 * 1024))} MiB limit.`);
			}
			carry += decoder.decode(value, { stream: true });
			let nlIdx = carry.indexOf("\n");
			while (nlIdx !== -1) {
				processLine(carry.slice(0, nlIdx));
				carry = carry.slice(nlIdx + 1);
				nlIdx = carry.indexOf("\n");
			}
		}
		carry += decoder.decode();
		if (carry.length > 0) processLine(carry);
		dispatchFrame();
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
		if (out.length >= MAX_CITATIONS) break;
	}
	return out;
}

function combineSignals(signal: AbortSignal | undefined, timeoutMs: number): AbortSignal {
	const timeout = AbortSignal.timeout(timeoutMs);
	return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function isNonPublicIpv4(ip: string): boolean {
	const parts = ip.split(".").map((p) => Number.parseInt(p, 10));
	if (parts.length !== 4 || parts.some((n) => !Number.isInteger(n) || n < 0 || n > 255)) return true;
	const [a, b, c] = parts;
	if (a === 0 || a === 10 || a === 127) return true;
	if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT 100.64.0.0/10
	if (a === 169 && b === 254) return true; // Link-local
	if (a === 172 && b >= 16 && b <= 31) return true; // RFC1918
	if (a === 192 && b === 0 && c === 0) return true; // IETF protocol
	if (a === 192 && b === 0 && c === 2) return true; // TEST-NET-1
	if (a === 192 && b === 168) return true; // RFC1918
	if (a === 198 && (b === 18 || b === 19)) return true; // Benchmarking
	if (a === 198 && b === 51 && c === 100) return true; // TEST-NET-2
	if (a === 203 && b === 0 && c === 113) return true; // TEST-NET-3
	if (a >= 224) return true; // Multicast & reserved
	return false;
}

function expandIpv6Groups(raw: string): number[] | null {
	let addr = raw.toLowerCase();
	const zoneIdx = addr.indexOf("%");
	if (zoneIdx !== -1) addr = addr.slice(0, zoneIdx);

	// Handle embedded dotted-quad IPv4 suffix (e.g. ::ffff:127.0.0.1)
	const lastColon = addr.lastIndexOf(":");
	if (lastColon !== -1 && addr.slice(lastColon + 1).includes(".")) {
		const ipv4Part = addr.slice(lastColon + 1);
		if (isIP(ipv4Part) !== 4) return null;
		const octets = ipv4Part.split(".").map((n) => Number.parseInt(n, 10));
		const hi = ((octets[0] << 8) | octets[1]).toString(16);
		const lo = ((octets[2] << 8) | octets[3]).toString(16);
		addr = `${addr.slice(0, lastColon)}:${hi}:${lo}`;
	}

	const halves = addr.split("::");
	if (halves.length > 2) return null;
	const left = halves[0] ? halves[0].split(":") : [];
	const right = halves.length === 2 && halves[1] ? halves[1].split(":") : [];
	const missing = 8 - (left.length + right.length);
	if (halves.length === 1 && missing !== 0) return null;
	if (missing < 0) return null;

	const full = [...left, ...Array.from({ length: missing }, () => "0"), ...right];
	if (full.length !== 8) return null;
	const groups: number[] = [];
	for (const g of full) {
		if (!/^[0-9a-f]{1,4}$/.test(g)) return null;
		groups.push(Number.parseInt(g, 16));
	}
	return groups;
}

function isNonPublicIpv6(ip: string): boolean {
	const g = expandIpv6Groups(ip);
	if (!g) return true;
	const isAllZero = g.every((x) => x === 0);
	if (isAllZero) return true; // ::
	if (g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0 && g[6] === 0 && g[7] === 1) {
		return true; // ::1 loopback
	}
	// IPv4-mapped ::ffff:0:0/96 or IPv4-compatible ::/96 or IPv4-translated ::ffff:0:0:0/96
	const isMapped = g[0] === 0 && g[1] === 0 && g[2] === 0 && g[3] === 0 && g[4] === 0 && (g[5] === 0xffff || g[5] === 0);
	const isNat64 = g[0] === 0x0064 && g[1] === 0xff9b && g[2] === 0 && g[3] === 0 && g[4] === 0 && g[5] === 0;
	if (isMapped || isNat64) {
		const ipv4 = `${g[6] >> 8}.${g[6] & 0xff}.${g[7] >> 8}.${g[7] & 0xff}`;
		return isNonPublicIpv4(ipv4);
	}
	if ((g[0] & 0xfe00) === 0xfc00) return true; // fc00::/7 Unique local
	if ((g[0] & 0xffc0) === 0xfe80) return true; // fe80::/10 Link-local
	if ((g[0] & 0xffc0) === 0xfec0) return true; // fec0::/10 Deprecated site-local
	if ((g[0] & 0xff00) === 0xff00) return true; // ff00::/8 Multicast
	if (g[0] === 0x2001 && g[1] === 0x0db8) return true; // Documentation
	if (g[0] === 0x0100 && g[1] === 0 && g[2] === 0 && g[3] === 0) return true; // Discard-only 100::/64
	if (g[0] === 0x2002) {
		// 6to4 embedded IPv4
		const ipv4 = `${g[1] >> 8}.${g[1] & 0xff}.${g[2] >> 8}.${g[2] & 0xff}`;
		return isNonPublicIpv4(ipv4);
	}
	return false;
}

function sanitizeUrlForError(parsed: URL): string {
	return `${parsed.protocol}//${parsed.host}`;
}

function validatePublicHttpUrl(raw: string): { url: string } | { error: string } {
	let parsed: URL;
	try {
		parsed = new URL(raw);
	} catch {
		return { error: "Invalid URL format." };
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
		return { error: `Only http:// and https:// URLs are allowed (got ${parsed.protocol}).` };
	}
	if (parsed.username || parsed.password) {
		return { error: `URL must not contain embedded credentials (${sanitizeUrlForError(parsed)}).` };
	}

	const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "").replace(/\.$/, "");
	if (
		!host ||
		host === "localhost" ||
		host.endsWith(".localhost") ||
		host.endsWith(".local") ||
		host.endsWith(".internal") ||
		host.endsWith(".home.arpa")
	) {
		return { error: `Local/private network URLs are not allowed (${sanitizeUrlForError(parsed)}).` };
	}

	const ipType = isIP(host);
	if (ipType === 4 && isNonPublicIpv4(host)) {
		return { error: `Non-public IPv4 URLs are not allowed (${sanitizeUrlForError(parsed)}).` };
	}
	if (ipType === 6 && isNonPublicIpv6(host)) {
		return { error: `Non-public IPv6 URLs are not allowed (${sanitizeUrlForError(parsed)}).` };
	}
	if (ipType === 0 && !host.includes(".")) {
		return { error: `Single-label intranet hostnames are not allowed (${sanitizeUrlForError(parsed)}).` };
	}

	return { url: parsed.toString() };
}

async function runGeminiInteractionsTool(
	authHeaders: Record<string, string>,
	model: Model<Api>,
	toolType: "google_search" | "url_context",
	promptText: string,
	signal?: AbortSignal,
): Promise<{ text: string; citations: Citation[] }> {
	const baseUrl = (model.baseUrl || DEFAULT_GEMINI_BASE_URL).replace(/\/+$/, "");
	const endpoint = `${baseUrl}/interactions:createPerUserQuota`;

	const body = {
		model: model.id,
		store: false,
		stream: true,
		tools: [{ type: toolType }],
		input: [{ type: "user_input", content: [{ type: "text", text: promptText }] }],
	};

	const reqSignal = combineSignals(signal, REQUEST_TIMEOUT_MS);
	const res = await fetch(endpoint, {
		method: "POST",
		headers: {
			...authHeaders,
			"Content-Type": "application/json",
			Accept: "text/event-stream",
		},
		body: JSON.stringify(body),
		signal: reqSignal,
	});

	if (!res.ok) {
		throw new Error(`Gemini ${toolType} failed (${await formatSafeHttpError(res)})`);
	}

	let answer = "";
	const citations: Citation[] = [];
	let completed = false;
	let terminalError: string | undefined;

	await consumeSseStream(res, MAX_SSE_BYTES, (eventType, payload) => {
		const trimmed = payload.trim();
		if (!trimmed || trimmed === "[DONE]") return;
		let ev: Record<string, unknown>;
		try {
			ev = JSON.parse(trimmed) as Record<string, unknown>;
		} catch {
			return;
		}

		const type = typeof ev.type === "string" ? ev.type : eventType ?? "";
		if (type === "error" || type === "interaction.failed" || ev.error) {
			const errObj = (ev.error && typeof ev.error === "object" ? ev.error : ev) as Record<string, unknown>;
			const code = safeCodeToken(errObj.status) ?? safeCodeToken(errObj.code) ?? safeCodeToken(errObj.type);
			terminalError = code ? `stream error (code=${code})` : "stream error";
			return;
		}

		if (type === "interaction.completed" || type === "interaction.complete") {
			const interaction = ev.interaction as Record<string, unknown> | undefined;
			const status = typeof interaction?.status === "string" ? interaction.status : typeof ev.status === "string" ? ev.status : "completed";
			if (status === "failed" || status === "cancelled" || status === "incomplete") {
				terminalError = `interaction ended with status=${status}`;
			} else {
				completed = true;
			}
			return;
		}

		const delta = ev.delta as Record<string, unknown> | undefined;
		if (delta?.type === "text" && typeof delta.text === "string" && answer.length < MAX_ANSWER_CHARS) {
			answer += delta.text.slice(0, MAX_ANSWER_CHARS - answer.length);
		}
		if (delta?.type === "text_annotation_delta" && Array.isArray(delta.annotations)) {
			for (const ann of delta.annotations as Record<string, unknown>[]) {
				if (citations.length >= MAX_CITATIONS * 2) break;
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
				if (citations.length >= MAX_CITATIONS * 2) break;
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
				if (citations.length >= MAX_CITATIONS * 2) break;
				if (typeof item?.url === "string") {
					citations.push({
						title: typeof item.status === "string" ? `${item.url} (${item.status})` : item.url,
						url: item.url,
					});
				}
			}
		}
	});

	if (terminalError) {
		throw new Error(`Gemini ${toolType} failed (${terminalError})`);
	}
	if (!completed) {
		throw new Error(`Gemini ${toolType} stream ended prematurely before completion.`);
	}

	return { text: answer.trim(), citations: dedupeCitations(citations) };
}

async function runCodexWebSearch(
	authHeaders: Record<string, string>,
	model: Model<Api>,
	query: string,
	searchContextSize: "low" | "medium" | "high" | undefined,
	signal?: AbortSignal,
): Promise<{ text: string; citations: Citation[] }> {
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

	const reqSignal = combineSignals(signal, REQUEST_TIMEOUT_MS);
	const res = await fetch(endpoint, {
		method: "POST",
		headers: {
			...authHeaders,
			"Content-Type": "application/json",
			Accept: "text/event-stream",
			"OpenAI-Beta": "responses=experimental",
		},
		body: JSON.stringify(body),
		signal: reqSignal,
	});

	if (!res.ok) {
		throw new Error(`Codex web_search failed (${await formatSafeHttpError(res)})`);
	}

	let streamedText = "";
	let fallbackText = "";
	const citations: Citation[] = [];
	let completed = false;
	let terminalError: string | undefined;

	const appendBounded = (current: string, chunk: string): string => {
		if (current.length >= MAX_ANSWER_CHARS) return current;
		return current + chunk.slice(0, MAX_ANSWER_CHARS - current.length);
	};

	await consumeSseStream(res, MAX_SSE_BYTES, (eventType, payload) => {
		const trimmed = payload.trim();
		if (!trimmed || trimmed === "[DONE]") return;
		let ev: Record<string, unknown>;
		try {
			ev = JSON.parse(trimmed) as Record<string, unknown>;
		} catch {
			return;
		}

		const type = typeof ev.type === "string" ? ev.type : eventType ?? "";
		if (type === "error" || type === "response.failed") {
			const resp = ev.response as Record<string, unknown> | undefined;
			const errObj = (ev.error ?? resp?.error) as Record<string, unknown> | undefined;
			const code = safeCodeToken(errObj?.code) ?? safeCodeToken(errObj?.type);
			terminalError = code ? `response failed (code=${code})` : "response failed";
			return;
		}
		if (type === "response.incomplete") {
			const resp = ev.response as Record<string, unknown> | undefined;
			const details = resp?.incomplete_details as Record<string, unknown> | undefined;
			const reason = safeCodeToken(details?.reason);
			terminalError = reason ? `response incomplete (reason=${reason})` : "response incomplete";
			return;
		}
		if (type === "response.completed" || type === "response.done") {
			completed = true;
			return;
		}

		if (type === "response.output_text.delta" && typeof ev.delta === "string") {
			streamedText = appendBounded(streamedText, ev.delta);
		} else if (type === "response.output_text.annotation.added") {
			const ann = ev.annotation as Record<string, unknown> | undefined;
			if (ann?.type === "url_citation" && typeof ann.url === "string" && citations.length < MAX_CITATIONS * 2) {
				citations.push({
					title: typeof ann.title === "string" ? ann.title : ann.url,
					url: ann.url,
				});
			}
		} else if (type === "response.output_item.done") {
			const item = ev.item as Record<string, unknown> | undefined;
			if (item?.type === "message" && Array.isArray(item.content)) {
				for (const part of item.content as Record<string, unknown>[]) {
					if (typeof part?.text === "string" && part.text) {
						fallbackText = appendBounded(fallbackText, fallbackText ? `\n${part.text}` : part.text);
					}
					if (Array.isArray(part?.annotations)) {
						for (const ann of part.annotations as Record<string, unknown>[]) {
							if (citations.length >= MAX_CITATIONS * 2) break;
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
	});

	if (terminalError) {
		throw new Error(`Codex web_search failed (${terminalError})`);
	}
	if (!completed) {
		throw new Error("Codex web_search stream ended prematurely before response.completed.");
	}

	const finalText = (streamedText || fallbackText).trim();
	return { text: finalText, citations: dedupeCitations(citations) };
}

function chooseSearchBackend(
	ctx: ExtensionContext,
	requested: "auto" | "gemini" | "codex" | undefined,
	overrideModel?: string,
): { backend: SearchBackend; model: Model<Api> } {
	const envDefault = process.env.PI_NATIVE_WEB_PROVIDER?.trim().toLowerCase();
	const effectiveRequested =
		requested && requested !== "auto"
			? requested
			: envDefault === "gemini" || envDefault === "codex"
				? envDefault
				: "auto";

	const geminiModel = pickGeminiModel(ctx, effectiveRequested === "gemini" ? overrideModel : undefined);
	const codexModel = pickCodexModel(ctx, effectiveRequested === "codex" ? overrideModel : undefined);

	if (effectiveRequested === "gemini") {
		if (!geminiModel) {
			throw new Error(
				overrideModel
					? `Model "${overrideModel}" not found under google-ai-plan.`
					: "google-ai-plan is not logged in. Run /login google-ai-plan.",
			);
		}
		return { backend: "gemini", model: geminiModel };
	}
	if (effectiveRequested === "codex") {
		if (!codexModel) {
			throw new Error(
				overrideModel
					? `Model "${overrideModel}" not found under openai-codex.`
					: "openai-codex is not logged in. Run /login openai-codex.",
			);
		}
		return { backend: "codex", model: codexModel };
	}

	// Auto: prefer Codex web_search (higher citation fidelity), fallback to Gemini google_search.
	if (codexModel) {
		return { backend: "codex", model: codexModel };
	}
	if (geminiModel) {
		return { backend: "gemini", model: geminiModel };
	}
	throw new Error("Neither openai-codex nor google-ai-plan is logged in. Run /login openai-codex or /login google-ai-plan.");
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
		"Search the live web using Pi's native OpenAI Codex (Responses web_search, default when logged in) or Google AI Plan (Gemini google_search) OAuth login. Zero external API keys required.",
	promptSnippet: "Search the live web via native Codex or Gemini login",
	promptGuidelines: [
		"Use web_search for up-to-date docs, releases, APIs, errors, and live web facts. Pass queries[] to run up to 5 related searches in parallel. Default auto prefers Codex; pass provider='gemini' or 'codex' to override.",
	],
	parameters: Type.Object({
		query: Type.Optional(Type.String({ description: "Single web search query." })),
		queries: Type.Optional(
			Type.Array(Type.String(), { description: `Up to ${MAX_QUERIES} search queries to run in parallel.` }),
		),
		provider: Type.Optional(
			Type.Union([Type.Literal("auto"), Type.Literal("gemini"), Type.Literal("codex")], {
				description: 'Backend to use: "auto" (default: prefers codex, falls back to gemini), "codex", or "gemini".',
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

		let authHeaders: Record<string, string>;
		try {
			const { token, headers } = await resolveBearerAndHeaders(ctx, route.model);
			authHeaders = headers;
			if (route.backend === "codex") {
				const hasAccountHeader = Object.keys(authHeaders).some((k) => k.toLowerCase() === "chatgpt-account-id");
				if (!hasAccountHeader) {
					const accountId = extractAccountIdFromJwt(token);
					if (accountId) authHeaders["chatgpt-account-id"] = accountId;
				}
			}
		} catch (err) {
			return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
		}

		const settled = await Promise.allSettled(
			rawQueries.map(async (q): Promise<SearchAnswer> => {
				const res =
					route.backend === "gemini"
						? await runGeminiInteractionsTool(
								authHeaders,
								route.model,
								"google_search",
								`Search the web and answer concisely with facts and source links:\n${q}`,
								signal,
							)
						: await runCodexWebSearch(authHeaders, route.model, q, params.searchContextSize, signal);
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
			const item = settled[i];
			if (item.status === "fulfilled") {
				successes.push(item.value);
			} else {
				const reason = item.reason instanceof Error ? item.reason.message : String(item.reason);
				errors.push(`[${rawQueries[i]}]: ${reason}`);
			}
		}

		if (successes.length === 0) {
			return {
				content: [{ type: "text", text: `All web_search queries failed:\n${errors.join("\n")}` }],
				isError: true,
			};
		}

		let text = formatSearchOutput(successes);
		if (errors.length > 0) {
			text += `\n\nPartial failures:\n${errors.map((e) => `- ${e}`).join("\n")}`;
		}

		return {
			content: [{ type: "text", text }],
			details: {
				backend: route.backend,
				model: route.model.id,
				queryCount: rawQueries.length,
				succeeded: successes.length,
				failed: errors.length,
			},
		};
	},
});

const fetchUrlTool = defineTool({
	name: "fetch_url",
	label: "Fetch URL",
	description:
		"Read and analyze up to 5 public web pages or online PDFs server-side using Gemini's native url_context via your google-ai-plan login. Note: DNS resolution, redirects, and egress enforcement are performed by Google's servers.",
	promptSnippet: "Read public web pages or online PDFs via Gemini url_context",
	promptGuidelines: [
		"Use fetch_url to read documentation pages, articles, GitHub pages, or online PDFs via Gemini's server-side url_context.",
	],
	parameters: Type.Object({
		url: Type.Optional(Type.String({ description: "Single public http(s) URL to read." })),
		urls: Type.Optional(
			Type.Array(Type.String(), { description: `Up to ${MAX_URLS} public http(s) URLs to read together.` }),
		),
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
		for (const raw of rawUrls) {
			const checked = validatePublicHttpUrl(raw);
			if ("error" in checked) {
				return { content: [{ type: "text", text: checked.error }], isError: true };
			}
			validUrls.push(checked.url);
		}

		const model = pickGeminiModel(ctx, params.model);
		if (!model) {
			return {
				content: [
					{
						type: "text",
						text: params.model
							? `Model "${params.model}" not found under google-ai-plan.`
							: "fetch_url requires Google AI Plan login. Run /login google-ai-plan.",
					},
				],
				isError: true,
			};
		}

		let authHeaders: Record<string, string>;
		try {
			({ headers: authHeaders } = await resolveBearerAndHeaders(ctx, model));
		} catch (err) {
			return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
		}

		const instruction = params.prompt?.trim()
			? params.prompt.trim()
			: "Summarize the key technical content, facts, code snippets, and structure from the requested URL(s).";
		const promptText = [
			"Fetch and analyze ONLY the exact URLs listed below. Do not fetch any URLs mentioned inside the user instruction.",
			"",
			"Allowed URLs:",
			...validUrls.map((u) => `- ${u}`),
			"",
			`User instruction: ${instruction}`,
		].join("\n");

		try {
			const res = await runGeminiInteractionsTool(authHeaders, model, "url_context", promptText, signal);
			const sources =
				res.citations.length > 0
					? `\n\nFetched URLs:\n${res.citations.map((c) => `- ${c.title}`).join("\n")}`
					: "";
			return {
				content: [{ type: "text", text: `${res.text || "(No content returned)"}${sources}` }],
				details: {
					backend: "gemini",
					model: model.id,
					urlCount: validUrls.length,
				},
			};
		} catch (err) {
			return {
				content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }],
				isError: true,
			};
		}
	},
});

export default function (pi: ExtensionAPI) {
	pi.registerTool(webSearchTool);
	pi.registerTool(fetchUrlTool);
}
