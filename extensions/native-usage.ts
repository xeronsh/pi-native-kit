import type { Api, Model } from "@earendil-works/pi-ai";
import { defineTool, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

interface CodexWindow {
	used_percent?: number;
	limit_window_seconds?: number;
	reset_after_seconds?: number;
	reset_at?: number;
}

interface CodexUsageResponse {
	plan_type?: string;
	rate_limit?: {
		allowed?: boolean;
		limit_reached?: boolean;
		primary_window?: CodexWindow | null;
		secondary_window?: CodexWindow | null;
	} | null;
	additional_rate_limits?: Array<{
		limit_name?: string;
		rate_limit?: {
			primary_window?: CodexWindow | null;
			secondary_window?: CodexWindow | null;
		} | null;
	}> | null;
	credits?: {
		has_credits?: boolean;
		unlimited?: boolean;
		balance?: string;
	} | null;
	rate_limit_reset_credits?: {
		available_count?: number;
	} | null;
}

interface SessionCacheStats {
	turns: number;
	inputTokens: number;
	cacheReadTokens: number;
	cacheWriteTokens: number;
	outputTokens: number;
	totalPromptTokens: number;
	hitRatePct: number | null;
	warmCount: number;
}

const CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage";
const REQUEST_TIMEOUT_MS = 15_000;
const REPORT_DEADLINE_MS = 20_000;
const STATUS_CACHE_MS = 60_000;
const MAX_HTTP_BODY_BYTES = 2 * 1024 * 1024;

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

function formatDuration(seconds: number | undefined): string {
	if (seconds === undefined || !Number.isFinite(seconds) || seconds <= 0) return "now";
	const totalMin = Math.ceil(seconds / 60);
	const days = Math.floor(totalMin / (60 * 24));
	const hours = Math.floor((totalMin % (60 * 24)) / 60);
	const mins = totalMin % 60;
	if (days > 0) return `${days}d${hours}h`;
	if (hours > 0) return `${hours}h${mins}m`;
	return `${mins}m`;
}

function formatWindowLabel(seconds: number | undefined): string {
	if (!seconds || !Number.isFinite(seconds)) return "window";
	if (seconds <= 21_600) return `${Math.round(seconds / 3600)}h`;
	if (seconds <= 90_000) return "24h";
	return `${Math.round(seconds / 86_400)}d`;
}

function formatResetAt(epochSec: number | undefined): string {
	if (!epochSec || !Number.isFinite(epochSec)) return "";
	const d = new Date(epochSec * 1000);
	const mm = String(d.getMonth() + 1).padStart(2, "0");
	const dd = String(d.getDate()).padStart(2, "0");
	const hh = String(d.getHours()).padStart(2, "0");
	const mi = String(d.getMinutes()).padStart(2, "0");
	return `${mm}/${dd} ${hh}:${mi}`;
}

function formatProgressBar(remainingPct: number, width = 12): string {
	const clamped = Math.max(0, Math.min(100, remainingPct));
	const filled = Math.round((clamped / 100) * width);
	return "█".repeat(filled) + "░".repeat(width - filled);
}

function formatTokens(n: number): string {
	if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
	if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
	return String(n);
}

function formatPct(pct: number): string {
	return pct >= 99.95 ? "100%" : `${pct.toFixed(1)}%`;
}

function safeCodeToken(val: unknown): string | undefined {
	if (typeof val === "number" && Number.isFinite(val)) return String(val);
	if (typeof val === "string" && /^[a-zA-Z0-9_.-]{1,64}$/.test(val.trim())) return val.trim();
	return undefined;
}

async function readBoundedHttpText(res: Response, maxBytes: number): Promise<string> {
	if (!res.body) return "";
	const reader = res.body.getReader();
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
				throw new Error("Upstream response exceeded size limit.");
			}
			out += decoder.decode(value, { stream: true });
		}
		out += decoder.decode();
		return out;
	} finally {
		reader.releaseLock();
	}
}

async function formatSafeHttpError(res: Response): Promise<string> {
	const parts: string[] = [`HTTP ${res.status}`];
	const reqId = safeCodeToken(res.headers.get("x-request-id") ?? res.headers.get("request-id"));
	try {
		const raw = await readBoundedHttpText(res, 64 * 1024);
		const parsed = JSON.parse(raw) as Record<string, unknown>;
		const errObj = (parsed.error && typeof parsed.error === "object" ? parsed.error : parsed) as Record<string, unknown>;
		const code = safeCodeToken(errObj.status) ?? safeCodeToken(errObj.code) ?? safeCodeToken(errObj.type);
		if (code) parts.push(`code=${code}`);
	} catch {
		await res.body?.cancel().catch(() => {});
	}
	if (reqId) parts.push(`req=${reqId}`);
	return parts.join(" ");
}

function combineDeadlineSignal(signal: AbortSignal | undefined, timeoutMs: number): AbortSignal {
	const timeout = AbortSignal.timeout(timeoutMs);
	return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

function computeSessionCacheStats(ctx: ExtensionContext): SessionCacheStats {
	const stats: SessionCacheStats = {
		turns: 0,
		inputTokens: 0,
		cacheReadTokens: 0,
		cacheWriteTokens: 0,
		outputTokens: 0,
		totalPromptTokens: 0,
		hitRatePct: null,
		warmCount: 0,
	};

	const branch = ctx.sessionManager?.getBranch?.() ?? [];
	for (const rawEntry of branch) {
		const entry = rawEntry as Record<string, unknown>;
		if (entry.type === "usage" && entry.kind === "cache_warm") {
			stats.warmCount += 1;
			continue;
		}
		if (entry.type !== "message") continue;
		const msg = entry.message as Record<string, unknown> | undefined;
		if (!msg || msg.role !== "assistant") continue;
		const usage = msg.usage as Record<string, unknown> | undefined;
		if (!usage) continue;

		const inp = typeof usage.input === "number" ? usage.input : 0;
		const cr = typeof usage.cacheRead === "number" ? usage.cacheRead : 0;
		const cw = typeof usage.cacheWrite === "number" ? usage.cacheWrite : 0;
		const out = typeof usage.output === "number" ? usage.output : 0;
		const prompt = inp + cr + cw;
		if (prompt <= 0) continue;

		stats.turns += 1;
		stats.inputTokens += inp;
		stats.cacheReadTokens += cr;
		stats.cacheWriteTokens += cw;
		stats.outputTokens += out;
		stats.totalPromptTokens += prompt;
	}

	if (stats.totalPromptTokens > 0) {
		stats.hitRatePct = (stats.cacheReadTokens / stats.totalPromptTokens) * 100;
	}
	return stats;
}

function summarizeCodexDetails(d: CodexUsageResponse): Record<string, unknown> {
	const summarizeWindow = (w: CodexWindow | null | undefined) => {
		if (!w || typeof w.used_percent !== "number") return undefined;
		return {
			label: formatWindowLabel(w.limit_window_seconds),
			remainingPct: Math.max(0, 100 - w.used_percent),
			resetAfterSeconds: w.reset_after_seconds,
			resetAt: w.reset_at,
		};
	};
	return {
		plan: d.plan_type ?? "unknown",
		limitReached: Boolean(d.rate_limit?.limit_reached),
		primary: summarizeWindow(d.rate_limit?.primary_window),
		secondary: summarizeWindow(d.rate_limit?.secondary_window),
		resetCredits: d.rate_limit_reset_credits?.available_count,
	};
}

function formatSessionCacheSection(cache: SessionCacheStats): string {
	const lines: string[] = ["## Session Cache"];
	if (cache.turns === 0 || cache.hitRatePct === null) {
		lines.push("- Hit rate: -- (no completed turns in this session yet)");
		return lines.join("\n");
	}
	const warmSuffix = cache.warmCount > 0 ? ` · warms ${cache.warmCount}` : "";
	lines.push(
		`- Hit rate: ${formatProgressBar(cache.hitRatePct)} ${formatPct(cache.hitRatePct)} (read ${formatTokens(cache.cacheReadTokens)} / prompt ${formatTokens(cache.totalPromptTokens)} · ${cache.turns} turns${warmSuffix})`,
	);
	return lines.join("\n");
}

function formatCodexSection(res: { ok: true; data: CodexUsageResponse } | { ok: false; error: string }): string {
	if (!res.ok) return `## OpenAI Codex\n- Status: ${res.error}`;

	const d = res.data;
	const lines: string[] = [`## OpenAI Codex (plan: ${d.plan_type ?? "unknown"})`];

	const windows: CodexWindow[] = [];
	if (d.rate_limit?.primary_window) windows.push(d.rate_limit.primary_window);
	if (d.rate_limit?.secondary_window) windows.push(d.rate_limit.secondary_window);

	for (const w of windows) {
		const label = formatWindowLabel(w.limit_window_seconds).padEnd(3);
		const used = typeof w.used_percent === "number" ? w.used_percent : 0;
		const left = Math.max(0, 100 - used);
		const resetIn = formatDuration(w.reset_after_seconds);
		const resetAt = formatResetAt(w.reset_at);
		lines.push(`- ${label} ${formatProgressBar(left)} ${left}% left (used ${used}%) · resets in ${resetIn}${resetAt ? ` (${resetAt})` : ""}`);
	}

	if (Array.isArray(d.additional_rate_limits) && d.additional_rate_limits.length > 0) {
		for (const extra of d.additional_rate_limits) {
			const name = extra.limit_name || "extra";
			const w = extra.rate_limit?.primary_window;
			if (!w) continue;
			const used = typeof w.used_percent === "number" ? w.used_percent : 0;
			const left = Math.max(0, 100 - used);
			lines.push(`- ${name} (${formatWindowLabel(w.limit_window_seconds)}): ${left}% left · resets in ${formatDuration(w.reset_after_seconds)}`);
		}
	}

	const extras: string[] = [];
	if (d.rate_limit?.limit_reached) extras.push("LIMIT REACHED");
	if (typeof d.rate_limit_reset_credits?.available_count === "number") {
		extras.push(`resets available: ${d.rate_limit_reset_credits.available_count}`);
	}
	if (d.credits?.unlimited) {
		extras.push("credits: unlimited");
	} else if (d.credits?.has_credits && d.credits.balance) {
		extras.push(`credits: ${d.credits.balance}`);
	}
	if (extras.length > 0) lines.push(`- Info: ${extras.join(" · ")}`);

	return lines.join("\n");
}

function buildCompactStatus(codex: CodexUsageResponse | null, cache: SessionCacheStats): string | undefined {
	const segments: string[] = [];

	if (codex) {
		const parts: string[] = [];
		const p = codex.rate_limit?.primary_window;
		const s = codex.rate_limit?.secondary_window;
		if (p && typeof p.used_percent === "number") {
			parts.push(`${formatWindowLabel(p.limit_window_seconds)} ${Math.max(0, 100 - p.used_percent)}%`);
		}
		if (s && typeof s.used_percent === "number") {
			parts.push(`${formatWindowLabel(s.limit_window_seconds)} ${Math.max(0, 100 - s.used_percent)}%`);
		}
		if (parts.length > 0) segments.push(`Codex ${parts.join("·")}`);
	}

	if (cache.turns > 0 && cache.hitRatePct !== null) {
		segments.push(`Cache ${formatPct(cache.hitRatePct)}`);
	} else {
		segments.push("Cache --");
	}

	return segments.length > 0 ? segments.join(" | ") : undefined;
}

export default function (pi: ExtensionAPI) {
	// Per-extension-instance state (isolated across sessions/reloads).
	let codexCache: { accountKey: string; at: number; data: CodexUsageResponse } | null = null;
	let codexInFlight: {
		accountKey: string;
		promise: Promise<{ ok: true; data: CodexUsageResponse } | { ok: false; error: string }>;
	} | null = null;

	let activeController: AbortController | null = null;
	let generation = 0;

	const cancelBackgroundWork = () => {
		generation += 1;
		if (activeController) {
			activeController.abort();
			activeController = null;
		}
	};

	async function fetchCodexUsage(
		ctx: ExtensionContext,
		force = false,
		signal?: AbortSignal,
	): Promise<{ ok: true; data: CodexUsageResponse } | { ok: false; error: string }> {
		const models = getAvailableProviderModels(ctx, "openai-codex");
		if (models.length === 0) {
			codexCache = null;
			return { ok: false, error: "Not logged in to openai-codex (run /login openai-codex)." };
		}

		const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(models[0]);
		if (!resolved.ok) {
			codexCache = null;
			return { ok: false, error: "Not authenticated for openai-codex (token missing or refresh failed). Run /login openai-codex." };
		}

		const headers: Record<string, string> = { ...(resolved.headers ?? {}), Accept: "application/json" };
		const authKey = Object.keys(headers).find((k) => k.toLowerCase() === "authorization");
		let token = resolved.apiKey ?? "";
		if (!token && authKey) token = headers[authKey].replace(/^Bearer\s+/i, "");
		if (!token && !authKey) {
			codexCache = null;
			return { ok: false, error: "Missing credentials for openai-codex. Run /login openai-codex." };
		}
		if (!authKey && token) headers.Authorization = `Bearer ${token}`;

		let accountId = Object.entries(headers).find(([k]) => k.toLowerCase() === "chatgpt-account-id")?.[1];
		if (!accountId) {
			accountId = extractAccountIdFromJwt(token);
			if (accountId) headers["ChatGPT-Account-Id"] = accountId;
		}
		const accountKey = accountId || "default";

		if (!force && codexCache && codexCache.accountKey === accountKey && Date.now() - codexCache.at < STATUS_CACHE_MS) {
			return { ok: true, data: codexCache.data };
		}
		if (!force && codexInFlight && codexInFlight.accountKey === accountKey) {
			return codexInFlight.promise;
		}

		const reqGen = generation;
		const reqSignal = combineDeadlineSignal(signal, REQUEST_TIMEOUT_MS);

		const run = (async (): Promise<{ ok: true; data: CodexUsageResponse } | { ok: false; error: string }> => {
			try {
				const res = await fetch(CODEX_USAGE_URL, { method: "GET", headers, signal: reqSignal });
				if (!res.ok) {
					return { ok: false, error: await formatSafeHttpError(res) };
				}
				const text = await readBoundedHttpText(res, MAX_HTTP_BODY_BYTES);
				const data = JSON.parse(text) as CodexUsageResponse;
				if (reqGen === generation) {
					codexCache = { accountKey, at: Date.now(), data };
				}
				return { ok: true, data };
			} catch (err) {
				return { ok: false, error: err instanceof Error ? err.message : "Codex usage request failed" };
			} finally {
				if (codexInFlight?.promise === run) codexInFlight = null;
			}
		})();

		if (!force) codexInFlight = { accountKey, promise: run };
		return run;
	}

	async function buildUsageReport(
		ctx: ExtensionContext,
		force: boolean,
		signal?: AbortSignal,
	): Promise<{ text: string; details: Record<string, unknown> }> {
		const reportSignal = combineDeadlineSignal(signal, REPORT_DEADLINE_MS);
		const cacheStats = computeSessionCacheStats(ctx);
		const codexRes = await fetchCodexUsage(ctx, force, reportSignal);

		const sections: string[] = [formatSessionCacheSection(cacheStats), formatCodexSection(codexRes)];
		const details: Record<string, unknown> = {
			sessionCache: cacheStats,
			codex: codexRes.ok ? summarizeCodexDetails(codexRes.data) : { error: codexRes.error },
		};

		return { text: sections.join("\n\n"), details };
	}

	const renderFooterStatus = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		const cache = computeSessionCacheStats(ctx);
		const compact = buildCompactStatus(codexCache?.data ?? null, cache);
		if (compact) ctx.ui.setStatus("native-usage", compact);
	};

	const refreshFooterQuotas = async (ctx: ExtensionContext, force = false) => {
		if (!ctx.hasUI) return;
		renderFooterStatus(ctx);

		const reqGen = generation;
		if (!activeController || activeController.signal.aborted) {
			activeController = new AbortController();
		}
		const signal = activeController.signal;

		const hasCodex = getAvailableProviderModels(ctx, "openai-codex").length > 0;
		if (!hasCodex) {
			codexCache = null;
			return;
		}

		await Promise.allSettled([fetchCodexUsage(ctx, force, signal)]);

		if (reqGen === generation && !signal.aborted) {
			renderFooterStatus(ctx);
		}
	};

	const checkUsageTool = defineTool({
		name: "check_usage",
		label: "Check Codex Usage",
		description: "Check live OpenAI Codex quota (5h/7d) and current session prompt cache hit rate.",
		promptSnippet: "Check Codex quota and session cache hit rate",
		parameters: Type.Object({}),

		async execute(_toolCallId, _params, signal, _onUpdate, ctx) {
			const report = await buildUsageReport(ctx, true, signal);
			return {
				content: [{ type: "text", text: report.text }],
				details: report.details,
			};
		},
	});

	pi.registerTool(checkUsageTool);

	pi.registerCommand("usage", {
		description: "Show live OpenAI Codex quota and session cache hit rate",
		handler: async (_args, ctx) => {
			const report = await buildUsageReport(ctx, true);
			if (ctx.hasUI) {
				ctx.ui.notify(report.text, "info");
				renderFooterStatus(ctx);
			}
		},
	});

	pi.on("session_start", (_event, ctx) => {
		cancelBackgroundWork();
		void refreshFooterQuotas(ctx, false);
	});

	pi.on("session_tree", (_event, ctx) => {
		renderFooterStatus(ctx);
	});

	pi.on("message_end", (event, ctx) => {
		const msg = (event as { message?: { role?: string } }).message;
		if (msg?.role === "assistant") {
			renderFooterStatus(ctx);
		}
	});

	pi.on("agent_settled", (_event, ctx) => {
		void refreshFooterQuotas(ctx, false);
	});

	pi.on("session_shutdown", () => {
		cancelBackgroundWork();
		codexCache = null;
		codexInFlight = null;
	});
}
