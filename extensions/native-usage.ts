import { readdir, readFile, stat } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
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

interface LocalUsageWindow {
	requests: number;
	inputTokens: number;
	outputTokens: number;
	cacheReadTokens: number;
	byModel: Record<string, { requests: number; totalTokens: number }>;
}

interface LocalProviderUsage {
	h5: LocalUsageWindow;
	h24: LocalUsageWindow;
	d7: LocalUsageWindow;
}

const CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage";
const REQUEST_TIMEOUT_MS = 15_000;
const STATUS_CACHE_MS = 60_000;
const MAX_SESSION_FILES_TO_SCAN = 200;

let lastCodexFetchAt = 0;
let lastCodexData: CodexUsageResponse | null = null;
let lastGeminiRateLimit: { at: number; retryAfterSec?: number; status: number } | null = null;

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

function getAgentDir(): string {
	return process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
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

function emptyWindow(): LocalUsageWindow {
	return { requests: 0, inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, byModel: {} };
}

async function fetchCodexUsage(
	ctx: ExtensionContext,
	force = false,
	signal?: AbortSignal,
): Promise<{ ok: true; data: CodexUsageResponse } | { ok: false; error: string }> {
	if (!force && lastCodexData && Date.now() - lastCodexFetchAt < STATUS_CACHE_MS) {
		return { ok: true, data: lastCodexData };
	}

	const models = getAvailableProviderModels(ctx, "openai-codex");
	if (models.length === 0) {
		return { ok: false, error: "Not logged in to openai-codex (run /login openai-codex)." };
	}

	const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(models[0]);
	if (!resolved.ok) {
		return { ok: false, error: resolved.error || "No active openai-codex credentials." };
	}

	const headers: Record<string, string> = { ...(resolved.headers ?? {}), Accept: "application/json" };
	const authKey = Object.keys(headers).find((k) => k.toLowerCase() === "authorization");
	let token = resolved.apiKey ?? "";
	if (!token && authKey) token = headers[authKey].replace(/^Bearer\s+/i, "");
	if (!authKey && token) headers.Authorization = `Bearer ${token}`;
	if (!Object.keys(headers).some((k) => k.toLowerCase() === "chatgpt-account-id")) {
		const accountId = extractAccountIdFromJwt(token);
		if (accountId) headers["ChatGPT-Account-Id"] = accountId;
	}

	const timeout = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
	const reqSignal = signal ? AbortSignal.any([signal, timeout]) : timeout;

	try {
		const res = await fetch(CODEX_USAGE_URL, { method: "GET", headers, signal: reqSignal });
		const text = await res.text();
		if (!res.ok) {
			return { ok: false, error: `HTTP ${res.status}: ${text.replace(/\s+/g, " ").trim().slice(0, 200)}` };
		}
		const data = JSON.parse(text) as CodexUsageResponse;
		lastCodexData = data;
		lastCodexFetchAt = Date.now();
		return { ok: true, data };
	} catch (err) {
		return { ok: false, error: err instanceof Error ? err.message : String(err) };
	}
}

async function scanLocalProviderUsage(provider: string): Promise<LocalProviderUsage> {
	const result: LocalProviderUsage = { h5: emptyWindow(), h24: emptyWindow(), d7: emptyWindow() };
	const sessionsRoot = join(getAgentDir(), "sessions");
	const now = Date.now();
	const cutoff7d = now - 7 * 86_400_000;
	const cutoff24h = now - 86_400_000;
	const cutoff5h = now - 5 * 3_600_000;

	const jsonlFiles: Array<{ path: string; mtimeMs: number }> = [];
	try {
		const projectDirs = await readdir(sessionsRoot, { withFileTypes: true });
		for (const dir of projectDirs) {
			if (!dir.isDirectory()) continue;
			const dirPath = join(sessionsRoot, dir.name);
			let entries;
			try {
				entries = await readdir(dirPath, { withFileTypes: true });
			} catch {
				continue;
			}
			for (const entry of entries) {
				if (!entry.isFile() || !entry.name.endsWith(".jsonl")) continue;
				const full = join(dirPath, entry.name);
				try {
					const st = await stat(full);
					if (st.mtimeMs >= cutoff7d) {
						jsonlFiles.push({ path: full, mtimeMs: st.mtimeMs });
					}
				} catch {
					// Skip unreadable file
				}
			}
		}
	} catch {
		return result;
	}

	jsonlFiles.sort((a, b) => b.mtimeMs - a.mtimeMs);
	const targets = jsonlFiles.slice(0, MAX_SESSION_FILES_TO_SCAN);

	const addToWindow = (win: LocalUsageWindow, model: string, inp: number, out: number, cacheR: number) => {
		win.requests += 1;
		win.inputTokens += inp;
		win.outputTokens += out;
		win.cacheReadTokens += cacheR;
		const m = win.byModel[model] ?? { requests: 0, totalTokens: 0 };
		m.requests += 1;
		m.totalTokens += inp + out + cacheR;
		win.byModel[model] = m;
	};

	for (const file of targets) {
		let content: string;
		try {
			content = await readFile(file.path, "utf8");
		} catch {
			continue;
		}
		for (const line of content.split("\n")) {
			if (!line || !line.includes(provider)) continue;
			try {
				const entry = JSON.parse(line) as Record<string, unknown>;
				const msg = entry.message as Record<string, unknown> | undefined;
				if (!msg || msg.role !== "assistant" || msg.provider !== provider) continue;

				const tsRaw = msg.timestamp ?? entry.timestamp;
				const ts = typeof tsRaw === "number" ? tsRaw : typeof tsRaw === "string" ? Date.parse(tsRaw) : NaN;
				if (!Number.isFinite(ts) || ts < cutoff7d) continue;

				const usage = msg.usage as Record<string, unknown> | undefined;
				const inp = typeof usage?.input === "number" ? usage.input : 0;
				const out = typeof usage?.output === "number" ? usage.output : 0;
				const cacheR = typeof usage?.cacheRead === "number" ? usage.cacheRead : 0;
				const model = typeof msg.model === "string" ? msg.model : "unknown";

				addToWindow(result.d7, model, inp, out, cacheR);
				if (ts >= cutoff24h) addToWindow(result.h24, model, inp, out, cacheR);
				if (ts >= cutoff5h) addToWindow(result.h5, model, inp, out, cacheR);
			} catch {
				// Skip malformed line
			}
		}
	}

	return result;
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

function formatGeminiSection(loggedIn: boolean, local: LocalProviderUsage): string {
	const lines: string[] = [
		`## Google AI Plan / Gemini (${loggedIn ? "logged in" : "not logged in"})`,
		"- Remote quota API: unavailable for `peruserquota` OAuth scope (Google does not expose remaining % via API); showing local Pi usage:",
	];

	const fmtWin = (label: string, w: LocalUsageWindow) => {
		const total = w.inputTokens + w.outputTokens + w.cacheReadTokens;
		return `- ${label}: ${w.requests} reqs · ${formatTokens(total)} total (in ${formatTokens(w.inputTokens)}, cache ${formatTokens(w.cacheReadTokens)}, out ${formatTokens(w.outputTokens)})`;
	};

	lines.push(fmtWin("5h ", local.h5));
	lines.push(fmtWin("24h", local.h24));
	lines.push(fmtWin("7d ", local.d7));

	const modelEntries = Object.entries(local.d7.byModel).sort((a, b) => b[1].requests - a[1].requests);
	if (modelEntries.length > 0) {
		const top = modelEntries
			.slice(0, 5)
			.map(([m, s]) => `${m}: ${s.requests} reqs (${formatTokens(s.totalTokens)})`)
			.join(", ");
		lines.push(`- 7d by model: ${top}`);
	}

	if (lastGeminiRateLimit && Date.now() - lastGeminiRateLimit.at < 3_600_000) {
		const ago = formatDuration(Math.floor((Date.now() - lastGeminiRateLimit.at) / 1000));
		const retry = lastGeminiRateLimit.retryAfterSec ? `, retry-after ${formatDuration(lastGeminiRateLimit.retryAfterSec)}` : "";
		lines.push(`- Recent rate limit: HTTP ${lastGeminiRateLimit.status} (${ago} ago${retry})`);
	}

	return lines.join("\n");
}

function buildCompactStatus(data: CodexUsageResponse): string | undefined {
	const parts: string[] = [];
	const p = data.rate_limit?.primary_window;
	const s = data.rate_limit?.secondary_window;
	if (p && typeof p.used_percent === "number") {
		parts.push(`${formatWindowLabel(p.limit_window_seconds)} ${Math.max(0, 100 - p.used_percent)}%`);
	}
	if (s && typeof s.used_percent === "number") {
		parts.push(`${formatWindowLabel(s.limit_window_seconds)} ${Math.max(0, 100 - s.used_percent)}%`);
	}
	return parts.length > 0 ? `Codex ${parts.join(" · ")}` : undefined;
}

async function buildUsageReport(
	ctx: ExtensionContext,
	provider: "all" | "codex" | "gemini",
	force: boolean,
	signal?: AbortSignal,
): Promise<{ text: string; details: Record<string, unknown> }> {
	const sections: string[] = [];
	const details: Record<string, unknown> = {};

	const wantCodex = provider === "all" || provider === "codex";
	const wantGemini = provider === "all" || provider === "gemini";

	const [codexRes, geminiLocal] = await Promise.all([
		wantCodex ? fetchCodexUsage(ctx, force, signal) : Promise.resolve(null),
		wantGemini ? scanLocalProviderUsage("google-ai-plan") : Promise.resolve(null),
	]);

	if (codexRes) {
		sections.push(formatCodexSection(codexRes));
		details.codex = codexRes.ok ? codexRes.data : { error: codexRes.error };
	}
	if (geminiLocal) {
		const loggedIn = getAvailableProviderModels(ctx, "google-ai-plan").length > 0;
		sections.push(formatGeminiSection(loggedIn, geminiLocal));
		details.gemini = { loggedIn, local: geminiLocal, lastRateLimit: lastGeminiRateLimit };
	}

	return { text: sections.join("\n\n"), details };
}

const checkUsageTool = defineTool({
	name: "check_usage",
	label: "Check Subscription Usage",
	description:
		"Check live OpenAI Codex subscription quota (5h/7d remaining %, reset times, reset credits) and Google AI Plan / Gemini local session usage (5h/24h/7d requests & tokens).",
	promptSnippet: "Check Codex live quota and Gemini usage",
	parameters: Type.Object({
		provider: Type.Optional(
			Type.Union([Type.Literal("all"), Type.Literal("codex"), Type.Literal("gemini")], {
				description: 'Which subscription to query (default: "all").',
			}),
		),
	}),

	async execute(_toolCallId, params, signal, _onUpdate, ctx) {
		const report = await buildUsageReport(ctx, params.provider ?? "all", true, signal);
		return {
			content: [{ type: "text", text: report.text }],
			details: report.details,
		};
	},
});

export default function (pi: ExtensionAPI) {
	pi.registerTool(checkUsageTool);

	pi.registerCommand("usage", {
		description: "Show live Codex subscription quota and Gemini local usage",
		handler: async (args, ctx) => {
			const arg = (args ?? "").trim().toLowerCase();
			const provider: "all" | "codex" | "gemini" =
				arg === "codex" ? "codex" : arg === "gemini" ? "gemini" : "all";
			const report = await buildUsageReport(ctx, provider, true);
			if (ctx.hasUI) {
				ctx.ui.notify(report.text, "info");
				if (lastCodexData) {
					const compact = buildCompactStatus(lastCodexData);
					if (compact) ctx.ui.setStatus("native-usage", compact);
				}
			}
		},
	});

	const refreshFooterStatus = async (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		const codexModels = getAvailableProviderModels(ctx, "openai-codex");
		if (codexModels.length === 0) return;
		const res = await fetchCodexUsage(ctx, false);
		if (res.ok) {
			const compact = buildCompactStatus(res.data);
			if (compact) ctx.ui.setStatus("native-usage", compact);
		}
	};

	pi.on("session_start", (_event, ctx) => {
		void refreshFooterStatus(ctx);
	});

	pi.on("agent_end", (_event, ctx) => {
		if (ctx.model?.provider === "openai-codex") {
			void refreshFooterStatus(ctx);
		}
	});

	pi.on("after_provider_response", (event, ctx) => {
		if (ctx.model?.provider === "google-ai-plan" && event.status === 429) {
			const ra = event.headers?.["retry-after"];
			const retryAfterSec = ra ? Number(ra) : undefined;
			lastGeminiRateLimit = {
				at: Date.now(),
				status: event.status,
				...(Number.isFinite(retryAfterSec) ? { retryAfterSec } : {}),
			};
		}
	});
}
