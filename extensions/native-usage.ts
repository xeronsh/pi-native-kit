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

interface AntigravityPoolQuota {
	label: string;
	shortLabel: string;
	remainingPct: number;
	resetAtMs?: number;
	modelCount: number;
}

interface AntigravityUsageData {
	tier: string;
	email?: string;
	source: string;
	pools: AntigravityPoolQuota[];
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

interface LocalUsageWindow {
	requests: number;
	inputTokens: number;
	outputTokens: number;
	cacheReadTokens: number;
	cacheWriteTokens: number;
	byModel: Record<string, { requests: number; totalTokens: number }>;
}

interface LocalProviderUsage {
	h5: LocalUsageWindow;
	h24: LocalUsageWindow;
	d7: LocalUsageWindow;
}

const CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage";
const ANTIGRAVITY_API_BASE = "https://daily-cloudcode-pa.googleapis.com";
const ANTIGRAVITY_UA = "antigravity";
const REQUEST_TIMEOUT_MS = 15_000;
const STATUS_CACHE_MS = 60_000;
const TIER_CACHE_MS = 10 * 60_000;
const MAX_SESSION_FILES_TO_SCAN = 200;

let lastCodexFetchAt = 0;
let lastCodexData: CodexUsageResponse | null = null;
let lastAgyFetchAt = 0;
let lastAgyData: AntigravityUsageData | null = null;
let lastAgyTierCache: { at: number; source: string; tier: string; project?: string } | null = null;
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

function formatPct(pct: number): string {
	return pct >= 99.95 ? "100%" : `${pct.toFixed(1)}%`;
}

function emptyWindow(): LocalUsageWindow {
	return { requests: 0, inputTokens: 0, outputTokens: 0, cacheReadTokens: 0, cacheWriteTokens: 0, byModel: {} };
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

interface TokenCandidate {
	path: string;
	source: string;
	mtimeMs: number;
}

async function discoverAntigravityTokenFiles(): Promise<TokenCandidate[]> {
	const home = homedir();
	const found: TokenCandidate[] = [];

	const tryAdd = async (filePath: string, source: string) => {
		try {
			const st = await stat(filePath);
			if (st.isFile()) found.push({ path: filePath, source, mtimeMs: st.mtimeMs });
		} catch {
			// Ignore missing path
		}
	};

	const envPath = process.env.PI_ANTIGRAVITY_TOKEN_FILE?.trim();
	if (envPath) await tryAdd(envPath, "env");

	const t3Root = join(home, ".t3", "userdata", "providers", "antigravity");
	try {
		const dirs = await readdir(t3Root, { withFileTypes: true });
		for (const d of dirs) {
			if (!d.isDirectory()) continue;
			await tryAdd(join(t3Root, d.name, "antigravity-acp", "antigravity-oauth-token"), `t3:${d.name.slice(0, 8)}`);
		}
	} catch {
		// T3 Code not installed or no Antigravity provider
	}

	await tryAdd(join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"), "agy-cli");
	await tryAdd(join(home, ".gemini", "jetski-standalone-oauth-token"), "jetski");

	found.sort((a, b) => b.mtimeMs - a.mtimeMs);
	return found;
}

function extractAntigravityToken(raw: Record<string, unknown>): { access?: string; email?: string } {
	const nested = raw.token && typeof raw.token === "object" ? (raw.token as Record<string, unknown>) : raw;
	const access =
		typeof nested.access_token === "string"
			? nested.access_token
			: typeof nested.accessToken === "string"
				? nested.accessToken
				: typeof raw.token === "string"
					? raw.token
					: undefined;
	const email = typeof raw.id_token_email === "string" ? raw.id_token_email : undefined;
	return { access, email };
}

function classifyAntigravityPool(modelId: string): { key: string; label: string; shortLabel: string } | null {
	const id = modelId.toLowerCase();
	if (id.startsWith("tab_") || id.startsWith("chat_")) return null;
	if (id.includes("gemini")) return { key: "gemini", label: "Gemini", shortLabel: "Gem" };
	if (id.includes("claude") || id.includes("gpt-oss")) return { key: "claude", label: "Claude", shortLabel: "Cl" };
	return { key: "other", label: "Other", shortLabel: "Oth" };
}

async function fetchAntigravityUsage(
	force = false,
	signal?: AbortSignal,
): Promise<{ ok: true; data: AntigravityUsageData } | { ok: false; error: string }> {
	if (!force && lastAgyData && Date.now() - lastAgyFetchAt < STATUS_CACHE_MS) {
		return { ok: true, data: lastAgyData };
	}

	const candidates = await discoverAntigravityTokenFiles();
	if (candidates.length === 0) {
		return {
			ok: false,
			error: "No local Antigravity OAuth token found (sign in via Antigravity CLI / T3 Code, or set PI_ANTIGRAVITY_TOKEN_FILE).",
		};
	}

	let lastError = "No valid Antigravity OAuth token available.";
	for (const cand of candidates) {
		let access: string | undefined;
		let email: string | undefined;
		try {
			const parsed = JSON.parse(await readFile(cand.path, "utf8")) as Record<string, unknown>;
			({ access, email } = extractAntigravityToken(parsed));
		} catch {
			continue;
		}
		if (!access) continue;

		const headers = {
			Authorization: `Bearer ${access}`,
			"Content-Type": "application/json",
			"User-Agent": ANTIGRAVITY_UA,
		};

		const makeSignal = () => {
			const timeout = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
			return signal ? AbortSignal.any([signal, timeout]) : timeout;
		};

		try {
			let tier = "Antigravity";
			let project: string | undefined;
			if (lastAgyTierCache && lastAgyTierCache.source === cand.source && Date.now() - lastAgyTierCache.at < TIER_CACHE_MS) {
				tier = lastAgyTierCache.tier;
				project = lastAgyTierCache.project;
			} else {
				const loadRes = await fetch(`${ANTIGRAVITY_API_BASE}/v1internal:loadCodeAssist`, {
					method: "POST",
					headers,
					body: JSON.stringify({
						metadata: { ideType: "IDE_UNSPECIFIED", platform: "PLATFORM_UNSPECIFIED", pluginType: "GEMINI" },
					}),
					signal: makeSignal(),
				});
				if (loadRes.status === 401 || loadRes.status === 403) {
					lastError = `Antigravity token (${cand.source}) expired or unauthorized (HTTP ${loadRes.status}).`;
					continue;
				}
				if (loadRes.ok) {
					const ld = (await loadRes.json()) as Record<string, unknown>;
					const paidTier = ld.paidTier as Record<string, unknown> | undefined;
					const curTier = ld.currentTier as Record<string, unknown> | undefined;
					tier =
						(typeof paidTier?.name === "string" && paidTier.name) ||
						(typeof paidTier?.id === "string" && paidTier.id) ||
						(typeof curTier?.name === "string" && curTier.name) ||
						"Antigravity";
					if (typeof ld.cloudaicompanionProject === "string" && ld.cloudaicompanionProject) {
						project = ld.cloudaicompanionProject;
					}
					lastAgyTierCache = { at: Date.now(), source: cand.source, tier, project };
				}
			}

			const modelsRes = await fetch(`${ANTIGRAVITY_API_BASE}/v1internal:fetchAvailableModels`, {
				method: "POST",
				headers,
				body: JSON.stringify(project ? { project } : {}),
				signal: makeSignal(),
			});
			if (modelsRes.status === 401 || modelsRes.status === 403) {
				lastError = `Antigravity token (${cand.source}) expired or unauthorized (HTTP ${modelsRes.status}).`;
				continue;
			}
			if (!modelsRes.ok) {
				const errText = (await modelsRes.text()).replace(/\s+/g, " ").trim().slice(0, 160);
				lastError = `HTTP ${modelsRes.status}: ${errText}`;
				continue;
			}

			const payload = (await modelsRes.json()) as {
				models?: Record<string, { quotaInfo?: { remainingFraction?: number; resetTime?: string } }>;
			};
			const poolMap = new Map<string, AntigravityPoolQuota>();

			for (const [modelId, info] of Object.entries(payload.models ?? {})) {
				const q = info?.quotaInfo;
				if (!q || typeof q.remainingFraction !== "number") continue;
				if (!q.resetTime) continue;
				const bucket = classifyAntigravityPool(modelId);
				if (!bucket) continue;

				const pct = Math.max(0, Math.min(100, q.remainingFraction * 100));
				const resetMs = Date.parse(q.resetTime);
				const validReset = Number.isFinite(resetMs) ? resetMs : undefined;
				const existing = poolMap.get(bucket.key);
				if (!existing) {
					poolMap.set(bucket.key, {
						label: bucket.label,
						shortLabel: bucket.shortLabel,
						remainingPct: pct,
						resetAtMs: validReset,
						modelCount: 1,
					});
				} else {
					existing.modelCount += 1;
					if (pct < existing.remainingPct) {
						existing.remainingPct = pct;
						existing.resetAtMs = validReset;
					}
				}
			}

			const order = ["gemini", "claude", "other"];
			const pools = order
				.map((k) => poolMap.get(k))
				.filter((p): p is AntigravityPoolQuota => Boolean(p));

			const data: AntigravityUsageData = { tier, email, source: cand.source, pools };
			lastAgyData = data;
			lastAgyFetchAt = Date.now();
			return { ok: true, data };
		} catch (err) {
			lastError = err instanceof Error ? err.message : String(err);
		}
	}

	return { ok: false, error: lastError };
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

	const addToWindow = (win: LocalUsageWindow, model: string, inp: number, out: number, cacheR: number, cacheW: number) => {
		win.requests += 1;
		win.inputTokens += inp;
		win.outputTokens += out;
		win.cacheReadTokens += cacheR;
		win.cacheWriteTokens += cacheW;
		const m = win.byModel[model] ?? { requests: 0, totalTokens: 0 };
		m.requests += 1;
		m.totalTokens += inp + out + cacheR + cacheW;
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
				const cacheW = typeof usage?.cacheWrite === "number" ? usage.cacheWrite : 0;
				const model = typeof msg.model === "string" ? msg.model : "unknown";

				addToWindow(result.d7, model, inp, out, cacheR, cacheW);
				if (ts >= cutoff24h) addToWindow(result.h24, model, inp, out, cacheR, cacheW);
				if (ts >= cutoff5h) addToWindow(result.h5, model, inp, out, cacheR, cacheW);
			} catch {
				// Skip malformed line
			}
		}
	}

	return result;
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

function formatGeminiSection(
	loggedIn: boolean,
	agyRes: { ok: true; data: AntigravityUsageData } | { ok: false; error: string } | null,
	local: LocalProviderUsage,
): string {
	const headerPlan = agyRes?.ok ? agyRes.data.tier : loggedIn ? "logged in" : "not logged in";
	const lines: string[] = [`## Antigravity / Google AI Plan (${headerPlan})`];

	if (agyRes?.ok && agyRes.data.pools.length > 0) {
		const nowMs = Date.now();
		for (const pool of agyRes.data.pools) {
			const leftRounded = Math.round(pool.remainingPct);
			const usedRounded = Math.max(0, 100 - leftRounded);
			const resetSec = pool.resetAtMs ? Math.max(0, Math.round((pool.resetAtMs - nowMs) / 1000)) : undefined;
			const resetAt = pool.resetAtMs ? formatResetAt(Math.floor(pool.resetAtMs / 1000)) : "";
			const resetStr = resetSec !== undefined ? ` · resets in ${formatDuration(resetSec)}${resetAt ? ` (${resetAt})` : ""}` : "";
			lines.push(
				`- ${pool.label.padEnd(6)} ${formatProgressBar(pool.remainingPct)} ${leftRounded}% left (used ${usedRounded}%)${resetStr}`,
			);
		}
	} else if (agyRes && !agyRes.ok) {
		lines.push(`- Antigravity live quota: ${agyRes.error}`);
	}

	const fmtWin = (label: string, w: LocalUsageWindow) => {
		const prompt = w.inputTokens + w.cacheReadTokens + w.cacheWriteTokens;
		const total = prompt + w.outputTokens;
		const cacheRate = prompt > 0 ? ` · cache ${formatPct((w.cacheReadTokens / prompt) * 100)}` : "";
		return `- Pi ${label}: ${w.requests} reqs · ${formatTokens(total)} total (in ${formatTokens(w.inputTokens)}, cache ${formatTokens(w.cacheReadTokens)}, out ${formatTokens(w.outputTokens)}${cacheRate})`;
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

function buildCompactStatus(
	codex: CodexUsageResponse | null,
	agy: AntigravityUsageData | null,
	cache: SessionCacheStats,
): string | undefined {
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
		if (parts.length > 0) segments.push(`Codex ${parts.join(" · ")}`);
	}

	if (agy && agy.pools.length > 0) {
		const parts = agy.pools.map((p) => `${p.shortLabel} ${Math.round(p.remainingPct)}%`);
		segments.push(`AGY ${parts.join(" · ")}`);
	}

	if (cache.turns > 0 && cache.hitRatePct !== null) {
		segments.push(`Cache ${formatPct(cache.hitRatePct)}`);
	} else {
		segments.push("Cache --");
	}

	return segments.length > 0 ? segments.join(" | ") : undefined;
}

async function buildUsageReport(
	ctx: ExtensionContext,
	provider: "all" | "codex" | "gemini" | "antigravity",
	force: boolean,
	signal?: AbortSignal,
): Promise<{ text: string; details: Record<string, unknown> }> {
	const sections: string[] = [];
	const details: Record<string, unknown> = {};

	const cacheStats = computeSessionCacheStats(ctx);
	sections.push(formatSessionCacheSection(cacheStats));
	details.sessionCache = cacheStats;

	const wantCodex = provider === "all" || provider === "codex";
	const wantGemini = provider === "all" || provider === "gemini" || provider === "antigravity";

	const [codexRes, agyRes, geminiLocal] = await Promise.all([
		wantCodex ? fetchCodexUsage(ctx, force, signal) : Promise.resolve(null),
		wantGemini ? fetchAntigravityUsage(force, signal) : Promise.resolve(null),
		wantGemini ? scanLocalProviderUsage("google-ai-plan") : Promise.resolve(null),
	]);

	if (codexRes) {
		sections.push(formatCodexSection(codexRes));
		details.codex = codexRes.ok ? codexRes.data : { error: codexRes.error };
	}
	if (geminiLocal) {
		const loggedIn = getAvailableProviderModels(ctx, "google-ai-plan").length > 0;
		sections.push(formatGeminiSection(loggedIn, agyRes, geminiLocal));
		details.antigravity = agyRes?.ok ? agyRes.data : agyRes ? { error: agyRes.error } : null;
		details.gemini = { loggedIn, local: geminiLocal, lastRateLimit: lastGeminiRateLimit };
	}

	return { text: sections.join("\n\n"), details };
}

const checkUsageTool = defineTool({
	name: "check_usage",
	label: "Check Subscription Usage",
	description:
		"Check live OpenAI Codex quota (5h/7d), live Antigravity / Google AI Ultra quota (Gemini & Claude pools), local Google AI Plan usage (5h/24h/7d), and current session prompt cache hit rate.",
	promptSnippet: "Check Codex, Antigravity quota, and session cache hit rate",
	parameters: Type.Object({
		provider: Type.Optional(
			Type.Union(
				[Type.Literal("all"), Type.Literal("codex"), Type.Literal("gemini"), Type.Literal("antigravity")],
				{
					description: 'Which subscription to query (default: "all").',
				},
			),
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

	const renderFooterStatus = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		const cache = computeSessionCacheStats(ctx);
		const compact = buildCompactStatus(lastCodexData, lastAgyData, cache);
		if (compact) ctx.ui.setStatus("native-usage", compact);
	};

	const refreshFooterQuotas = async (ctx: ExtensionContext, force = false) => {
		if (!ctx.hasUI) return;
		renderFooterStatus(ctx);
		const hasCodex = getAvailableProviderModels(ctx, "openai-codex").length > 0;
		await Promise.allSettled([
			hasCodex ? fetchCodexUsage(ctx, force) : Promise.resolve(null),
			fetchAntigravityUsage(force),
		]);
		renderFooterStatus(ctx);
	};

	pi.registerCommand("usage", {
		description: "Show live Codex & Antigravity quota, local Gemini usage, and session cache hit rate",
		handler: async (args, ctx) => {
			const arg = (args ?? "").trim().toLowerCase();
			const provider: "all" | "codex" | "gemini" | "antigravity" =
				arg === "codex"
					? "codex"
					: arg === "gemini"
						? "gemini"
						: arg === "agy" || arg === "antigravity"
							? "antigravity"
							: "all";
			const report = await buildUsageReport(ctx, provider, true);
			if (ctx.hasUI) {
				ctx.ui.notify(report.text, "info");
				renderFooterStatus(ctx);
			}
		},
	});

	pi.on("session_start", (_event, ctx) => {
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
