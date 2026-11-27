import { execFile } from "node:child_process";
import { constants as fsConstants } from "node:fs";
import { open, readdir, stat } from "node:fs/promises";
import { promisify } from "node:util";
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
	group: string;
	shortGroup: string;
	windowLabel: string;
	label: string;
	shortLabel: string;
	remainingPct: number;
	resetAtMs?: number;
	modelCount: number;
}

interface AntigravityUsageData {
	tier: string;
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
	scannedFiles: number;
	totalCandidateFiles: number;
	truncated: boolean;
}

interface CachedParsedUsageRecord {
	dedupeKey: string;
	ts: number;
	provider: string;
	model: string;
	inp: number;
	out: number;
	cacheR: number;
	cacheW: number;
}

interface CachedJsonlFile {
	mtimeMs: number;
	size: number;
	records: CachedParsedUsageRecord[];
}

const CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage";
const ANTIGRAVITY_API_BASE = "https://daily-cloudcode-pa.googleapis.com";
const ANTIGRAVITY_UA = "antigravity/hub/2.25.0 linux/amd64";
const REQUEST_TIMEOUT_MS = 15_000;
const REPORT_DEADLINE_MS = 20_000;
const STATUS_CACHE_MS = 60_000;
const TIER_CACHE_MS = 10 * 60_000;
const MAX_SESSION_FILES_TO_SCAN = 200;
const MAX_TOKEN_FILE_BYTES = 64 * 1024;
const MAX_SESSION_FILE_BYTES = 32 * 1024 * 1024;
const MAX_HTTP_BODY_BYTES = 2 * 1024 * 1024;
const MAX_PARSED_FILE_CACHE = 300;
const AGY_REFRESH_COOLDOWN_MS = 5 * 60_000;
const execFileAsync = promisify(execFile);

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

function safeCodeToken(val: unknown): string | undefined {
	if (typeof val === "number" && Number.isFinite(val)) return String(val);
	if (typeof val === "string" && /^[a-zA-Z0-9_.-]{1,64}$/.test(val.trim())) return val.trim();
	return undefined;
}

/**
 * Open once with O_NONBLOCK, verify regular file via fstat, and read up to maxBytes
 * to prevent FIFO blocking and OOM on malformed/huge files.
 */
async function readBoundedFileText(filePath: string, maxBytes: number): Promise<string | null> {
	const flags = fsConstants.O_RDONLY | (fsConstants.O_NONBLOCK ?? 0);
	let fh;
	try {
		fh = await open(filePath, flags);
	} catch {
		return null;
	}
	try {
		const st = await fh.stat();
		if (!st.isFile() || st.size === 0 || st.size > maxBytes) return null;
		const chunks: Buffer[] = [];
		let total = 0;
		const buf = Buffer.allocUnsafe(Math.min(64 * 1024, maxBytes));
		while (true) {
			const { bytesRead } = await fh.read(buf, 0, buf.length, null);
			if (bytesRead === 0) break;
			total += bytesRead;
			if (total > maxBytes) return null;
			chunks.push(Buffer.from(buf.subarray(0, bytesRead)));
		}
		return Buffer.concat(chunks, total).toString("utf8");
	} catch {
		return null;
	} finally {
		await fh.close().catch(() => {});
	}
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

interface TokenCandidate {
	path?: string;
	rawText?: string;
	source: string;
	mtimeMs: number;
}

async function readAntigravityKeyringRaw(signal?: AbortSignal): Promise<string | null> {
	if (signal?.aborted) return null;
	try {
		if (process.platform === "linux") {
			const { stdout } = await execFileAsync("secret-tool", ["lookup", "service", "gemini", "username", "antigravity"], {
				timeout: 3_000,
				maxBuffer: MAX_TOKEN_FILE_BYTES,
				signal,
			});
			const trimmed = stdout.trim();
			return trimmed.length > 0 ? trimmed : null;
		}
		if (process.platform === "darwin") {
			const { stdout } = await execFileAsync(
				"security",
				["find-generic-password", "-s", "gemini", "-a", "antigravity", "-w"],
				{ timeout: 3_000, maxBuffer: MAX_TOKEN_FILE_BYTES, signal },
			);
			const trimmed = stdout.trim();
			return trimmed.length > 0 ? trimmed : null;
		}
	} catch {
		// Keyring unavailable or entry missing
	}
	return null;
}

async function refreshAgyCliKeyring(signal?: AbortSignal): Promise<boolean> {
	if (signal?.aborted) return false;
	try {
		await execFileAsync("agy", ["models"], {
			timeout: 12_000,
			maxBuffer: 256 * 1024,
			signal,
		});
		return true;
	} catch {
		return false;
	}
}

async function discoverAntigravityCandidates(signal?: AbortSignal): Promise<TokenCandidate[]> {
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

	const keyringRaw = await readAntigravityKeyringRaw(signal);
	if (keyringRaw) {
		found.push({ rawText: keyringRaw, source: "keyring", mtimeMs: Date.now() + 1_000 });
	}

	await tryAdd(join(home, ".gemini", "antigravity-cli", "antigravity-oauth-token"), "agy-cli");
	await tryAdd(join(home, ".gemini", "jetski-standalone-oauth-token"), "jetski");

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

	if (!envPath) {
		found.sort((a, b) => {
			if (a.source === "keyring" && b.source !== "keyring") return -1;
			if (b.source === "keyring" && a.source !== "keyring") return 1;
			return b.mtimeMs - a.mtimeMs;
		});
	}
	return found;
}

function extractAntigravityToken(raw: Record<string, unknown>): { access?: string; expiryMs?: number; email?: string } {
	const nested = raw.token && typeof raw.token === "object" ? (raw.token as Record<string, unknown>) : raw;
	const access =
		typeof nested.access_token === "string"
			? nested.access_token
			: typeof nested.accessToken === "string"
				? nested.accessToken
				: typeof raw.token === "string"
					? raw.token
					: undefined;
	const rawExp = nested.expiry ?? nested.expiry_date ?? raw.expiry;
	let expiryMs: number | undefined;
	if (typeof rawExp === "number" && Number.isFinite(rawExp)) {
		expiryMs = rawExp > 1e12 ? rawExp : rawExp * 1000;
	} else if (typeof rawExp === "string") {
		const parsed = Date.parse(rawExp);
		if (Number.isFinite(parsed)) expiryMs = parsed;
	}
	const email = typeof raw.id_token_email === "string" ? raw.id_token_email.trim().toLowerCase() : undefined;
	return { access, expiryMs, email };
}

function classifyAntigravityPool(modelId: string): { key: string; label: string; shortLabel: string } | null {
	const id = modelId.toLowerCase();
	if (id.startsWith("tab_") || id.startsWith("chat_")) return null;
	if (id.includes("gemini")) return { key: "gemini", label: "Gemini", shortLabel: "Gem" };
	if (id.includes("claude") || id.includes("gpt-oss")) return { key: "claude", label: "Claude", shortLabel: "Cl" };
	return { key: "other", label: "Other", shortLabel: "Oth" };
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

function formatGeminiSection(
	loggedIn: boolean,
	agyRes: { ok: true; data: AntigravityUsageData } | { ok: false; error: string } | null,
	local: LocalProviderUsage,
	lastRateLimit: { at: number; retryAfterSec?: number; status: number } | null,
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
				`- ${pool.label.padEnd(10)} ${formatProgressBar(pool.remainingPct)} ${leftRounded}% left (used ${usedRounded}%)${resetStr}`,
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

	if (local.truncated) {
		lines.push(`- Note: scanned newest ${local.scannedFiles} of ${local.totalCandidateFiles} recent session files`);
	}

	if (lastRateLimit && Date.now() - lastRateLimit.at < 3_600_000) {
		const ago = formatDuration(Math.floor((Date.now() - lastRateLimit.at) / 1000));
		const retry = lastRateLimit.retryAfterSec ? `, retry-after ${formatDuration(lastRateLimit.retryAfterSec)}` : "";
		lines.push(`- Recent rate limit: HTTP ${lastRateLimit.status} (${ago} ago${retry})`);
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
		if (parts.length > 0) segments.push(`Codex ${parts.join("·")}`);
	}

	if (agy && agy.pools.length > 0) {
		const grouped = new Map<string, string[]>();
		for (const p of agy.pools) {
			const list = grouped.get(p.shortGroup) ?? [];
			list.push(p.windowLabel ? `${p.windowLabel} ${Math.round(p.remainingPct)}%` : `${Math.round(p.remainingPct)}%`);
			grouped.set(p.shortGroup, list);
		}
		const parts = [...grouped.entries()].map(([g, wins]) => `${g} ${wins.join("·")}`);
		segments.push(`AGY ${parts.join(" · ")}`);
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
	let codexInFlight: { accountKey: string; promise: Promise<{ ok: true; data: CodexUsageResponse } | { ok: false; error: string }> } | null = null;
	let agyCache: { cacheKey: string; at: number; data: AntigravityUsageData } | null = null;
	let agyTierCache: { cacheKey: string; at: number; tier: string; project?: string } | null = null;
	let agyInFlight: Promise<{ ok: true; data: AntigravityUsageData } | { ok: false; error: string }> | null = null;
	let lastAgyCliRefreshAt = 0;
	let lastGeminiRateLimit: { at: number; retryAfterSec?: number; status: number } | null = null;
	const parsedFileCache = new Map<string, CachedJsonlFile>();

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

	async function fetchAntigravityUsage(
		force = false,
		signal?: AbortSignal,
	): Promise<{ ok: true; data: AntigravityUsageData } | { ok: false; error: string }> {
		const sharedSignal = combineDeadlineSignal(signal, REPORT_DEADLINE_MS);
		const envEmail = process.env.PI_ANTIGRAVITY_EMAIL?.trim().toLowerCase();
		const envPin = Boolean(process.env.PI_ANTIGRAVITY_TOKEN_FILE?.trim());

		if (!force && agyCache && Date.now() - agyCache.at < STATUS_CACHE_MS) {
			return { ok: true, data: agyCache.data };
		}
		if (!force && agyInFlight) return agyInFlight;

		const reqGen = generation;
		const tierRank = (tier: string): number => {
			const t = tier.toLowerCase();
			if (t.includes("ultra")) return 3;
			if (t.includes("pro")) return 2;
			if (t.includes("standard") || t.includes("plus")) return 1;
			return 0;
		};

		const run = (async (): Promise<{ ok: true; data: AntigravityUsageData } | { ok: false; error: string }> => {
			let candidates = await discoverAntigravityCandidates(sharedSignal);
			if (candidates.length === 0) {
				agyCache = null;
				return {
					ok: false,
					error: "No local Antigravity OAuth token found (sign in via agy CLI, or set PI_ANTIGRAVITY_TOKEN_FILE).",
				};
			}

			// Proactively refresh via `agy models` (0 quota cost) if keyring token is expired/near-expiry.
			const keyringCand = candidates.find((c) => c.source === "keyring");
			if (keyringCand?.rawText && Date.now() - lastAgyCliRefreshAt >= AGY_REFRESH_COOLDOWN_MS) {
				try {
					const parsed = JSON.parse(keyringCand.rawText) as Record<string, unknown>;
					const { expiryMs } = extractAntigravityToken(parsed);
					if (expiryMs !== undefined && expiryMs <= Date.now() + 60_000) {
						lastAgyCliRefreshAt = Date.now();
						if (await refreshAgyCliKeyring(sharedSignal)) {
							const refreshedRaw = await readAntigravityKeyringRaw(sharedSignal);
							if (refreshedRaw) {
								keyringCand.rawText = refreshedRaw;
								keyringCand.mtimeMs = Date.now() + 1_000;
							}
						}
					}
				} catch {
					// Ignore parse errors
				}
			}

			let lastError = "No valid Antigravity OAuth token available.";
			let bestResult: { rank: number; data: AntigravityUsageData } | null = null;
			let retriedAfterCliRefresh = false;

			try {
				const queue = candidates.slice(0, 4);
				for (let idx = 0; idx < queue.length; idx++) {
					const cand = queue[idx];
					if (sharedSignal.aborted) {
						return { ok: false, error: "Request cancelled or timed out." };
					}

					const rawText = cand.rawText ?? (cand.path ? await readBoundedFileText(cand.path, MAX_TOKEN_FILE_BYTES) : null);
					if (!rawText) continue;

					let access: string | undefined;
					let candEmail: string | undefined;
					let expiryMs: number | undefined;
					try {
						const parsed = JSON.parse(rawText) as Record<string, unknown>;
						({ access, email: candEmail, expiryMs } = extractAntigravityToken(parsed));
					} catch {
						continue;
					}
					if (!access) continue;
					if (envEmail && candEmail !== envEmail) continue;

					const candKey = `${cand.path ?? cand.source}:${expiryMs ?? cand.mtimeMs}`;
					const headers = {
						Authorization: `Bearer ${access}`,
						"Content-Type": "application/json",
						"User-Agent": ANTIGRAVITY_UA,
					};

					try {
						let tier = "Antigravity";
						let project: string | undefined;
						if (agyTierCache && agyTierCache.cacheKey === candKey && Date.now() - agyTierCache.at < TIER_CACHE_MS) {
							tier = agyTierCache.tier;
							project = agyTierCache.project;
						} else {
							const loadRes = await fetch(`${ANTIGRAVITY_API_BASE}/v1internal:loadCodeAssist`, {
								method: "POST",
								headers,
								body: JSON.stringify({
									metadata: { ideType: "IDE_UNSPECIFIED", platform: "PLATFORM_UNSPECIFIED", pluginType: "GEMINI" },
								}),
								signal: sharedSignal,
							});
							if (loadRes.status === 401 || loadRes.status === 403) {
								await loadRes.body?.cancel().catch(() => {});
								lastError = `Antigravity token (${cand.source}) expired or unauthorized (HTTP ${loadRes.status}).`;
								continue;
							}
							if (loadRes.ok) {
								const ldText = await readBoundedHttpText(loadRes, MAX_HTTP_BODY_BYTES);
								const ld = JSON.parse(ldText) as Record<string, unknown>;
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
								if (reqGen === generation) {
									agyTierCache = { cacheKey: candKey, at: Date.now(), tier, project };
								}
							} else {
								await loadRes.body?.cancel().catch(() => {});
							}
						}

						if (sharedSignal.aborted) {
							return { ok: false, error: "Request cancelled or timed out." };
						}

						let pools: AntigravityPoolQuota[] = [];
						let authRejectedStatus: number | null = null;

						// Primary: retrieveUserQuotaSummary returns both 5h and Weekly buckets for Gemini & Claude/GPT.
						const summaryRes = await fetch(`${ANTIGRAVITY_API_BASE}/v1internal:retrieveUserQuotaSummary`, {
							method: "POST",
							headers,
							body: JSON.stringify(project ? { project } : {}),
							signal: sharedSignal,
						});
						if (summaryRes.status === 401 || summaryRes.status === 403) {
							await summaryRes.body?.cancel().catch(() => {});
							authRejectedStatus = summaryRes.status;
						} else if (summaryRes.ok) {
							const summaryText = await readBoundedHttpText(summaryRes, MAX_HTTP_BODY_BYTES);
							const summary = JSON.parse(summaryText) as {
								groups?: Array<{
									displayName?: string;
									buckets?: Array<{
										bucketId?: string;
										window?: string;
										remainingFraction?: number;
										resetTime?: string;
									}>;
								}>;
							};
							const parsedPools: Array<AntigravityPoolQuota & { sortKey: number }> = [];
							for (const g of summary.groups ?? []) {
								const gName = (g.displayName ?? "").toLowerCase();
								const isGemini = gName.includes("gemini");
								const isClaude = gName.includes("claude") || gName.includes("gpt") || gName.includes("3p");
								const group = isGemini ? "Gemini" : isClaude ? "Claude" : (g.displayName || "Other");
								const shortGroup = isGemini ? "Gem" : isClaude ? "Cl" : "Oth";
								const groupRank = isGemini ? 0 : isClaude ? 10 : 20;

								for (const b of g.buckets ?? []) {
									if (typeof b.remainingFraction !== "number") continue;
									const rawWin = (b.window ?? b.bucketId ?? "").toLowerCase();
									const is5h = rawWin.includes("5h");
									const isWeekly = rawWin.includes("week") || rawWin.includes("7d");
									const windowLabel = is5h ? "5h" : isWeekly ? "7d" : (b.window ?? "");
									const winRank = is5h ? 0 : isWeekly ? 1 : 2;
									const pct = Math.max(0, Math.min(100, b.remainingFraction * 100));
									const resetMs = b.resetTime ? Date.parse(b.resetTime) : NaN;
									parsedPools.push({
										group,
										shortGroup,
										windowLabel,
										label: windowLabel ? `${group} ${windowLabel}` : group,
										shortLabel: windowLabel ? `${shortGroup} ${windowLabel}` : shortGroup,
										remainingPct: pct,
										resetAtMs: Number.isFinite(resetMs) ? resetMs : undefined,
										modelCount: 1,
										sortKey: groupRank + winRank,
									});
								}
							}
							parsedPools.sort((a, b) => a.sortKey - b.sortKey);
							pools = parsedPools.map(({ sortKey: _s, ...rest }) => rest);
						} else {
							await summaryRes.body?.cancel().catch(() => {});
						}

						if (authRejectedStatus !== null) {
							lastError = `Antigravity token (${cand.source}) expired or unauthorized (HTTP ${authRejectedStatus}).`;
							continue;
						}

						// Fallback: fetchAvailableModels (5h windows only) if quota summary returned empty.
						if (pools.length === 0) {
							const modelsRes = await fetch(`${ANTIGRAVITY_API_BASE}/v1internal:fetchAvailableModels`, {
								method: "POST",
								headers,
								body: JSON.stringify(project ? { project } : {}),
								signal: sharedSignal,
							});
							if (modelsRes.status === 401 || modelsRes.status === 403) {
								await modelsRes.body?.cancel().catch(() => {});
								lastError = `Antigravity token (${cand.source}) expired or unauthorized (HTTP ${modelsRes.status}).`;
								continue;
							}
							if (!modelsRes.ok) {
								lastError = await formatSafeHttpError(modelsRes);
								continue;
							}

							const payloadText = await readBoundedHttpText(modelsRes, MAX_HTTP_BODY_BYTES);
							const payload = JSON.parse(payloadText) as {
								models?: Record<string, { quotaInfo?: { remainingFraction?: number; resetTime?: string } }>;
							};
							const poolMap = new Map<string, AntigravityPoolQuota>();

							for (const [modelId, info] of Object.entries(payload.models ?? {})) {
								const q = info?.quotaInfo;
								if (!q || typeof q.remainingFraction !== "number" || !q.resetTime) continue;
								const bucket = classifyAntigravityPool(modelId);
								if (!bucket) continue;

								const pct = Math.max(0, Math.min(100, q.remainingFraction * 100));
								const resetMs = Date.parse(q.resetTime);
								const validReset = Number.isFinite(resetMs) ? resetMs : undefined;
								const existing = poolMap.get(bucket.key);
								if (!existing) {
									poolMap.set(bucket.key, {
										group: bucket.label,
										shortGroup: bucket.shortLabel,
										windowLabel: "5h",
										label: `${bucket.label} 5h`,
										shortLabel: `${bucket.shortLabel} 5h`,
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
							pools = order
								.map((k) => poolMap.get(k))
								.filter((p): p is AntigravityPoolQuota => Boolean(p));
						}

						const data: AntigravityUsageData = { tier, source: cand.source, pools };
						const rank = tierRank(tier);
						if (!bestResult || rank > bestResult.rank) {
							bestResult = { rank, data };
						}
						// Stop immediately once we hit Ultra, or when explicitly pinned by env.
						if (rank >= 3 || envPin || Boolean(envEmail)) break;
					} catch (err) {
						if (sharedSignal.aborted) {
							return { ok: false, error: "Request cancelled or timed out." };
						}
						lastError = err instanceof Error ? err.message : "Antigravity quota request failed";
					}
					if (
						!bestResult &&
						!retriedAfterCliRefresh &&
						idx === queue.length - 1 &&
						lastError.includes("HTTP 401") &&
						Date.now() - lastAgyCliRefreshAt >= AGY_REFRESH_COOLDOWN_MS
					) {
						retriedAfterCliRefresh = true;
						lastAgyCliRefreshAt = Date.now();
						if (await refreshAgyCliKeyring(sharedSignal)) {
							const refreshedRaw = await readAntigravityKeyringRaw(sharedSignal);
							if (refreshedRaw) {
								queue.push({ rawText: refreshedRaw, source: "keyring", mtimeMs: Date.now() + 1_000 });
							}
						}
					}
				}
				if (bestResult) {
					if (reqGen === generation) {
						agyCache = { cacheKey: bestResult.data.source, at: Date.now(), data: bestResult.data };
					}
					return { ok: true, data: bestResult.data };
				}
				return { ok: false, error: lastError };
			} finally {
				if (agyInFlight === run) agyInFlight = null;
			}
		})();

		if (!force) agyInFlight = run;
		return run;
	}

	async function parseSessionFileCached(filePath: string, mtimeMs: number, size: number): Promise<CachedParsedUsageRecord[]> {
		const cached = parsedFileCache.get(filePath);
		if (cached && cached.mtimeMs === mtimeMs && cached.size === size) {
			return cached.records;
		}
		const content = await readBoundedFileText(filePath, MAX_SESSION_FILE_BYTES);
		if (!content) return [];

		const records: CachedParsedUsageRecord[] = [];
		for (const line of content.split("\n")) {
			if (!line || !line.includes('"assistant"')) continue;
			try {
				const entry = JSON.parse(line) as Record<string, unknown>;
				const msg = entry.message as Record<string, unknown> | undefined;
				if (!msg || msg.role !== "assistant" || typeof msg.provider !== "string") continue;

				const tsRaw = msg.timestamp ?? entry.timestamp;
				const ts = typeof tsRaw === "number" ? tsRaw : typeof tsRaw === "string" ? Date.parse(tsRaw) : NaN;
				if (!Number.isFinite(ts)) continue;

				const usage = msg.usage as Record<string, unknown> | undefined;
				const inp = typeof usage?.input === "number" ? usage.input : 0;
				const out = typeof usage?.output === "number" ? usage.output : 0;
				const cacheR = typeof usage?.cacheRead === "number" ? usage.cacheRead : 0;
				const cacheW = typeof usage?.cacheWrite === "number" ? usage.cacheWrite : 0;
				const model = typeof msg.model === "string" ? msg.model : "unknown";
				const entryId = typeof entry.id === "string" ? entry.id : "";
				const dedupeKey = `${entryId}|${ts}|${msg.provider}|${model}|${inp}|${out}|${cacheR}|${cacheW}`;

				records.push({ dedupeKey, ts, provider: msg.provider, model, inp, out, cacheR, cacheW });
			} catch {
				// Skip malformed line
			}
		}

		if (parsedFileCache.size >= MAX_PARSED_FILE_CACHE) {
			const oldest = parsedFileCache.keys().next().value;
			if (oldest) parsedFileCache.delete(oldest);
		}
		parsedFileCache.set(filePath, { mtimeMs, size, records });
		return records;
	}

	async function scanLocalProviderUsage(provider: string, signal?: AbortSignal): Promise<LocalProviderUsage> {
		const result: LocalProviderUsage = {
			h5: emptyWindow(),
			h24: emptyWindow(),
			d7: emptyWindow(),
			scannedFiles: 0,
			totalCandidateFiles: 0,
			truncated: false,
		};
		const sessionsRoot = join(getAgentDir(), "sessions");
		const now = Date.now();
		const cutoff7d = now - 7 * 86_400_000;
		const cutoff24h = now - 86_400_000;
		const cutoff5h = now - 5 * 3_600_000;

		const jsonlFiles: Array<{ path: string; mtimeMs: number; size: number }> = [];
		try {
			const projectDirs = await readdir(sessionsRoot, { withFileTypes: true });
			for (const dir of projectDirs) {
				if (signal?.aborted) return result;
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
						if (st.mtimeMs >= cutoff7d && st.size <= MAX_SESSION_FILE_BYTES) {
							jsonlFiles.push({ path: full, mtimeMs: st.mtimeMs, size: st.size });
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
		result.totalCandidateFiles = jsonlFiles.length;
		const targets = jsonlFiles.slice(0, MAX_SESSION_FILES_TO_SCAN);
		result.scannedFiles = targets.length;
		result.truncated = jsonlFiles.length > targets.length;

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

		// Deduplicate forked session ancestor messages across files.
		const seenRecords = new Set<string>();
		for (const file of targets) {
			if (signal?.aborted) break;
			const records = await parseSessionFileCached(file.path, file.mtimeMs, file.size);
			for (const rec of records) {
				if (rec.provider !== provider || rec.ts < cutoff7d) continue;
				if (seenRecords.has(rec.dedupeKey)) continue;
				seenRecords.add(rec.dedupeKey);
				addToWindow(result.d7, rec.model, rec.inp, rec.out, rec.cacheR, rec.cacheW);
				if (rec.ts >= cutoff24h) addToWindow(result.h24, rec.model, rec.inp, rec.out, rec.cacheR, rec.cacheW);
				if (rec.ts >= cutoff5h) addToWindow(result.h5, rec.model, rec.inp, rec.out, rec.cacheR, rec.cacheW);
			}
		}

		return result;
	}

	async function buildUsageReport(
		ctx: ExtensionContext,
		provider: "all" | "codex" | "gemini" | "antigravity",
		force: boolean,
		signal?: AbortSignal,
	): Promise<{ text: string; details: Record<string, unknown> }> {
		const reportSignal = combineDeadlineSignal(signal, REPORT_DEADLINE_MS);
		const sections: string[] = [];
		const details: Record<string, unknown> = {};

		const cacheStats = computeSessionCacheStats(ctx);
		sections.push(formatSessionCacheSection(cacheStats));
		details.sessionCache = cacheStats;

		const wantCodex = provider === "all" || provider === "codex";
		const wantGemini = provider === "all" || provider === "gemini" || provider === "antigravity";

		const [codexRes, agyRes, geminiLocal] = await Promise.all([
			wantCodex ? fetchCodexUsage(ctx, force, reportSignal) : Promise.resolve(null),
			wantGemini ? fetchAntigravityUsage(force, reportSignal) : Promise.resolve(null),
			wantGemini ? scanLocalProviderUsage("google-ai-plan", reportSignal) : Promise.resolve(null),
		]);

		if (codexRes) {
			sections.push(formatCodexSection(codexRes));
			details.codex = codexRes.ok ? summarizeCodexDetails(codexRes.data) : { error: codexRes.error };
		}
		if (geminiLocal) {
			const loggedIn = getAvailableProviderModels(ctx, "google-ai-plan").length > 0;
			sections.push(formatGeminiSection(loggedIn, agyRes, geminiLocal, lastGeminiRateLimit));
			details.antigravity = agyRes?.ok
				? { tier: agyRes.data.tier, pools: agyRes.data.pools }
				: agyRes
					? { error: agyRes.error }
					: null;
			details.gemini = { loggedIn, local: geminiLocal };
		}

		return { text: sections.join("\n\n"), details };
	}

	const renderFooterStatus = (ctx: ExtensionContext) => {
		if (!ctx.hasUI) return;
		const cache = computeSessionCacheStats(ctx);
		const compact = buildCompactStatus(codexCache?.data ?? null, agyCache?.data ?? null, cache);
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
		if (!hasCodex) codexCache = null;

		await Promise.allSettled([
			hasCodex ? fetchCodexUsage(ctx, force, signal) : Promise.resolve(null),
			fetchAntigravityUsage(force, signal),
		]);

		if (reqGen === generation && !signal.aborted) {
			renderFooterStatus(ctx);
		}
	};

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
					{ description: 'Which subscription to query (default: "all").' },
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

	pi.registerTool(checkUsageTool);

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
		agyCache = null;
		agyTierCache = null;
		agyInFlight = null;
		parsedFileCache.clear();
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
