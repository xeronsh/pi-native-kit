import { createHash, randomUUID } from "node:crypto";
import { constants as fsConstants } from "node:fs";
import { open } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, extname, isAbsolute, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { defineTool, type ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

type MediaKind = "video" | "audio" | "document";
type MediaResolution = "low" | "medium" | "high" | "ultra_high";
type SupportedApi = "google-interactions" | "google-generative-ai" | "google-vertex";

interface FileIdentity {
	dev: number;
	ino: number;
	size: number;
	sha256: string;
}

interface TrustedAttachment {
	id: string;
	sessionId: string;
	kind: MediaKind;
	mimeType: string;
	label: string;
	path?: string;
	uri?: string;
	sizeBytes: number;
	fileIdentity?: FileIdentity;
	resolution?: MediaResolution;
	startOffset?: string;
	endOffset?: string;
	fps?: number;
}

const VIDEO_MIMES: Record<string, string> = {
	".mp4": "video/mp4",
	".m4v": "video/mp4",
	".mpeg": "video/mpeg",
	".mpg": "video/mpg",
	".mov": "video/mov",
	".avi": "video/avi",
	".flv": "video/x-flv",
	".webm": "video/webm",
	".wmv": "video/wmv",
	".3gp": "video/3gpp",
	".3gpp": "video/3gpp",
};

const AUDIO_MIMES: Record<string, string> = {
	".wav": "audio/wav",
	".mp3": "audio/mp3",
	".aiff": "audio/aiff",
	".aif": "audio/aiff",
	".aac": "audio/aac",
	".ogg": "audio/ogg",
	".oga": "audio/ogg",
	".opus": "audio/opus",
	".flac": "audio/flac",
	".m4a": "audio/m4a",
	".weba": "audio/webm",
};

const DOCUMENT_MIMES: Record<string, string> = {
	".pdf": "application/pdf",
};

const VERTEX_MIME_OVERRIDES: Record<string, string> = {
	"video/mov": "video/quicktime",
	"audio/mp3": "audio/mpeg",
};

const SUPPORTED_APIS = new Set<SupportedApi>([
	"google-interactions",
	"google-generative-ai",
	"google-vertex",
]);

const OFFSET_RE = /^\d+(?:\.\d+)?s$/;
const YOUTUBE_ID_RE = /^[A-Za-z0-9_-]{11}$/;

const DEFAULT_MAX_FILE_MB = 20;
const HARD_MAX_FILE_MB = 64;
const DEFAULT_INTERACTIONS_REQUEST_BUDGET_MB = 48;
const DEFAULT_GENAI_REQUEST_BUDGET_MB = 18;
const DEFAULT_CACHE_BUDGET_MB = 64;
const MAX_ATTACHMENTS_PER_SESSION = 64;

// Extension-owned trusted state (never hydrated from arbitrary tool text).
const attachmentsById = new Map<string, TrustedAttachment>();
const sessionCallAttachments = new Map<string, Map<string, string[]>>();

// Byte-bounded LRU cache for base64 payloads keyed by attachment ID.
const base64Cache = new Map<string, { data: string; bytes: number }>();
let base64CacheBytes = 0;

function parseBoundedMb(envName: string, fallback: number, hardMax: number): number {
	const raw = Number(process.env[envName]);
	if (!Number.isFinite(raw) || raw <= 0) return fallback;
	return Math.min(raw, hardMax);
}

function getMaxFileBytes(): number {
	return Math.floor(parseBoundedMb("PI_GEMINI_MEDIA_MAX_MB", DEFAULT_MAX_FILE_MB, HARD_MAX_FILE_MB) * 1024 * 1024);
}

function getRequestBudgetBytes(api: SupportedApi): number {
	const fallback = api === "google-interactions"
		? DEFAULT_INTERACTIONS_REQUEST_BUDGET_MB
		: DEFAULT_GENAI_REQUEST_BUDGET_MB;
	const hardMax = api === "google-interactions" ? 80 : 19;
	return Math.floor(parseBoundedMb("PI_GEMINI_MEDIA_REQUEST_MAX_MB", fallback, hardMax) * 1024 * 1024);
}

function getCacheBudgetBytes(): number {
	return Math.floor(DEFAULT_CACHE_BUDGET_MB * 1024 * 1024);
}

function estimatedBase64Bytes(rawBytes: number): number {
	return 4 * Math.ceil(rawBytes / 3);
}

function cacheGet(id: string): string | undefined {
	const entry = base64Cache.get(id);
	if (!entry) return undefined;
	// Refresh LRU order
	base64Cache.delete(id);
	base64Cache.set(id, entry);
	return entry.data;
}

function cacheSet(id: string, data: string): void {
	const bytes = data.length;
	const existing = base64Cache.get(id);
	if (existing) {
		base64CacheBytes -= existing.bytes;
		base64Cache.delete(id);
	}
	const budget = getCacheBudgetBytes();
	if (bytes > budget) return;

	while (base64CacheBytes + bytes > budget && base64Cache.size > 0) {
		const oldestKey = base64Cache.keys().next().value;
		if (!oldestKey) break;
		const oldest = base64Cache.get(oldestKey);
		if (oldest) base64CacheBytes -= oldest.bytes;
		base64Cache.delete(oldestKey);
	}
	base64Cache.set(id, { data, bytes });
	base64CacheBytes += bytes;
}

function clearSessionState(sessionId?: string): void {
	if (!sessionId) {
		attachmentsById.clear();
		sessionCallAttachments.clear();
		base64Cache.clear();
		base64CacheBytes = 0;
		return;
	}
	const calls = sessionCallAttachments.get(sessionId);
	if (calls) {
		for (const ids of calls.values()) {
			for (const id of ids) {
				attachmentsById.delete(id);
				const cached = base64Cache.get(id);
				if (cached) {
					base64CacheBytes -= cached.bytes;
					base64Cache.delete(id);
				}
			}
		}
		sessionCallAttachments.delete(sessionId);
	}
	for (const [id, att] of attachmentsById.entries()) {
		if (att.sessionId === sessionId) {
			attachmentsById.delete(id);
			const cached = base64Cache.get(id);
			if (cached) {
				base64CacheBytes -= cached.bytes;
				base64Cache.delete(id);
			}
		}
	}
}

function bindAttachmentToCall(sessionId: string, ownerCallId: string, attachmentId: string): void {
	let calls = sessionCallAttachments.get(sessionId);
	if (!calls) {
		calls = new Map<string, string[]>();
		sessionCallAttachments.set(sessionId, calls);
	}
	const existing = calls.get(ownerCallId) ?? [];
	if (!existing.includes(attachmentId)) {
		existing.push(attachmentId);
		calls.set(ownerCallId, existing);
	}

	// Keep per-session attachment metadata bounded.
	let count = 0;
	for (const att of attachmentsById.values()) {
		if (att.sessionId === sessionId) count++;
	}
	if (count > MAX_ATTACHMENTS_PER_SESSION) {
		for (const [id, att] of attachmentsById.entries()) {
			if (att.sessionId === sessionId && id !== attachmentId) {
				attachmentsById.delete(id);
				const cached = base64Cache.get(id);
				if (cached) {
					base64CacheBytes -= cached.bytes;
					base64Cache.delete(id);
				}
				for (const [cId, idList] of calls.entries()) {
					const idx = idList.indexOf(id);
					if (idx !== -1) {
						idList.splice(idx, 1);
						if (idList.length === 0) calls.delete(cId);
					}
				}
				break;
			}
		}
	}
}

function normalizeCallIdForGoogle(id: string): string {
	return id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
}

function getAttachmentsForCall(sessionId: string, callId: string): TrustedAttachment[] {
	const calls = sessionCallAttachments.get(sessionId);
	if (!calls) return [];

	let ids = calls.get(callId);
	if (!ids) {
		// Fallback for normalized tool call IDs on google-generative-ai / google-vertex.
		for (const [storedCallId, storedIds] of calls.entries()) {
			if (normalizeCallIdForGoogle(storedCallId) === callId) {
				ids = storedIds;
				break;
			}
		}
	}
	if (!ids || ids.length === 0) return [];

	const out: TrustedAttachment[] = [];
	for (const id of ids) {
		const att = attachmentsById.get(id);
		if (att) out.push(att);
	}
	return out;
}

function sanitizeLabel(input: string): string {
	return input.replace(/[\x00-\x1f\x7f]/g, "?");
}

function resolveLocalPath(inputPath: string, cwd: string): { path: string } | { error: string } {
	if (!inputPath) return { error: "Path must not be empty." };
	if (inputPath.startsWith("file://")) {
		try {
			return { path: fileURLToPath(inputPath) };
		} catch (err) {
			return { error: `Invalid file:// URL: ${err instanceof Error ? err.message : String(err)}` };
		}
	}
	if (inputPath === "~") return { path: homedir() };
	if (inputPath.startsWith("~/")) return { path: resolve(homedir(), inputPath.slice(2)) };
	return { path: isAbsolute(inputPath) ? inputPath : resolve(cwd, inputPath) };
}

function detectMedia(filePath: string): { kind: MediaKind; mimeType: string } | null {
	const ext = extname(filePath).toLowerCase();
	if (VIDEO_MIMES[ext]) return { kind: "video", mimeType: VIDEO_MIMES[ext] };
	if (AUDIO_MIMES[ext]) return { kind: "audio", mimeType: AUDIO_MIMES[ext] };
	if (DOCUMENT_MIMES[ext]) return { kind: "document", mimeType: DOCUMENT_MIMES[ext] };
	return null;
}

function parseAndCanonicalizeYouTubeUrl(raw: string): { uri: string; videoId: string } | { error: string } {
	let u: URL;
	try {
		u = new URL(raw);
	} catch {
		return { error: `Invalid URL: ${sanitizeLabel(raw)}` };
	}
	if (u.protocol !== "https:") {
		return { error: "YouTube URL must use https://." };
	}
	if (u.username || u.password) {
		return { error: "YouTube URL must not contain credentials." };
	}
	if (u.port && u.port !== "443") {
		return { error: "YouTube URL must use the default HTTPS port." };
	}

	const host = u.hostname.toLowerCase();
	let videoId: string | null = null;
	if (host === "youtu.be") {
		const segs = u.pathname.split("/").filter(Boolean);
		if (segs.length === 1) videoId = segs[0];
	} else if (host === "youtube.com" || host === "www.youtube.com" || host === "m.youtube.com") {
		const segs = u.pathname.split("/").filter(Boolean);
		if (segs.length === 1 && segs[0] === "watch") {
			videoId = u.searchParams.get("v");
		} else if (segs.length === 2 && (segs[0] === "shorts" || segs[0] === "live" || segs[0] === "embed")) {
			videoId = segs[1];
		}
	}

	if (!videoId || !YOUTUBE_ID_RE.test(videoId)) {
		return { error: "Only standard YouTube video URLs (watch?v=, youtu.be/, shorts/, live/, embed/) are supported." };
	}
	return { uri: `https://www.youtube.com/watch?v=${videoId}`, videoId };
}

function parseOffsetSeconds(raw: string): number | null {
	if (!OFFSET_RE.test(raw)) return null;
	const n = Number(raw.slice(0, -1));
	return Number.isFinite(n) && n >= 0 ? n : null;
}

function formatSize(bytes: number): string {
	if (bytes < 1024) return `${bytes} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
	return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getGeminiMajorVersion(modelId: string): number | undefined {
	const match = modelId.toLowerCase().match(/gemini(?:-live)?-(\d+)/);
	if (!match) return undefined;
	return Number.parseInt(match[1], 10);
}

function checkModelSupport(
	model: { api?: string; id?: string; provider?: string } | undefined,
): { api: SupportedApi } | { error: string } {
	const api = model?.api as SupportedApi | undefined;
	if (!api || !SUPPORTED_APIS.has(api)) {
		return {
			error: `Current model (${model?.provider ?? "unknown"}/${model?.id ?? "unknown"}, api=${api ?? "none"}) does not support native Gemini media injection. Switch to a Gemini model (google-ai-plan, google, or google-vertex).`,
		};
	}
	if (api === "google-generative-ai" || api === "google-vertex") {
		const id = model?.id ?? "";
		const major = getGeminiMajorVersion(id);
		if (!id.toLowerCase().includes("gemini") || major === undefined || major < 3) {
			return {
				error: `Model ${model?.provider}/${id} does not support multimodal function responses (requires explicit Gemini 3+ model ID or google-interactions).`,
			};
		}
	}
	return { api };
}

function verifyMediaMagic(data: Buffer, mimeType: string): boolean {
	if (data.length < 4) return false;
	if (mimeType === "application/pdf") {
		return data.subarray(0, 5).toString("ascii") === "%PDF-";
	}
	if (mimeType === "video/mp4" || mimeType === "video/quicktime" || mimeType === "video/3gpp" || mimeType === "audio/mp4") {
		if (data.length < 8) return false;
		const box = data.subarray(4, 8).toString("ascii");
		return box === "ftyp" || box === "moov" || box === "mdat" || box === "wide" || box === "free";
	}
	if (mimeType === "video/webm" || mimeType === "audio/webm") {
		return data[0] === 0x1a && data[1] === 0x45 && data[2] === 0xdf && data[3] === 0xa3;
	}
	if (mimeType === "video/x-msvideo") {
		return data.length >= 12 && data.subarray(0, 4).toString("ascii") === "RIFF" && data.subarray(8, 12).toString("ascii") === "AVI ";
	}
	if (mimeType === "audio/wav") {
		return data.length >= 12 && data.subarray(0, 4).toString("ascii") === "RIFF" && data.subarray(8, 12).toString("ascii") === "WAVE";
	}
	if (mimeType === "audio/aiff") {
		if (data.length < 12 || data.subarray(0, 4).toString("ascii") !== "FORM") return false;
		const form = data.subarray(8, 12).toString("ascii");
		return form === "AIFF" || form === "AIFC";
	}
	if (mimeType === "audio/ogg" || mimeType === "audio/opus") {
		return data.subarray(0, 4).toString("ascii") === "OggS";
	}
	if (mimeType === "audio/flac") {
		return data.subarray(0, 4).toString("ascii") === "fLaC";
	}
	if (mimeType === "video/x-flv") {
		return data.subarray(0, 3).toString("ascii") === "FLV";
	}
	if (mimeType === "video/x-ms-wmv") {
		return data.length >= 8 && data[0] === 0x30 && data[1] === 0x26 && data[2] === 0xb2 && data[3] === 0x75 && data[4] === 0x8e && data[5] === 0x66 && data[6] === 0xcf && data[7] === 0x11;
	}
	if (mimeType === "audio/mpeg") {
		if (data.subarray(0, 3).toString("ascii") === "ID3") return true;
		return data[0] === 0xff && (data[1] & 0xe0) === 0xe0;
	}
	if (mimeType === "audio/aac") {
		if (data.subarray(0, 4).toString("ascii") === "ADIF") return true;
		if (data[0] === 0xff && (data[1] & 0xf0) === 0xf0) return true;
		return data.length >= 8 && data.subarray(4, 8).toString("ascii") === "ftyp";
	}
	if (mimeType === "video/mpeg") {
		if (data[0] === 0x00 && data[1] === 0x00 && data[2] === 0x01 && (data[3] === 0xba || data[3] === 0xb3)) return true;
		return data[0] === 0x47;
	}
	return false;
}

/**
 * Open once (non-blocking to avoid FIFO hangs, O_NOFOLLOW by default), verify regular file,
 * content magic bytes, and size bounds without re-opening.
 */
async function readBoundedFile(
	filePath: string,
	maxBytes: number,
	expectedMimeType: string,
	expectedIdentity?: FileIdentity,
): Promise<{ base64: string; identity: FileIdentity } | { error: string }> {
	const allowSymlinks = process.env.PI_GEMINI_MEDIA_ALLOW_SYMLINKS === "1";
	const flags =
		fsConstants.O_RDONLY |
		(fsConstants.O_NONBLOCK ?? 0) |
		(!allowSymlinks && fsConstants.O_NOFOLLOW ? fsConstants.O_NOFOLLOW : 0);
	let fh;
	try {
		fh = await open(filePath, flags);
	} catch (err) {
		const code = (err as NodeJS.ErrnoException)?.code;
		if (code === "ENOENT") return { error: `File not found: ${sanitizeLabel(basename(filePath))}` };
		if (code === "ELOOP") {
			return { error: `Refusing to follow symlink ${sanitizeLabel(basename(filePath))} (set PI_GEMINI_MEDIA_ALLOW_SYMLINKS=1 to allow).` };
		}
		return { error: `Cannot open ${sanitizeLabel(basename(filePath))} (${code ?? "IO error"}).` };
	}

	try {
		const st = await fh.stat();
		if (!st.isFile()) {
			return { error: `Not a regular file: ${sanitizeLabel(basename(filePath))}` };
		}
		if (st.size === 0) {
			return { error: `File is empty (0 B): ${sanitizeLabel(basename(filePath))}` };
		}
		if (st.size > maxBytes) {
			const limitMb = (maxBytes / (1024 * 1024)).toFixed(0);
			return {
				error: `File ${sanitizeLabel(basename(filePath))} is ${formatSize(st.size)}, exceeding the inline limit of ${limitMb} MiB. Trim/compress with ffmpeg or raise PI_GEMINI_MEDIA_MAX_MB.`,
			};
		}

		const chunks: Buffer[] = [];
		let totalRead = 0;
		const buf = Buffer.allocUnsafe(Math.min(64 * 1024, maxBytes + 1));
		while (true) {
			const { bytesRead } = await fh.read(buf, 0, buf.length, null);
			if (bytesRead === 0) break;
			totalRead += bytesRead;
			if (totalRead > maxBytes) {
				const limitMb = (maxBytes / (1024 * 1024)).toFixed(0);
				return { error: `File grew past inline limit (${limitMb} MiB) during read.` };
			}
			chunks.push(Buffer.from(buf.subarray(0, bytesRead)));
		}

		if (totalRead === 0) {
			return { error: `File is empty (0 B): ${sanitizeLabel(basename(filePath))}` };
		}

		const data = Buffer.concat(chunks, totalRead);
		if (!verifyMediaMagic(data, expectedMimeType)) {
			return {
				error: `File content of ${sanitizeLabel(basename(filePath))} does not match expected ${expectedMimeType} format.`,
			};
		}
		const sha256 = createHash("sha256").update(data).digest("hex");
		const identity: FileIdentity = {
			dev: Number(st.dev),
			ino: Number(st.ino),
			size: totalRead,
			sha256,
		};

		if (expectedIdentity && identity.sha256 !== expectedIdentity.sha256) {
			return { error: `File ${sanitizeLabel(basename(filePath))} changed after original attachment; skipping replay upload.` };
		}

		return { base64: data.toString("base64"), identity };
	} catch (err) {
		return { error: `Failed reading ${sanitizeLabel(basename(filePath))}: ${err instanceof Error ? err.message : String(err)}` };
	} finally {
		await fh.close().catch(() => {});
	}
}

function resolveMimeForApi(mimeType: string, api: SupportedApi): string {
	if (api === "google-vertex" && VERTEX_MIME_OVERRIDES[mimeType]) {
		return VERTEX_MIME_OVERRIDES[mimeType];
	}
	return mimeType;
}

async function resolveAttachmentBase64(att: TrustedAttachment): Promise<{ base64: string } | { warning: string }> {
	const cached = cacheGet(att.id);
	if (cached) return { base64: cached };
	if (!att.path) return { warning: `[pi-gemini-media skipped ${att.label}: missing file path]` };

	const loaded = await readBoundedFile(att.path, getMaxFileBytes(), att.mimeType, att.fileIdentity);
	if ("error" in loaded) {
		return { warning: `[pi-gemini-media skipped ${att.label}: ${loaded.error}]` };
	}
	cacheSet(att.id, loaded.base64);
	return { base64: loaded.base64 };
}

function buildInteractionsBlockFromData(
	att: TrustedAttachment,
	base64?: string,
): Record<string, unknown> {
	const block: Record<string, unknown> = { type: att.kind };
	if (att.uri) {
		block.uri = att.uri;
		block.mime_type = att.mimeType;
	} else {
		block.mime_type = att.mimeType;
		block.data = base64;
	}

	if (att.kind === "video") {
		if (att.resolution) block.resolution = att.resolution;
		if (att.startOffset || att.endOffset || att.fps !== undefined) {
			const processing: Record<string, unknown> = { type: "static" };
			if (att.startOffset) processing.start_offset = att.startOffset;
			if (att.endOffset) processing.end_offset = att.endOffset;
			if (att.fps !== undefined) processing.fps = att.fps;
			block.processing = processing;
		}
	} else if (att.kind === "audio" && (att.startOffset || att.endOffset)) {
		const processing: Record<string, unknown> = { type: "static" };
		if (att.startOffset) processing.start_offset = att.startOffset;
		if (att.endOffset) processing.end_offset = att.endOffset;
		block.processing = processing;
	}

	return block;
}

function buildGenerateContentPartFromData(
	att: TrustedAttachment,
	api: SupportedApi,
	base64?: string,
): Record<string, unknown> {
	const mimeType = resolveMimeForApi(att.mimeType, api);
	if (att.uri) {
		return {
			fileData: {
				fileUri: att.uri,
				mimeType,
			},
		};
	}
	return {
		inlineData: {
			mimeType,
			data: base64,
		},
	};
}

async function hydrateInteractionsPayload(
	payload: Record<string, unknown>,
	sessionId: string,
): Promise<Record<string, unknown> | undefined> {
	if (!Array.isArray(payload.input)) return undefined;

	const steps = payload.input as Record<string, unknown>[];
	let budgetRemaining = getRequestBudgetBytes("google-interactions");
	let changed = false;

	// Hydrate newest attachments first so older turns gracefully degrade if request budget fills up.
	const hydratedByIndex = new Map<number, { blocks: Record<string, unknown>[]; warnings: string[] }>();

	for (let i = steps.length - 1; i >= 0; i--) {
		const step = steps[i];
		if (step?.type !== "function_result" || typeof step.call_id !== "string") continue;

		const atts = getAttachmentsForCall(sessionId, step.call_id);
		if (atts.length === 0) continue;

		const blocks: Record<string, unknown>[] = [];
		const warnings: string[] = [];

		for (const att of atts) {
			try {
				if (att.uri) {
					blocks.push(buildInteractionsBlockFromData(att));
					continue;
				}
				const cost = estimatedBase64Bytes(att.sizeBytes);
				if (cost > budgetRemaining) {
					warnings.push(`[pi-gemini-media omitted ${att.label}: request inline media budget exceeded]`);
					continue;
				}
				const resolved = await resolveAttachmentBase64(att);
				if ("warning" in resolved) {
					warnings.push(resolved.warning);
					continue;
				}
				if (resolved.base64.length > budgetRemaining) {
					warnings.push(`[pi-gemini-media omitted ${att.label}: request inline media budget exceeded]`);
					continue;
				}
				budgetRemaining -= resolved.base64.length;
				blocks.push(buildInteractionsBlockFromData(att, resolved.base64));
			} catch (err) {
				warnings.push(`[pi-gemini-media error for ${att.label}: ${err instanceof Error ? err.message : String(err)}]`);
			}
		}

		if (blocks.length > 0 || warnings.length > 0) {
			hydratedByIndex.set(i, { blocks, warnings });
			changed = true;
		}
	}

	if (!changed) return undefined;

	const newInput = steps.map((step, idx) => {
		const entry = hydratedByIndex.get(idx);
		if (!entry) return step;

		const { blocks, warnings } = entry;
		const existing = step.result;
		const baseItems: Record<string, unknown>[] = [];

		if (typeof existing === "string") {
			const mergedText = [existing, ...warnings].filter(Boolean).join("\n");
			if (mergedText) baseItems.push({ type: "text", text: mergedText });
		} else if (Array.isArray(existing)) {
			baseItems.push(...(existing as Record<string, unknown>[]));
			if (warnings.length > 0) {
				baseItems.push({ type: "text", text: warnings.join("\n") });
			}
		} else if (warnings.length > 0) {
			baseItems.push({ type: "text", text: warnings.join("\n") });
		}

		const nextResult = blocks.length > 0
			? [...baseItems, ...blocks]
			: baseItems.length === 1 && baseItems[0].type === "text" && typeof existing === "string"
				? baseItems[0].text
				: baseItems;

		return { ...step, result: nextResult };
	});

	return { ...payload, input: newInput };
}

async function hydrateGenerateContentPayload(
	payload: Record<string, unknown>,
	api: SupportedApi,
	sessionId: string,
): Promise<Record<string, unknown> | undefined> {
	if (!Array.isArray(payload.contents)) return undefined;

	const contents = payload.contents as Record<string, unknown>[];
	let budgetRemaining = getRequestBudgetBytes(api);
	let changed = false;

	const hydratedParts = new Map<string, { parts: Record<string, unknown>[]; warnings: string[] }>();

	for (let ci = contents.length - 1; ci >= 0; ci--) {
		const content = contents[ci];
		if (!Array.isArray(content?.parts)) continue;
		const parts = content.parts as Record<string, unknown>[];

		for (let pi = parts.length - 1; pi >= 0; pi--) {
			const fnResp = parts[pi]?.functionResponse as Record<string, unknown> | undefined;
			if (!fnResp || typeof fnResp.id !== "string") continue;

			const atts = getAttachmentsForCall(sessionId, fnResp.id);
			if (atts.length === 0) continue;

			const extraParts: Record<string, unknown>[] = [];
			const warnings: string[] = [];

			for (const att of atts) {
				try {
					if (att.uri) {
						extraParts.push(buildGenerateContentPartFromData(att, api));
						continue;
					}
					const cost = estimatedBase64Bytes(att.sizeBytes);
					if (cost > budgetRemaining) {
						warnings.push(`[pi-gemini-media omitted ${att.label}: request inline media budget exceeded]`);
						continue;
					}
					const resolved = await resolveAttachmentBase64(att);
					if ("warning" in resolved) {
						warnings.push(resolved.warning);
						continue;
					}
					if (resolved.base64.length > budgetRemaining) {
						warnings.push(`[pi-gemini-media omitted ${att.label}: request inline media budget exceeded]`);
						continue;
					}
					budgetRemaining -= resolved.base64.length;
					extraParts.push(buildGenerateContentPartFromData(att, api, resolved.base64));
				} catch (err) {
					warnings.push(`[pi-gemini-media error for ${att.label}: ${err instanceof Error ? err.message : String(err)}]`);
				}
			}

			if (extraParts.length > 0 || warnings.length > 0) {
				hydratedParts.set(`${ci}:${pi}`, { parts: extraParts, warnings });
				changed = true;
			}
		}
	}

	if (!changed) return undefined;

	const newContents = contents.map((content, ci) => {
		if (!Array.isArray(content?.parts)) return content;
		let contentChanged = false;
		const newParts = (content.parts as Record<string, unknown>[]).map((part, pi) => {
			const entry = hydratedParts.get(`${ci}:${pi}`);
			if (!entry) return part;
			contentChanged = true;

			const fnResp = part.functionResponse as Record<string, unknown>;
			const respObj = (fnResp.response as Record<string, unknown> | undefined) ?? {};
			const existingParts = Array.isArray(fnResp.parts) ? (fnResp.parts as Record<string, unknown>[]) : [];
			const existingOutput = typeof respObj.output === "string" ? respObj.output : "";
			const mergedOutput = [existingOutput, ...entry.warnings].filter(Boolean).join("\n");

			return {
				...part,
				functionResponse: {
					...fnResp,
					response: mergedOutput ? { ...respObj, output: mergedOutput } : respObj,
					...(entry.parts.length > 0 || existingParts.length > 0
						? { parts: [...existingParts, ...entry.parts] }
						: {}),
				},
			};
		});
		return contentChanged ? { ...content, parts: newParts } : content;
	});

	return { ...payload, contents: newContents };
}

const readMediaTool = defineTool({
	name: "read_media",
	label: "Read Media",
	description:
		"Attach a local video, audio, PDF file, or public YouTube URL for native multimodal perception by Gemini (visual frames + audio track + speech/sound). Works with google-ai-plan (Interactions API), Gemini 3+ API, and Vertex AI.",
	promptSnippet: "Attach local video/audio/PDF or YouTube URL for native Gemini perception",
	promptGuidelines: [
		"Use read_media (not read) for local video (.mp4, .mov, .webm, .avi, .mpeg, .flv, .wmv, .3gp), audio (.mp3, .wav, .m4a, .aac, .ogg, .opus, .flac, .aiff), PDF (.pdf), or YouTube URLs when running on a Gemini model.",
		"Works natively both when called directly and when called inside a codemode script.",
	],
	parameters: Type.Object({
		path: Type.Optional(
			Type.String({
				description: "Path to a local video, audio, or PDF file (relative, absolute, ~/, or file://). Mutually exclusive with url.",
			}),
		),
		url: Type.Optional(
			Type.String({
				description: "Public HTTPS YouTube video URL (watch?v=, youtu.be/, shorts/, live/, embed/). Mutually exclusive with path.",
			}),
		),
		resolution: Type.Optional(
			Type.Union(
				[
					Type.Literal("low"),
					Type.Literal("medium"),
					Type.Literal("high"),
					Type.Literal("ultra_high"),
				],
				{ description: "Video resolution hint (Interactions API only, video only)." },
			),
		),
		startOffset: Type.Optional(
			Type.String({ description: 'Clip start offset in seconds with "s" suffix, e.g. "10.5s" (Interactions API only, video/audio only).' }),
		),
		endOffset: Type.Optional(
			Type.String({ description: 'Clip end offset in seconds with "s" suffix, e.g. "30s" (Interactions API only, video/audio only).' }),
		),
		fps: Type.Optional(
			Type.Number({ description: "Video frame sampling rate in FPS, > 0 and <= 60 (Interactions API only, video only)." }),
		),
	}),

	async execute(_toolCallId, params, _signal, _onUpdate, ctx) {
		const support = checkModelSupport(ctx.model);
		if ("error" in support) {
			return { content: [{ type: "text", text: support.error }], isError: true };
		}
		const { api } = support;

		const hasPath = typeof params.path === "string" && params.path.length > 0;
		const hasUrl = typeof params.url === "string" && params.url.length > 0;
		if (hasPath === hasUrl) {
			return {
				content: [{ type: "text", text: "Provide exactly one of 'path' (local file) or 'url' (YouTube URL)." }],
				isError: true,
			};
		}

		// Validate clip / processing options.
		const hasClipOptions =
			params.resolution !== undefined ||
			params.startOffset !== undefined ||
			params.endOffset !== undefined ||
			params.fps !== undefined;

		if (hasClipOptions && api !== "google-interactions") {
			return {
				content: [
					{
						type: "text",
						text: `Options resolution/startOffset/endOffset/fps are only supported on google-interactions (current api: ${api}).`,
					},
				],
				isError: true,
			};
		}

		let startSec: number | undefined;
		let endSec: number | undefined;
		if (params.startOffset !== undefined) {
			const parsed = parseOffsetSeconds(params.startOffset);
			if (parsed === null) {
				return {
					content: [{ type: "text", text: `Invalid startOffset "${sanitizeLabel(params.startOffset)}". Use non-negative seconds with "s" suffix, e.g. "10.5s".` }],
					isError: true,
				};
			}
			startSec = parsed;
		}
		if (params.endOffset !== undefined) {
			const parsed = parseOffsetSeconds(params.endOffset);
			if (parsed === null) {
				return {
					content: [{ type: "text", text: `Invalid endOffset "${sanitizeLabel(params.endOffset)}". Use non-negative seconds with "s" suffix, e.g. "30s".` }],
					isError: true,
				};
			}
			endSec = parsed;
		}
		if (startSec !== undefined && endSec !== undefined && endSec <= startSec) {
			return {
				content: [{ type: "text", text: `endOffset (${params.endOffset}) must be greater than startOffset (${params.startOffset}).` }],
				isError: true,
			};
		}
		if (params.fps !== undefined && (!Number.isFinite(params.fps) || params.fps <= 0 || params.fps > 60)) {
			return {
				content: [{ type: "text", text: `Invalid fps (${params.fps}). Expected a finite number > 0 and <= 60.` }],
				isError: true,
			};
		}

		const sessionId = ctx.sessionManager.getSessionId();
		const attachmentId = randomUUID();
		let attachment: TrustedAttachment;
		let summary: string;

		if (hasUrl) {
			const yt = parseAndCanonicalizeYouTubeUrl(params.url!);
			if ("error" in yt) {
				return { content: [{ type: "text", text: yt.error }], isError: true };
			}
			attachment = {
				id: attachmentId,
				sessionId,
				kind: "video",
				mimeType: "video/mp4",
				label: `youtube:${yt.videoId}`,
				uri: yt.uri,
				sizeBytes: 0,
				...(params.resolution && { resolution: params.resolution }),
				...(params.startOffset && { startOffset: params.startOffset }),
				...(params.endOffset && { endOffset: params.endOffset }),
				...(params.fps !== undefined && { fps: params.fps }),
			};
			summary = `Attached YouTube video (${yt.uri}) for native Gemini perception.`;
		} else {
			const resolved = resolveLocalPath(params.path!, ctx.cwd);
			if ("error" in resolved) {
				return { content: [{ type: "text", text: resolved.error }], isError: true };
			}
			const absPath = resolved.path;
			const media = detectMedia(absPath);
			if (!media) {
				return {
					content: [
						{
							type: "text",
							text: `Unsupported media extension for ${sanitizeLabel(basename(absPath))}. Supported: video (mp4/m4v/mov/webm/avi/mpeg/mpg/flv/wmv/3gp), audio (mp3/wav/m4a/aac/ogg/oga/opus/flac/aiff/aif/weba), pdf.`,
						},
					],
					isError: true,
				};
			}

			if (media.kind !== "video" && (params.resolution !== undefined || params.fps !== undefined)) {
				return {
					content: [{ type: "text", text: `Options resolution/fps apply only to video (got ${media.kind}).` }],
					isError: true,
				};
			}
			if (media.kind === "document" && (params.startOffset !== undefined || params.endOffset !== undefined)) {
				return {
					content: [{ type: "text", text: "Options startOffset/endOffset apply only to video or audio." }],
					isError: true,
				};
			}

			const maxBytes = getMaxFileBytes();
			const loaded = await readBoundedFile(absPath, maxBytes, media.mimeType);
			if ("error" in loaded) {
				return { content: [{ type: "text", text: loaded.error }], isError: true };
			}

			const label = sanitizeLabel(basename(absPath));
			attachment = {
				id: attachmentId,
				sessionId,
				kind: media.kind,
				mimeType: media.mimeType,
				label,
				path: absPath,
				sizeBytes: loaded.identity.size,
				fileIdentity: loaded.identity,
				...(params.resolution && { resolution: params.resolution }),
				...(params.startOffset && { startOffset: params.startOffset }),
				...(params.endOffset && { endOffset: params.endOffset }),
				...(params.fps !== undefined && { fps: params.fps }),
			};
			cacheSet(attachmentId, loaded.base64);

			const effectiveMime = resolveMimeForApi(media.mimeType, api);
			summary = `Attached ${media.kind} ${label} (${formatSize(loaded.identity.size)}, ${effectiveMime}) for native Gemini perception.`;
		}

		attachmentsById.set(attachmentId, attachment);
		return {
			content: [{ type: "text", text: summary }],
			details: {
				attachmentId,
				kind: attachment.kind,
				mimeType: attachment.mimeType,
				label: attachment.label,
				sizeBytes: attachment.sizeBytes,
			},
		};
	},
});

export default function (pi: ExtensionAPI) {
	pi.registerTool(readMediaTool);

	// Bind trusted attachment IDs directly to the originating tool call (or enclosing codemode call).
	pi.on("tool_result", (event, ctx) => {
		if (event.toolName !== "read_media" || event.isError) return;
		const details = event.details as { attachmentId?: unknown } | undefined;
		if (!details || typeof details.attachmentId !== "string") return;

		const att = attachmentsById.get(details.attachmentId);
		if (!att) return;

		const sessionId = ctx.sessionManager.getSessionId();
		if (att.sessionId !== sessionId) return;

		const ownerCallId = event.parentToolCallId ?? event.toolCallId;
		bindAttachmentToCall(sessionId, ownerCallId, att.id);
	});

	pi.on("before_provider_request", async (event, ctx) => {
		const support = checkModelSupport(ctx.model);
		if ("error" in support) return undefined;
		if (!event.payload || typeof event.payload !== "object") return undefined;

		const sessionId = ctx.sessionManager.getSessionId();
		const payload = event.payload as Record<string, unknown>;

		try {
			if (support.api === "google-interactions") {
				return await hydrateInteractionsPayload(payload, sessionId);
			}
			return await hydrateGenerateContentPayload(payload, support.api, sessionId);
		} catch {
			return undefined;
		}
	});

	pi.on("session_shutdown", (_event, ctx) => {
		const sessionId = ctx?.sessionManager?.getSessionId?.();
		if (sessionId) clearSessionState(sessionId);
	});
}
