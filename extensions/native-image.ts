import { randomBytes } from "node:crypto";
import { constants as fsConstants } from "node:fs";
import { lstat, mkdir, open, realpath, stat, unlink } from "node:fs/promises";
import { homedir } from "node:os";
import { basename, dirname, extname, isAbsolute, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { Api, Model } from "@earendil-works/pi-ai";
import { defineTool, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";

type OutputFormat = "png" | "jpeg" | "webp";

const DEFAULT_CODEX_BASE_URL = "https://chatgpt.com/backend-api";
const MAX_PROMPT_CHARS = 16_000;
const MAX_REF_IMAGES = 4;
const MAX_REF_IMAGE_BYTES = 10 * 1024 * 1024;
const MAX_TOTAL_REF_IMAGE_BYTES = 24 * 1024 * 1024;
const MAX_SSE_BYTES = 64 * 1024 * 1024;
const MAX_ERROR_BODY_BYTES = 64 * 1024;
const MAX_DECODED_IMAGE_BYTES = 32 * 1024 * 1024;
const MAX_INLINE_IMAGE_BYTES = 4 * 1024 * 1024;
const REQUEST_TIMEOUT_MS = 180_000;

function resolveCodexResponsesUrl(baseUrl: string | undefined): string {
	const normalized = (baseUrl || DEFAULT_CODEX_BASE_URL).replace(/\/+$/, "");
	if (normalized.endsWith("/codex/responses")) return normalized;
	if (normalized.endsWith("/codex")) return `${normalized}/responses`;
	return `${normalized}/codex/responses`;
}

function getDefaultOutputDir(): string {
	const xdgCache = process.env.XDG_CACHE_HOME?.trim();
	if (xdgCache) return join(xdgCache, "pi-native-image");
	return join(homedir(), ".pi", "agent", "cache", "native-image");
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

function detectImageFormat(buf: Buffer): { format: OutputFormat; mimeType: string } | null {
	if (
		buf.length >= 8 &&
		buf[0] === 0x89 &&
		buf[1] === 0x50 &&
		buf[2] === 0x4e &&
		buf[3] === 0x47 &&
		buf[4] === 0x0d &&
		buf[5] === 0x0a &&
		buf[6] === 0x1a &&
		buf[7] === 0x0a
	) {
		return { format: "png", mimeType: "image/png" };
	}
	if (buf.length >= 3 && buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff) {
		return { format: "jpeg", mimeType: "image/jpeg" };
	}
	if (
		buf.length >= 12 &&
		buf[0] === 0x52 &&
		buf[1] === 0x49 &&
		buf[2] === 0x46 &&
		buf[3] === 0x46 &&
		buf[8] === 0x57 &&
		buf[9] === 0x45 &&
		buf[10] === 0x42 &&
		buf[11] === 0x50
	) {
		return { format: "webp", mimeType: "image/webp" };
	}
	return null;
}

function resolveUserPath(inputPath: string, cwd: string): { path: string } | { error: string } {
	if (!inputPath) return { error: "Path must not be empty." };
	if (inputPath.startsWith("file://")) {
		try {
			return { path: fileURLToPath(inputPath) };
		} catch {
			return { error: "Invalid file:// URL." };
		}
	}
	if (inputPath === "~") return { path: homedir() };
	if (inputPath.startsWith("~/")) return { path: resolve(homedir(), inputPath.slice(2)) };
	return { path: isAbsolute(inputPath) ? inputPath : resolve(cwd, inputPath) };
}

async function readReferenceImage(
	filePath: string,
	remainingBudget: number,
): Promise<{ dataUrl: string; mimeType: string; bytes: number } | { error: string }> {
	const allowSymlinks = process.env.PI_NATIVE_IMAGE_ALLOW_SYMLINKS === "1";
	const flags =
		fsConstants.O_RDONLY |
		(fsConstants.O_NONBLOCK ?? 0) |
		(!allowSymlinks && fsConstants.O_NOFOLLOW ? fsConstants.O_NOFOLLOW : 0);
	let fh;
	try {
		fh = await open(filePath, flags);
	} catch (err) {
		const code = (err as NodeJS.ErrnoException)?.code;
		if (code === "ELOOP") {
			return { error: `Refusing to follow symlink reference image ${basename(filePath)} (set PI_NATIVE_IMAGE_ALLOW_SYMLINKS=1 to allow).` };
		}
		return { error: `Cannot open reference image ${basename(filePath)} (${code ?? "IO error"}).` };
	}

	try {
		const st = await fh.stat();
		if (!st.isFile()) return { error: `Not a regular file: ${basename(filePath)}` };
		if (st.size === 0) return { error: `Reference image is empty: ${basename(filePath)}` };
		const limit = Math.min(MAX_REF_IMAGE_BYTES, remainingBudget);
		if (st.size > limit) {
			return { error: `Reference image ${basename(filePath)} exceeds size budget (${formatSize(limit)}).` };
		}

		const chunks: Buffer[] = [];
		let total = 0;
		const buf = Buffer.allocUnsafe(64 * 1024);
		while (true) {
			const { bytesRead } = await fh.read(buf, 0, buf.length, null);
			if (bytesRead === 0) break;
			total += bytesRead;
			if (total > limit) {
				return { error: `Reference image ${basename(filePath)} grew past size budget during read.` };
			}
			chunks.push(Buffer.from(buf.subarray(0, bytesRead)));
		}

		const raw = Buffer.concat(chunks, total);
		const detected = detectImageFormat(raw);
		if (!detected) {
			return { error: `Unsupported image format for ${basename(filePath)} (expected PNG, JPEG, or WebP).` };
		}
		return {
			dataUrl: `data:${detected.mimeType};base64,${raw.toString("base64")}`,
			mimeType: detected.mimeType,
			bytes: total,
		};
	} finally {
		await fh.close().catch(() => {});
	}
}

function pickCodexModel(ctx: ExtensionContext, overrideId?: string): Model<Api> | undefined {
	const available = ctx.modelRegistry.getAvailable?.() ?? ctx.modelRegistry.getAll?.() ?? [];
	const models = available.filter((m) => m.provider === "openai-codex");
	if (models.length === 0) return undefined;
	if (overrideId) return models.find((m) => m.id === overrideId);
	if (ctx.model?.provider === "openai-codex") return ctx.model;
	return (
		models.find((m) => m.id.includes("luna")) ??
		models.find((m) => m.id.includes("sol")) ??
		models[0]
	);
}

/**
 * Never echo raw OAuth / registry error messages into tool output or transcripts.
 */
async function resolveCodexAuth(
	ctx: ExtensionContext,
	model: Model<Api>,
): Promise<{ headers: Record<string, string> }> {
	const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(model);
	if (!resolved.ok) {
		throw new Error("Not authenticated for openai-codex (token missing or refresh failed). Run /login openai-codex.");
	}
	const headers: Record<string, string> = { ...(resolved.headers ?? {}) };
	const authKey = Object.keys(headers).find((k) => k.toLowerCase() === "authorization");
	let token = resolved.apiKey ?? "";
	if (!token && authKey) {
		token = headers[authKey].replace(/^Bearer\s+/i, "");
	}
	if (!token && !authKey) {
		throw new Error("Missing credentials for openai-codex. Run /login openai-codex.");
	}
	if (!authKey && token) {
		headers.Authorization = `Bearer ${token}`;
	}
	const hasAccount = Object.keys(headers).some((k) => k.toLowerCase() === "chatgpt-account-id");
	if (!hasAccount) {
		const accountId = extractAccountIdFromJwt(token);
		if (accountId) headers["chatgpt-account-id"] = accountId;
	}
	return { headers };
}

function safeCodeToken(val: unknown): string | undefined {
	if (typeof val === "number" && Number.isFinite(val)) return String(val);
	if (typeof val === "string" && /^[a-zA-Z0-9_.-]{1,64}$/.test(val.trim())) return val.trim();
	return undefined;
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
				throw new Error("Upstream error response too large.");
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
		const raw = await readBoundedText(res, MAX_ERROR_BODY_BYTES);
		const parsed = JSON.parse(raw) as Record<string, unknown>;
		const errObj = (parsed.error && typeof parsed.error === "object" ? parsed.error : parsed) as Record<string, unknown>;
		const code = safeCodeToken(errObj.code) ?? safeCodeToken(errObj.type) ?? safeCodeToken(errObj.status);
		if (code) parts.push(`code=${code}`);
	} catch {
		// Never leak raw error body
	}
	if (reqId) parts.push(`req=${reqId}`);
	return parts.join(" ");
}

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

async function ensurePrivateOwnedDir(dirPath: string): Promise<{ dir: string } | { error: string }> {
	await mkdir(dirPath, { recursive: true, mode: 0o700 });
	const lst = await lstat(dirPath);
	if (lst.isSymbolicLink() || !lst.isDirectory()) {
		return { error: `Output directory must be a real directory, not a symlink: ${dirPath}` };
	}
	const real = await realpath(dirPath);
	const rst = await stat(real);
	if (typeof process.getuid === "function" && rst.uid !== process.getuid()) {
		return { error: `Output directory is not owned by the current user: ${real}` };
	}
	return { dir: real };
}

async function resolveOutputFilePath(
	requestedPath: string | undefined,
	cwd: string,
	actualFormat: OutputFormat,
): Promise<{ path: string } | { error: string }> {
	const ext = actualFormat === "jpeg" ? ".jpg" : `.${actualFormat}`;
	const generatedName = `img-${Date.now()}-${randomBytes(3).toString("hex")}${ext}`;

	if (!requestedPath) {
		const envDir = process.env.PI_NATIVE_IMAGE_DIR?.trim();
		const targetDir = envDir
			? ((resolveUserPath(envDir, cwd) as { path?: string }).path || getDefaultOutputDir())
			: getDefaultOutputDir();
		const checked = await ensurePrivateOwnedDir(targetDir);
		if ("error" in checked) return checked;
		return { path: join(checked.dir, generatedName) };
	}

	const resolved = resolveUserPath(requestedPath, cwd);
	if ("error" in resolved) return resolved;

	const target = resolved.path;
	try {
		const st = await lstat(target);
		if (st.isSymbolicLink()) {
			return { error: `Refusing to write through symlink path: ${target}` };
		}
		if (st.isDirectory()) {
			const checked = await ensurePrivateOwnedDir(target);
			if ("error" in checked) return checked;
			return { path: join(checked.dir, generatedName) };
		}
		return { error: `Output file already exists (refusing to overwrite): ${target}` };
	} catch (err) {
		if ((err as NodeJS.ErrnoException)?.code !== "ENOENT") {
			return { error: `Cannot inspect output path ${target}.` };
		}
	}

	if (requestedPath.endsWith("/") || requestedPath.endsWith("\\")) {
		const checked = await ensurePrivateOwnedDir(target);
		if ("error" in checked) return checked;
		return { path: join(checked.dir, generatedName) };
	}

	const parentChecked = await ensurePrivateOwnedDir(dirname(target));
	if ("error" in parentChecked) return parentChecked;
	const base = basename(target);
	const currentExt = extname(base).toLowerCase();
	return { path: join(parentChecked.dir, currentExt ? base : `${base}${ext}`) };
}

async function writeExclusivePrivateFile(filePath: string, data: Buffer): Promise<void> {
	const flags =
		fsConstants.O_WRONLY |
		fsConstants.O_CREAT |
		fsConstants.O_EXCL |
		(fsConstants.O_NOFOLLOW ?? 0);
	const fh = await open(filePath, flags, 0o600);
	let writeFailed = false;
	try {
		await fh.writeFile(data);
	} catch (err) {
		writeFailed = true;
		throw err;
	} finally {
		await fh.close().catch(() => {});
		if (writeFailed) {
			await unlink(filePath).catch(() => {});
		}
	}
}

function formatSize(bytes: number): string {
	if (bytes < 1024) return `${bytes} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
	return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

const generateImageOutputSchema = Type.Object({
	path: Type.String(),
	mimeType: Type.String(),
	bytes: Type.Number(),
	model: Type.String(),
	size: Type.Optional(Type.String()),
	quality: Type.Optional(Type.String()),
	background: Type.Optional(Type.String()),
	revisedPrompt: Type.Optional(Type.String()),
});

const generateImageTool = defineTool({
	name: "generate_image",
	label: "Generate Image",
	description:
		"Generate or edit images (PNG, JPEG, WebP, with optional transparent background and reference images) using your existing Pi openai-codex OAuth login. Saves the result privately (0600) to disk and returns structured metadata.",
	promptSnippet: "Generate or edit images via native Codex login",
	promptGuidelines: [
		"Use generate_image to create or edit images (pass referenceImages[] to edit existing PNG/JPEG/WebP files). In codemode scripts, read the returned path with tools.read() and show it with image() when needed.",
	],
	parameters: Type.Object({
		prompt: Type.String({ description: "Detailed image generation or editing prompt." }),
		referenceImages: Type.Optional(
			Type.Array(Type.String(), {
				description: `Up to ${MAX_REF_IMAGES} local reference PNG/JPEG/WebP file paths for editing or style reference.`,
			}),
		),
		outputPath: Type.Optional(
			Type.String({ description: "Optional output file path or directory. Existing files are never overwritten." }),
		),
		format: Type.Optional(
			Type.Union([Type.Literal("png"), Type.Literal("jpeg"), Type.Literal("webp")], {
				description: 'Output image format (default: "png").',
			}),
		),
		size: Type.Optional(
			Type.Union(
				[Type.Literal("auto"), Type.Literal("1024x1024"), Type.Literal("1024x1536"), Type.Literal("1536x1024")],
				{ description: 'Output dimensions (default: "auto").' },
			),
		),
		quality: Type.Optional(
			Type.Union([Type.Literal("auto"), Type.Literal("low"), Type.Literal("medium"), Type.Literal("high")], {
				description: 'Rendering quality (default: "auto").',
			}),
		),
		background: Type.Optional(
			Type.Union([Type.Literal("auto"), Type.Literal("transparent"), Type.Literal("opaque")], {
				description: 'Background mode (default: "auto"; "transparent" requires png or webp).',
			}),
		),
		model: Type.Optional(Type.String({ description: "Optional openai-codex routing model ID override." })),
		inline: Type.Optional(
			Type.Boolean({
				description: "Attach an inline image preview for non-codemode tool calls if under 4 MiB (default: true).",
			}),
		),
	}),
	outputSchema: generateImageOutputSchema,

	async execute(_toolCallId, params, signal, _onUpdate, ctx) {
		const prompt = params.prompt.trim();
		if (!prompt) {
			return { content: [{ type: "text", text: "Prompt must not be empty." }], isError: true };
		}
		if (prompt.length > MAX_PROMPT_CHARS) {
			return {
				content: [{ type: "text", text: `Prompt exceeds ${MAX_PROMPT_CHARS} character limit.` }],
				isError: true,
			};
		}

		const requestedFormat: OutputFormat = params.format ?? "png";
		if (params.background === "transparent" && requestedFormat === "jpeg") {
			return {
				content: [{ type: "text", text: 'background="transparent" requires format="png" or "webp" (JPEG has no alpha channel).' }],
				isError: true,
			};
		}

		const model = pickCodexModel(ctx, params.model);
		if (!model) {
			return {
				content: [
					{
						type: "text",
						text: params.model
							? `Model "${params.model}" not found under openai-codex.`
							: "generate_image requires OpenAI Codex login. Run /login openai-codex.",
					},
				],
				isError: true,
			};
		}

		const userContent: Array<Record<string, unknown>> = [{ type: "input_text", text: prompt }];
		if (Array.isArray(params.referenceImages) && params.referenceImages.length > 0) {
			if (params.referenceImages.length > MAX_REF_IMAGES) {
				return {
					content: [{ type: "text", text: `At most ${MAX_REF_IMAGES} reference images are supported.` }],
					isError: true,
				};
			}
			let totalRefBytes = 0;
			for (const refPath of params.referenceImages) {
				const resolved = resolveUserPath(refPath, ctx.cwd);
				if ("error" in resolved) {
					return { content: [{ type: "text", text: resolved.error }], isError: true };
				}
				const loaded = await readReferenceImage(resolved.path, MAX_TOTAL_REF_IMAGE_BYTES - totalRefBytes);
				if ("error" in loaded) {
					return { content: [{ type: "text", text: loaded.error }], isError: true };
				}
				totalRefBytes += loaded.bytes;
				userContent.push({ type: "input_image", image_url: loaded.dataUrl });
			}
		}

		let headers: Record<string, string>;
		try {
			({ headers } = await resolveCodexAuth(ctx, model));
		} catch (err) {
			return { content: [{ type: "text", text: err instanceof Error ? err.message : String(err) }], isError: true };
		}

		const endpoint = resolveCodexResponsesUrl(model.baseUrl);
		const imageTool: Record<string, unknown> = {
			type: "image_generation",
			output_format: requestedFormat,
		};
		if (params.size && params.size !== "auto") imageTool.size = params.size;
		if (params.quality && params.quality !== "auto") imageTool.quality = params.quality;
		if (params.background && params.background !== "auto") imageTool.background = params.background;

		const body = {
			model: model.id,
			instructions: "Use the image_generation tool to fulfill the user's image request.",
			input: [{ role: "user", content: userContent }],
			tools: [imageTool],
			store: false,
			stream: true,
		};

		const timeoutSignal = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
		const reqSignal = signal ? AbortSignal.any([signal, timeoutSignal]) : timeoutSignal;

		let finalItem: Record<string, unknown> | undefined;
		let assistantText = "";
		let completed = false;
		let terminalError: string | undefined;

		try {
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

			if (!res.ok) {
				return {
					content: [{ type: "text", text: `Codex image_generation failed (${await formatSafeHttpError(res)})` }],
					isError: true,
				};
			}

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
				if (type === "response.output_item.done") {
					const item = ev.item as Record<string, unknown> | undefined;
					if (item?.type === "image_generation_call" && typeof item.result === "string" && item.result.length > 0) {
						finalItem = item;
					}
				} else if (type === "response.output_text.delta" && typeof ev.delta === "string" && assistantText.length < 1000) {
					assistantText += ev.delta.slice(0, 1000 - assistantText.length);
				}
			});
		} catch (err) {
			return {
				content: [{ type: "text", text: `Codex image_generation error: ${err instanceof Error ? err.message : String(err)}` }],
				isError: true,
			};
		}

		if (terminalError) {
			return {
				content: [{ type: "text", text: `Codex image_generation failed (${terminalError}). No file was saved.` }],
				isError: true,
			};
		}
		if (!completed) {
			return {
				content: [{ type: "text", text: "Codex image_generation stream ended before completion. No file was saved." }],
				isError: true,
			};
		}

		if (!finalItem || typeof finalItem.result !== "string") {
			const note = assistantText.trim() ? ` Model message: ${assistantText.trim()}` : "";
			return {
				content: [{ type: "text", text: `No image was returned by Codex.${note}` }],
				isError: true,
			};
		}

		const imageBytes = Buffer.from(finalItem.result, "base64");
		if (imageBytes.length === 0 || imageBytes.length > MAX_DECODED_IMAGE_BYTES) {
			return {
				content: [{ type: "text", text: `Decoded image size (${formatSize(imageBytes.length)}) is invalid or exceeds 32 MiB.` }],
				isError: true,
			};
		}

		const detected = detectImageFormat(imageBytes);
		if (!detected) {
			return {
				content: [{ type: "text", text: "Returned data is not a valid PNG, JPEG, or WebP image." }],
				isError: true,
			};
		}

		const outResolved = await resolveOutputFilePath(params.outputPath, ctx.cwd, detected.format);
		if ("error" in outResolved) {
			return { content: [{ type: "text", text: outResolved.error }], isError: true };
		}

		try {
			await writeExclusivePrivateFile(outResolved.path, imageBytes);
		} catch (err) {
			const code = (err as NodeJS.ErrnoException)?.code;
			return {
				content: [{ type: "text", text: `Failed to write image to ${outResolved.path} (${code ?? "IO error"}).` }],
				isError: true,
			};
		}

		const reportedSize = typeof finalItem.size === "string" ? finalItem.size : undefined;
		const reportedQuality = typeof finalItem.quality === "string" ? finalItem.quality : undefined;
		const reportedBg = typeof finalItem.background === "string" ? finalItem.background : undefined;
		const revisedPrompt = typeof finalItem.revised_prompt === "string" ? finalItem.revised_prompt : undefined;

		const metaParts = [
			detected.mimeType,
			formatSize(imageBytes.length),
			reportedSize,
			reportedQuality ? `quality=${reportedQuality}` : undefined,
			reportedBg ? `bg=${reportedBg}` : undefined,
		].filter(Boolean);

		const summaryLines = [
			`Saved generated image to ${outResolved.path} (${metaParts.join(", ")})`,
			...(revisedPrompt ? [`Revised prompt: ${revisedPrompt}`] : []),
		];

		const attachInline =
			params.inline !== false &&
			imageBytes.length <= MAX_INLINE_IMAGE_BYTES &&
			Boolean(ctx.model?.input?.includes("image"));

		const content: Array<{ type: "text"; text: string } | { type: "image"; data: string; mimeType: string }> = [
			{ type: "text", text: summaryLines.join("\n") },
		];
		if (attachInline) {
			content.push({
				type: "image",
				data: finalItem.result,
				mimeType: detected.mimeType,
			});
		}

		const structured = {
			path: outResolved.path,
			mimeType: detected.mimeType,
			bytes: imageBytes.length,
			model: model.id,
			...(reportedSize ? { size: reportedSize } : {}),
			...(reportedQuality ? { quality: reportedQuality } : {}),
			...(reportedBg ? { background: reportedBg } : {}),
			...(revisedPrompt ? { revisedPrompt } : {}),
		};

		return {
			content,
			structuredContent: structured,
			details: structured,
		};
	},
});

export default function (pi: ExtensionAPI) {
	pi.registerTool(generateImageTool);
}
