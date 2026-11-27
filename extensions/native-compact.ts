import { type ThinkingLevel, uuidv7 } from "@earendil-works/pi-ai";
import { compact, type ExtensionAPI } from "@earendil-works/pi-coding-agent";

const DEFAULT_PROVIDER = "google-ai-plan";
const DEFAULT_MODEL_ID = "gemini-4-hydrogen";
const DEFAULT_THINKING: ThinkingLevel = "high";
const VALID_THINKING = new Set<ThinkingLevel>(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);

function parseTargetModel(): { disabled: boolean; provider: string; modelId: string } {
	const raw = process.env.PI_NATIVE_COMPACT_MODEL?.trim();
	if (!raw) return { disabled: false, provider: DEFAULT_PROVIDER, modelId: DEFAULT_MODEL_ID };
	if (raw.toLowerCase() === "off" || raw.toLowerCase() === "none") {
		return { disabled: true, provider: "", modelId: "" };
	}
	const slash = raw.indexOf("/");
	if (slash <= 0 || slash === raw.length - 1) {
		return { disabled: false, provider: DEFAULT_PROVIDER, modelId: raw };
	}
	return { disabled: false, provider: raw.slice(0, slash), modelId: raw.slice(slash + 1) };
}

function parseThinkingLevel(): ThinkingLevel {
	const raw = process.env.PI_NATIVE_COMPACT_THINKING?.trim().toLowerCase() as ThinkingLevel | undefined;
	if (raw && VALID_THINKING.has(raw)) return raw;
	return DEFAULT_THINKING;
}

export default function (pi: ExtensionAPI) {
	pi.on("session_before_compact", async (event, ctx) => {
		const target = parseTargetModel();
		if (target.disabled) return;

		const model = ctx.modelRegistry.find(target.provider, target.modelId);
		if (!model) return;

		const resolved = await ctx.modelRegistry.getApiKeyAndHeaders(model);
		if (!resolved.ok) {
			if (ctx.hasUI) {
				ctx.ui.notify(
					`native-compact: ${target.provider}/${target.modelId} unavailable (not authenticated); falling back to default compaction.`,
					"warning",
				);
			}
			return;
		}

		const thinkingLevel = parseThinkingLevel();
		if (ctx.hasUI) {
			ctx.ui.notify(
				`Compacting ${event.preparation.tokensBefore.toLocaleString()} tokens with ${model.provider}/${model.id} (${thinkingLevel})...`,
				"info",
			);
		}

		try {
			const result = await compact(
				event.preparation,
				model,
				resolved.apiKey,
				resolved.headers,
				event.customInstructions,
				event.signal,
				thinkingLevel,
				undefined,
				undefined,
				undefined,
				undefined,
				uuidv7(),
			);
			return { compaction: result };
		} catch {
			if (event.signal.aborted) return { cancel: true };
			if (ctx.hasUI) {
				ctx.ui.notify(
					`native-compact: ${model.provider}/${model.id} compaction failed; falling back to default compaction.`,
					"warning",
				);
			}
			return;
		}
	});
}
