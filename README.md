# pi-native-kit

A lean, zero-dependency collection of **5 independent KISS extensions** for [Pi Coding Agent](https://github.com/earendil-works/pi).

Each extension unlocks native capabilities of your existing Pi OAuth logins (**`google-ai-plan`** and **`openai-codex`**) — no Exa/Brave/Tavily API keys, no separate `OPENAI_API_KEY` or `GEMINI_API_KEY`, no browser-cookie scraping, and no bloated dependency trees.

## Design Principles

- **One file, one job**: Every extension lives in a single standalone file under `extensions/` with zero cross-imports and zero third-party runtime dependencies.
- **Reuses Pi's own OAuth**: Authenticates through `ctx.modelRegistry.getApiKeyAndHeaders()`, so Pi continues to own credential storage and automatic token refresh.
- **Prompt-cache friendly**: Out-of-band tools (`web_search`, `fetch_url`, `generate_image`, `check_usage`) never mutate your main conversation's system prompt or server-side tool schema, keeping prompt prefixes intact.
- **`codemode: "only"` ready**: Every tool works both directly and inside Pi's `codemode` sandbox.

## Overview

| Extension | Tools / Commands | Capabilities | Required Pi Login |
| --- | --- | --- | --- |
| [`gemini-media.ts`](#1-gemini-media--native-video-audio--pdf-perception) | `read_media` | Native video (frames + audio track), audio, PDF, and YouTube perception | `google-ai-plan`, `google` (Gemini 3+), or `google-vertex` |
| [`native-web.ts`](#2-native-web--native-web-search--url-reading) | `web_search`, `fetch_url` | Live web search (Codex-first + Gemini) and server-side webpage/PDF reading (Gemini `url_context`) | `openai-codex` and/or `google-ai-plan` |
| [`native-image.ts`](#3-native-image--native-image-generation--editing) | `generate_image` | Text-to-image and reference-image editing with PNG/JPEG/WebP & transparent alpha | `openai-codex` |
| [`native-usage.ts`](#4-native-usage--unified-subscription-usage-monitor) | `/usage`, `check_usage`, footer status | Live Codex 5h/7d + Antigravity 5h/7d quota, session cache hit rate, and local Gemini 5h/24h/7d usage | `openai-codex` and/or `google-ai-plan` |
| [`native-compact.ts`](#5-native-compact--fast-compaction-model-routing) | `session_before_compact` hook | Routes auto & `/compact` summarization to `google-ai-plan/gemini-4-hydrogen` (`high`) using Pi's native `compact()` engine | `google-ai-plan` |

## Install

Install all 5 extensions in one command:

```bash
pi install git:github.com/xeronsh/pi-native-kit
```

Try without installing:

```bash
pi -e git:github.com/xeronsh/pi-native-kit
```

Sign in to the providers you use inside Pi:

```text
/login google-ai-plan
/login openai-codex
```

### Selective Loading

Because each module is independent, you can enable or exclude individual files in `~/.pi/agent/settings.json`:

```json
{
  "packages": [
    {
      "source": "git:github.com/xeronsh/pi-native-kit",
      "extensions": [
        "extensions/*.ts",
        "!extensions/native-image.ts"
      ]
    }
  ]
}
```

---

## Extensions in Detail

### 1. `gemini-media` — Native Video, Audio & PDF Perception

**File:** `extensions/gemini-media.ts` · **Tool:** `read_media`

Pi's built-in `read` tool and message schema only carry `text` and `image` blocks. `gemini-media` lets Gemini models perceive raw video (both visual frames and audio/speech), standalone audio, PDFs, and public YouTube URLs natively — without `ffmpeg`, external STT, or bloating session JSONL files.

#### How it works
1. `read_media` validates the input, performs a single non-blocking bounded read (`O_RDONLY | O_NONBLOCK`), hashes the bytes (SHA-256), and returns only a short human-readable summary (`~80 bytes`). No base64 blobs or raw local paths are persisted to the transcript.
2. Each attachment is registered in an **extension-owned trusted map** bound to the originating `toolCallId` (or enclosing `codemode` call via `event.parentToolCallId`). Untrusted tool output cannot spoof a marker to read local files, and `codemode` JSON wrapping or output truncation cannot drop media.
3. On `before_provider_request`, the extension hydrates native wire blocks under a per-request aggregate base64 budget (prioritizing newest turns) and re-verifies SHA-256 if a cache entry had to be reloaded:
   - **`google-interactions`** (`google-ai-plan`): native `{ type: "video" | "audio" | "document", mime_type, data | uri }` inside `function_result`.
   - **`google-generative-ai` / `google-vertex`** (Gemini 3+): native `functionResponse.parts` with `inlineData` / `fileData`.
4. Switching to a non-Gemini model mid-session leaves only clean text summaries, so replay never fails.

#### Supported formats
- **Video**: `.mp4`, `.m4v`, `.mov`, `.webm`, `.avi`, `.mpeg`, `.mpg`, `.flv`, `.wmv`, `.3gp`, and public HTTPS YouTube video URLs (`watch?v=`, `youtu.be/`, `shorts/`, `live/`, `embed/`). (`.mkv` is not accepted by Gemini inline APIs.)
- **Audio**: `.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.oga`, `.opus`, `.flac`, `.aiff`, `.aif`, `.weba`
- **Document**: `.pdf`

#### Parameters (`read_media`)
Provide **exactly one** of `path` or `url`:

| Parameter | Type | Description |
| --- | --- | --- |
| `path` | `string` | Local file path (relative, absolute, `~/`, or `file://`) |
| `url` | `string` | Public HTTPS YouTube video URL |
| `resolution` | `"low" \| "medium" \| "high" \| "ultra_high"` | Video resolution hint (`google-interactions` only, video only) |
| `startOffset` / `endOffset` | `string` | Processing window with `s` suffix, e.g. `"10.5s"` / `"30s"` (`google-interactions` only, video/audio only; full inline file is still uploaded) |
| `fps` | `number` | Video sampling FPS, `> 0` and `<= 60` (`google-interactions` only, video only) |

#### Examples
```text
Watch ./bug-repro.mp4 and explain what happens on screen and what is spoken in the audio.
Transcribe ./meeting.m4a with timestamps.
Read ./architecture.pdf and summarize section 4.
Watch https://www.youtube.com/watch?v=... from 30s to 90s at low resolution.
```

---

### 2. `native-web` — Native Web Search & URL Reading

**File:** `extensions/native-web.ts` · **Tools:** `web_search`, `fetch_url`

A minimal replacement for multi-engine web plugins. Instead of juggling third-party search APIs, it invokes the provider-native search and URL-fetching capabilities included in your Google AI Plan and OpenAI Codex subscriptions.

#### `web_search`
- **Backends**:
  - `gemini`: Google Interactions API with `tools: [{ type: "google_search" }]` (defaults to `gemini-3.5-flash-lite` for speed)
  - `codex`: OpenAI Codex Responses API with `tools: [{ type: "web_search" }]`
- **Routing (`provider: "auto"`)**: Prefers **Codex** (`openai-codex`) by default when logged in, falling back to **Gemini** (`google-ai-plan`). Override per call with `provider: "gemini" | "codex"` or globally via `PI_NATIVE_WEB_PROVIDER`.
- **Batching**: Pass `queries: string[]` to execute up to **5 queries in parallel** and return grouped answers with deduplicated `Sources:` links.

| Parameter | Type | Description |
| --- | --- | --- |
| `query` / `queries` | `string` / `string[]` | Single query or up to 5 parallel queries |
| `provider` | `"auto" \| "gemini" \| "codex"` | Backend selection (default: `"auto"`) |
| `model` | `string` | Optional model ID override |
| `searchContextSize` | `"low" \| "medium" \| "high"` | Search context size hint (Codex only) |

#### `fetch_url`
- Uses Gemini's server-side `tools: [{ type: "url_context" }]` via `google-ai-plan` to read up to **5 public `http(s)` URLs** (web pages or online PDFs) without local headless browsers or scraping libraries.
- Rejects non-HTTP(S) schemes, embedded credentials, and localhost/private IP ranges.

| Parameter | Type | Description |
| --- | --- | --- |
| `url` / `urls` | `string` / `string[]` | Single URL or up to 5 public URLs |
| `prompt` | `string` | Optional extraction or Q&A instruction |
| `model` | `string` | Optional `google-ai-plan` model ID override |

---

### 3. `native-image` — Native Image Generation & Editing

**File:** `extensions/native-image.ts` · **Tool:** `generate_image`

Generates and edits images directly through your `openai-codex` subscription (`chatgpt.com/backend-api/codex/responses` with `tools: [{ type: "image_generation" }]`) — usable even when your main conversation is running on Gemini or another provider.

#### Highlights
- **Text-to-image & editing**: Supply up to **4 local reference images** (PNG/JPEG/WebP, ≤10 MiB each) to edit, restyle, or compose.
- **Native alpha transparency**: Request `background: "transparent"` with `png` or `webp` for clean icons and cutouts.
- **Safe file output**: Verifies real PNG/JPEG/WebP magic bytes, writes privately (`0600`, `O_EXCL | O_NOFOLLOW`, private cache dir) with automatic cleanup on write failure, and exposes `outputSchema` / `structuredContent` for `codemode` scripts.

| Parameter | Type | Description |
| --- | --- | --- |
| `prompt` | `string` | Detailed generation or editing prompt (required) |
| `referenceImages` | `string[]` | Up to 4 local PNG/JPEG/WebP file paths |
| `outputPath` | `string` | Output file path or directory (defaults to `PI_NATIVE_IMAGE_DIR` or system temp dir) |
| `format` | `"png" \| "jpeg" \| "webp"` | Output format (default: `"png"`) |
| `size` | `"auto" \| "1024x1024" \| "1024x1536" \| "1536x1024"` | Output dimensions |
| `quality` | `"auto" \| "low" \| "medium" \| "high"` | Rendering quality |
| `background` | `"auto" \| "transparent" \| "opaque"` | Background mode (`"transparent"` requires `png` or `webp`) |
| `model` | `string` | Optional `openai-codex` routing model override |
| `inline` | `boolean` | Attach inline preview if ≤4 MiB (default: `true`; set `false` for batch scripts) |

---

### 4. `native-usage` — Unified Subscription Usage Monitor

**File:** `extensions/native-usage.ts` · **Command:** `/usage` · **Tool:** `check_usage`

One-command visibility into Codex, Antigravity / Google AI Ultra, and current session cache efficiency:

- **Session Cache**: Aggregates prompt cache reuse across the entire active session branch (`cacheRead / (input + cacheRead + cacheWrite)`, turn count, and `cache_warm` count) and updates live on every assistant turn.
- **OpenAI Codex (`openai-codex`)**: Queries live quota from `https://chatgpt.com/backend-api/wham/usage`, displaying plan type, **5h** and **7d** remaining percentages with progress bars, reset countdowns, and reset credits.
- **Antigravity / Google AI Ultra**: Reads your native `agy` OS keyring token (`secret-tool` on Linux / Keychain on macOS, with automatic zero-quota refresh via `agy models` on expiry — no T3 Code dependency) or local token files (`PI_ANTIGRAVITY_TOKEN_FILE`, `~/.gemini/antigravity-cli`, T3 Code fallback), and queries live Gemini & Claude 5h + Weekly quota pools from `daily-cloudcode-pa.googleapis.com`.
- **Compact Footer Status**: Displays `Codex 5h 72%·7d 81% | AGY Gem 5h 91%·7d 84% · Cl 5h 100%·7d 100% | Cache 79.2%` in the footer (60s quota cache, instant per-turn session cache refresh).

#### Usage
- Run `/usage`, `/usage codex`, `/usage gemini`, or `/usage agy` in Pi (consumes **0 LLM tokens**).
- Or ask the model naturally (e.g. *"check my usage"*), which calls `check_usage`.

#### Example output
```text
## Session Cache
- Hit rate: ██████████░░ 79.2% (read 12.37M / prompt 15.62M · 97 turns)

## OpenAI Codex (plan: plus)
- 5h  █████████░░░ 77% left (used 23%) · resets in 1h48m (11/28 02:15)
- 7d  ██████████░░ 82% left (used 18%) · resets in 6d10h (12/04 10:58)
- Info: resets available: 3

## Antigravity / Google AI Plan (Google AI Ultra)
- Gemini 5h  ███████████░ 91% left (used 9%) · resets in 1h4m (11/28 02:03)
- Gemini 7d  ██████████░░ 84% left (used 16%) · resets in 5d14h (12/03 15:03)
- Claude 5h  ████████████ 100% left (used 0%)
- Claude 7d  ████████████ 100% left (used 0%)
- Pi 5h : 142 reqs · 19.86M total (in 3.85M, cache 15.83M, out 176.9K · cache 80.4%)
```

---

### 5. `native-compact` — Fast Compaction Model Routing

**File:** `extensions/native-compact.ts` · **Hook:** `session_before_compact`

Routes both automatic and manual `/compact` summarization to `google-ai-plan/gemini-4-hydrogen` with `thinkingLevel: "high"` by calling Pi's own exported `compact()` engine — preserving Pi's exact structured summary prompt, split-turn handling, and `<read-files>` / `<modified-files>` tracking while saving main-model quota and running faster. Falls back cleanly to Pi's default compaction if unavailable.

---

## Configuration

All extensions work with zero config. Optional environment variables:

| Environment Variable | Default | Module | Description |
| --- | --- | --- | --- |
| `PI_GEMINI_MEDIA_MAX_MB` | `20` (hard cap `64`) | `gemini-media` | Max raw file size per inline attachment (MiB) |
| `PI_GEMINI_MEDIA_REQUEST_MAX_MB` | `48` (Interactions) / `18` (Gemini API & Vertex) | `gemini-media` | Aggregate base64 inline media budget per request (MiB) |
| `PI_NATIVE_WEB_PROVIDER` | `auto` (Codex first) | `native-web` | Default search backend (`codex` \| `gemini` \| `auto`) |
| `PI_NATIVE_IMAGE_DIR` | `~/.pi/agent/cache/native-image` | `native-image` | Default private output directory when `outputPath` is omitted |
| `PI_ANTIGRAVITY_TOKEN_FILE` | auto-discovered | `native-usage` | Optional path to an Antigravity OAuth token JSON file |
| `PI_ANTIGRAVITY_EMAIL` | auto (Ultra first) | `native-usage` | Pin a specific local Antigravity account email when multiple exist |
| `PI_GEMINI_MEDIA_ALLOW_SYMLINKS` | `0` (disallowed) | `gemini-media` | Set to `1` to allow symlink media paths |
| `PI_NATIVE_IMAGE_ALLOW_SYMLINKS` | `0` (disallowed) | `native-image` | Set to `1` to allow symlink reference image paths |
| `PI_NATIVE_COMPACT_MODEL` | `google-ai-plan/gemini-4-hydrogen` | `native-compact` | Compaction model (`provider/modelId`, or `off` to disable) |
| `PI_NATIVE_COMPACT_THINKING` | `high` | `native-compact` | Thinking level for compaction summaries (`off`..`max`) |

## Requirements

- Pi Coding Agent `>=1.6.1`
- Node.js `>=22.19.0`
- Authenticated via `/login google-ai-plan` and/or `/login openai-codex`

## Caveats

- `native-usage` queries OpenAI's private `chatgpt.com/backend-api/wham/usage` endpoint for Codex limits; if OpenAI changes that endpoint, Codex usage gracefully reports the error without affecting chat.
- `gemini-media` keeps attachment registries in memory for the active Pi process; after restarting Pi, earlier turns remain as clean text summaries rather than re-uploading local files from disk.

## License

[MIT](./LICENSE)
