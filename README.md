# pi-native-kit

A lean, zero-dependency monorepo of **KISS native extensions** for [Pi Coding Agent](https://github.com/earendil-works/pi), powered directly by your existing Pi logins (`google-ai-plan` & `openai-codex`) — no third-party API keys, no browser cookies, no heavy dependencies.

## Included Extensions (4 Independent KISS Modules)

| Extension | Tools / Commands | What It Does | Requires |
| --- | --- | --- | --- |
| `extensions/gemini-media.ts` | `read_media` | Native **video (frames + audio)**, **audio**, and **PDF** perception (trusted call-ID binding, `codemode: "only"` safe, SHA-256 verified LRU cache) | `google-ai-plan`, `google` (Gemini 3+), or `google-vertex` |
| `extensions/native-web.ts` | `web_search`, `fetch_url` | Live web search (Gemini `google_search` + Codex `web_search`) and server-side URL/PDF reading (Gemini `url_context`) | `google-ai-plan` and/or `openai-codex` |
| `extensions/native-image.ts` | `generate_image` | Native image generation & reference-image editing (PNG/JPEG/WebP, transparent background, exclusive disk write) | `openai-codex` |
| `extensions/native-usage.ts` | `/usage`, `check_usage` | Live Codex quota (5h/7d remaining %, reset countdown, footer status) + Gemini local 5h/24h/7d usage & 429 tracking | `openai-codex` and/or `google-ai-plan` |

## Install

Install all 4 extensions in one command:

```bash
pi install git:github.com/xeronsh/pi-native-kit
```

### Selective Loading (Optional)

Each extension is completely standalone. Disable any module you don't need in `~/.pi/agent/settings.json`:

```json
{
  "packages": [
    {
      "source": "git:github.com/xeronsh/pi-native-kit",
      "extensions": ["extensions/*.ts", "!extensions/native-image.ts"]
    }
  ]
}
```

## Quick Usage

Sign in inside Pi:

```text
/login google-ai-plan
/login openai-codex
```

Then use naturally in chat or commands:

- **Usage**: run `/usage` (zero LLM tokens) or ask *"check my codex and gemini usage"*
- **Web**: *"search the latest Node.js LTS release"* / *"read https://example.com"*
- **Media**: *"watch ./demo.mp4 and describe the visuals and speech"* / *"transcribe ./note.m4a"*
- **Images**: *"generate a minimal 1024x1024 transparent PNG icon of a blue prism"*

## Configuration (Optional)

| Env Var | Default | Extension | Description |
| --- | --- | --- | --- |
| `PI_GEMINI_MEDIA_MAX_MB` | `20` (cap `64`) | `gemini-media` | Max raw file size per inline attachment (MiB) |
| `PI_GEMINI_MEDIA_REQUEST_MAX_MB` | `48` / `18` | `gemini-media` | Aggregate base64 media budget per request (MiB) |
| `PI_NATIVE_IMAGE_DIR` | `<tmpdir>/pi-native-image` | `native-image` | Default output directory when `outputPath` is omitted |

## Requirements

- Pi Coding Agent `>=1.6.0` (Node.js `>=22.19.0`)
- `/login google-ai-plan` and/or `/login openai-codex`

## Notes

- **Codex usage** calls `chatgpt.com/backend-api/wham/usage` using your Pi `openai-codex` OAuth token.
- **Gemini usage**: Google's `generative-language.peruserquota` OAuth scope does not expose a remote remaining-quota percentage API, so `native-usage` reports accurate local 5h/24h/7d request & token metrics from `~/.pi/agent/sessions/` plus live 429 rate-limit tracking.

## License

[MIT](./LICENSE)
