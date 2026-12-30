# Denrei (`伝令`)

Fast, single-binary Wayland layer-shell **AI Button** daemon for Linux (`Umbriel` + `Noctalia` + `PipeWire`), built in Rust with zero GPU/VRAM overhead (strictly preserving discrete GPU `D3cold` sleep on hybrid laptops).

## Features

- **Hold-to-Dictate (`XF86Launch1` >= 200 ms)**: Captures microphone pre-roll from `t = 0 ms` (zero clipped syllables), displays a non-focus-stealing live waveform pill, transcribes offline on CPU via `whisper.cpp` (`AVX2` + `FMA`), and streams the AI answer inline.
- **Tap-to-Prompt (`XF86Launch1` < 200 ms)**: Opens a Spotlight-style floating prompt bar below Noctalia's top bar with pre-attached primary selection & active window chips.
- **Multi-Turn Follow-Ups**: Type a follow-up or hold `XF86Launch1` while viewing a response to dictate a voice follow-up in the same thread.
- **Raw Dictation Mode (`Shift + XF86Launch1`)**: Hold (or tap for hands-free toggle) to transcribe speech and type it directly into the focused Wayland/XWayland app via `zwlr_virtual_keyboard_v1` using Shift-immune dual-level Unicode XKB keymaps (preserving your clipboard).
- **OpenAI-Compatible & Antigravity (`agy -p`) Streaming**: Works out of the box with local `llm-router` (`http://127.0.0.1:8067/v1`, auto-discovering `/v1/models` and collapsing `<think>` / `reasoning_content` traces), cloud profiles (`OpenRouter`, `OpenAI`, `Gemini`), and Antigravity headless sessions (`agy -p`) via `[providers.agy]`.
- **Automatic Power & Connectivity Routing (`[routing]`)**: Enforces hard routing rules so battery and offline states stay fast and power-aware:
  - **Offline**: forces `local` with a small local model (`qwen` / `gemma`).
  - **Online + Battery**: forces `agy` (`kind = "agy"`) using Gemini (`gemini-4-hydrogen-low` / configured Gemini model) to keep the discrete GPU in `D3cold`.
  - **Online + AC**: uses your configured `default_provider` (e.g., `local`) and `default_model` (or allows cycling with `Ctrl+Tab` / `Alt+M`).
  - **Automatic Failover**: if the selected provider fails before producing output (e.g. local inference engine isn't running), Denrei falls back to other configured providers (`fallback_enabled = true`, optionally ordered via `fallback_providers = [...]`).
- **Noctalia Theme Sync**: Live-reloads `~/.config/denrei/theme.toml` generated from Noctalia's Material 3 palette templates.

## Configuration (`~/.config/denrei/config.toml`)

```toml
default_provider = "local"
default_model = "auto"

[routing]
enabled = true
fallback_enabled = true
# fallback_providers = ["agy", "openrouter"] # optional explicit fallback order
offline_provider = "local"
offline_model_patterns = ["qwen", "gemma"]
battery_provider = "agy"
battery_model = "gemini-4-hydrogen-low"

[providers.local]
kind = "openai"
base_url = "http://127.0.0.1:8067/v1"
model = "auto"

[providers.agy]
kind = "agy"
model = "gemini-4-hydrogen-low"
```

## Quick Commands

```fish
# Download default offline Whisper model (base.en, ~142 MB)
denrei model download base.en

# Sync Noctalia color palette
denrei init-theme

# Start background daemon (or enable via systemd --user)
denrei daemon

# Keybind triggers (< 1 ms over Unix socket)
denrei ctl press --mode query
denrei ctl release
denrei ctl press --mode dictate
```

## Overlay Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `Enter` / `Shift+Enter` | Submit prompt or follow-up / Insert newline |
| `Esc` | Stop active stream (first press) or dismiss overlay |
| `Hold XF86Launch1` | Dictate voice follow-up into current conversation |
| `Alt+C` (or `Ctrl+C`) | Copy latest assistant response |
| `Alt+Y` | Copy latest fenced code block |
| `Ctrl+N` | Start new conversation |
| `Ctrl+T` | Expand / collapse model thinking trace |
| `Alt+S` / `Alt+W` / `Alt+V` | Toggle Selection / Active Window / Clipboard context chips |
| `Alt+M` / `Ctrl+Tab` | Cycle model / provider profile |
