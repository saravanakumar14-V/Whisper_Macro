<div align="center">

# WhisperMacro

**Local-first demo-to-code workflow compiler for Windows 11.**

Record a browser or desktop demo once with voice narration → compile it locally to deterministic Python → replay at **0 LLM calls** → self-heal drifted selectors and **permanently patch the `.py` file on disk**.

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Windows 11](https://img.shields.io/badge/Platform-Windows%2011-0078D4?logo=windows&logoColor=white)
![100% Local](https://img.shields.io/badge/Privacy-100%25%20Local%20%C2%B7%200%20API%20Keys-10B981)
![Ollama + faster-whisper](https://img.shields.io/badge/Stack-Ollama%20%2B%20faster--whisper-F59E0B)
![MIT License](https://img.shields.io/badge/License-MIT-6366F1)

</div>

<p align="center">
  <img src="docs/assets/cli_self_heal_output.png" alt="Real WhisperMacro self-healing CLI output showing timing table and AST patch diff" width="900">
</p>

<p align="center">
  <img src="docs/assets/ui_drift_v1_vs_v2.png" alt="Live Playwright Chromium renders of mock_portal_v1.html vs drifted mock_portal_v2.html" width="900">
</p>

<p align="center">
  <img src="docs/assets/live_hud_and_demo.png" alt="Live Windows tkinter StatusHud pills overlaid on completed mock_portal_v2.html replay" width="900">
</p>

---

## Why WhisperMacro?

Paying per-step VLM or agent tokens to click the same button every morning is slow, expensive, and unpredictable. WhisperMacro compiles your demonstration **once** into plain, inspectable Python:

- **0-token happy path** — compiled macros replay deterministically via Playwright and Windows UI Automation (`uiautomation`). No LLM runs unless a selector actually times out.
- **Permanent disk self-healing** — when a UI ships a redesign, local `qwen3:4b` returns strict JSON `{"selector": "..."}` and a span-exact AST patcher updates **only** that step's literal in `macros/<name>.py`. The next run is back to 0 LLM calls.
- **Hybrid browser + native Windows UIA** — record Chromium DOM events and native desktop apps (`Notepad`, WPF, WinForms, etc.) in a single trace with automatic Chromium window deduplication.
- **100% local & privacy-first** — zero paid APIs, zero cloud calls. Passwords are masked inside the browser JS listener and UIA `IsPassword` check before leaving the capture boundary.

---

## How It Works

```mermaid
flowchart LR
    REC["wm record / daemon<br/>Playwright + UIA + 16 kHz mic"] --> TR["trace.json + audio.wav"]
    TR --> WH["faster-whisper (CPU int8)<br/>unloaded before Ollama"]
    WH --> AL["aligner.py<br/>audio offset + fill coalescing"]
    AL --> CO["Ollama qwen3:4b<br/>AST safety validator"]
    CO --> PY["macros/&lt;name&gt;.py"]
    PY --> T0["Tier 0: MacroRuntime<br/>Playwright / UIA (0 LLM calls)"]
    T0 -->|"TimeoutError"| T1["Tier 1: healer.py<br/>Ollama JSON {selector} -> AST patch"]
    T1 -->|"disabled / failed<br/>(non-secret only)"| T2["Tier 2: mcp_bridge.py<br/>Freefall MCP stdio JSON-RPC"]
```

1. **Record (`wm record` / `wm daemon`)** — Captures Playwright DOM interactions (`click`, debounced `fill`/`change`, allow-listed `Enter`/`Tab`/`Escape`, `navigate`) and/or Windows UIA desktop controls alongside 16 kHz mono WAV narration. Password inputs (`input[type="password"]`, `autocomplete="*password*"`, visibility-toggled fields tracked via `WeakSet`, and UIA `IsPassword` controls) emit `"[REDACTED]"` without ever reading raw values.
2. **Transcribe & Align (`faster-whisper` + `aligner.py`)** — Peak-normalizes quiet laptop mics (`0.002 <= peak < 0.35`, capped at `25.0x` gain), transcribes locally on CPU (`tiny.en`, `int8`, `condition_on_previous_text=False`), caches `transcript.json` with audio size/mtime/model validation, and frees Whisper (`del model; gc.collect()`) before Ollama starts. `aligner.py` coalesces consecutive typing-burst `fill` frames and attaches nearby spoken segments (`[-2.0s, +1.5s]`).
3. **Compile (`qwen3:4b` + AST Validator)** — Streams NDJSON from local Ollama (`num_ctx: 8192`, `temperature: 0.6`, `top_p: 0.95`, `top_k: 20`, `num_predict: 4096`) to generate standalone Python under `macros/<name>.py`. Enforces `ast.parse()`, an explicit import allow-list, banned dynamic-execution checks, and confirms every recorded `step_id` is present (with 1 automatic feedback retry). Redacted secrets compile to `os.environ["WM_SECRET_<STEP>"]` with `is_secret=True`.
4. **Replay & Permanently Self-Heal (`wm run`)** —
   - **Tier 0**: Executes deterministically via Playwright / `DesktopController` at 0 LLM calls.
   - **Tier 1**: On `TimeoutError`, prunes visible interactive DOM elements, asks local `qwen3:4b` for strict JSON `{"selector": "..."}` (`num_predict: 1024`), retries, and span-patches `macros/<name>.py` atomically (`os.replace`) while preserving formatting and comments.
   - **Tier 2 (Optional)**: If Tier 1 is disabled (`--no-heal`) or fails, forwards non-secret steps to any stdio MCP server (e.g., Freefall MCP). Secret steps fail closed.

---

## Measured Self-Healing Benchmark

Measured live on **Windows 11**, **local Ollama `qwen3:4b`** (6 GB VRAM budget, `num_ctx: 8192`), against `tests/fixtures/mock_portal_v1.html` and `mock_portal_v2.html` (renamed button `id`, `class`, `data-testid`, visible text, and shifted DOM layout):

| Run | Target | `steps_executed` | `healed_steps` | `llm_calls` | Duration |
|---|---|---:|---:|---:|---:|
| Run 1 | `mock_portal_v1.html` (happy path) | 4 | 0 | 0 | `1119.7 ms` |
| Run 2 | `mock_portal_v2.html` (UI drifted, live `qwen3:4b` heal + AST patch) | 4 | 1 | 1 | `22951.3 ms` |
| Run 3 | `mock_portal_v2.html` (patched replay) | 4 | 0 | 0 | **`269.7 ms`** |

Diff written automatically to `macros/portal_demo.py`:

```diff
-    wm.click(selector='[data-testid="submit-btn"]', intent="submit order", step_id="step_4")
+    wm.click(selector='[data-testid="confirm-order-cta"]', intent="submit order", step_id="step_4")
```

*(Mock-healer timings in the terminal screenshot above run faster because they bypass real `qwen3:4b` inference, and `scripts/demo.py` runs 3 steps vs. 4 steps in the recorded `portal_demo` trace; the table above reports live `qwen3:4b` latency.)*

---

## Prerequisites & Setup

### Prerequisites
- **Windows 11** (Playwright browser flows work cross-platform; `uiautomation` desktop capture is Windows-only via `sys_platform == "win32"`)
- **Python 3.11+**
- **Git**
- **[Ollama](https://ollama.com/)** running locally with `qwen3:4b` pulled (fits comfortably in 6 GB VRAM at `num_ctx: 8192`):
  ```powershell
  ollama pull qwen3:4b
  ```

### Installation (PowerShell)

```powershell
git clone https://github.com/saravanakumar14-V/Whisper_Macro.git
cd Whisper_Macro
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"
playwright install chromium
```

### Verify Installation in 30 Seconds

```powershell
# Self-contained v1 -> drifted v2 (healed) -> v2 (0-token replay) demo
# Works immediately with the deterministic mock healer; add --live for real qwen3:4b
python scripts/demo.py

# Check Windows microphone devices and measure live signal level
wm devices --probe

# Run the full offline test suite (no mic or Ollama required)
pytest -m "not live"
```

---

## Quickstart & CLI Reference

```powershell
# 1. Verify your microphone picks up clear speech
wm devices --probe

# 2. Record a workflow (browser + 16 kHz mono mic narration)
wm record portal_demo --url https://example.com

# 3. Compile locally (faster-whisper tiny.en on CPU + Ollama qwen3:4b)
wm compile portal_demo

# 4. Replay deterministically (0 LLM calls on happy path; heals & patches on drift)
wm run portal_demo

# 5. Optional: run the global hotkey daemon with the floating StatusHud pill
wm daemon --hotkey "<ctrl>+<shift>+r"
```

### Command Reference

| Command | Key Flags & Defaults |
|---|---|
| `wm devices` | `--probe` (record 1.0s from default mic and print RMS / max amplitude) |
| `wm record <name>` | `--url about:blank`, `--device <idx_or_name>`, `--mode {browser,desktop,hybrid}` (default `browser`), `--no-audio` |
| `wm daemon` | `--hotkey "<ctrl>+<shift>+r"`, `--url about:blank`, `--device <idx_or_name>`, `--no-hud` |
| `wm compile <name>` | `--model qwen3:4b`, `--no-audio`, `--whisper-model tiny.en`, `--whisper-device {cpu,cuda}` (default `cpu`), `--force-transcribe`, `--ollama-url http://localhost:11434`, `--think` |
| `wm run <name>` | `--headless`, `--no-heal`, `--model qwen3:4b`, `--timeout-ms 3000`, `--ollama-url http://localhost:11434`, `--mcp-fallback "<cmd>"`, `--mcp-tool <name>` |

### Hybrid Desktop Mode

Capture native Windows UI Automation controls alone or alongside Chromium:

```powershell
wm record notepad_flow --mode desktop
wm record invoice_flow --mode hybrid --url https://portal.example.com
```

In `hybrid` mode, clicks targeting the Chromium window are filtered out of `DesktopRecorder` to prevent duplicate events. Desktop actions compile to `wm.desktop_click`, `wm.desktop_type`, and `wm.desktop_hotkey` using ordered `uia:` selectors (`uia:automation_id=...`, `uia:role=...[name="..."]`, `uia:class=...[name="..."]`).

### Freefall MCP Tier-2 Fallback

When Tier-0 times out and Tier-1 Ollama healing is disabled (`--no-heal`) or fails, `wm run` can delegate non-secret steps over stdio JSON-RPC 2.0 to an MCP server (such as Freefall MCP):

```powershell
wm run portal_demo --mcp-fallback "freefall mcp"
wm run portal_demo --mcp-fallback "freefall mcp" --mcp-tool execute_action
```

Commands are parsed with `shlex.split(..., posix=(os.name != "nt"))` and launched with `shell=False`. Secret steps fail closed and are **never** forwarded to MCP.

> [!TIP]
> **Troubleshooting & Tips**
> - **Near-silent mic / empty transcript**: `wm record` warns automatically when recorded RMS `< 25`. Run `wm devices --probe`, pick the right mic with `--device <index>`, or upgrade transcription accuracy with `wm compile <name> --whisper-model base.en`.
> - **Redacted password steps**: Generated macros read `os.environ["WM_SECRET_<STEP>"]` (e.g., `$env:WM_SECRET_STEP_3 = "..."` before running `wm run <name>`). Missing variables fail cleanly with exit code `1`.
> - **First-time Hugging Face download**: `transcriber.py` sets `HF_HUB_DISABLE_XET=1` and `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to avoid Windows symlink warnings and Xet stalls.

---

## Security & Privacy

- **Zero paid APIs / 100% local**: uses CPU `faster-whisper` (`tiny.en`, `int8`) and local Ollama (`qwen3:4b`). Whisper is unloaded (`del model; gc.collect()`) before any Ollama request.
- **In-browser & UIA password masking**: `input[type="password"]`, `autocomplete` containing `"password"`, visibility-toggled fields tracked in a `WeakSet`, and UIA `IsPassword` controls emit `"[REDACTED]"` without ever reading raw values.
- **No secret logging or MCP leakage**: `MacroRuntime.fill`, `select_or_change`, and `desktop_type` never log field values, and Tier-2 MCP fallback fails closed for secret steps (`is_secret=True` or password/secret heuristics).
- **AST-validated codegen**: rejects `eval`, `exec`, `compile`, `__import__`, `os.system`, `os.popen`, `subprocess.*` with non-`False` `shell=...`, relative imports, and enforces an explicit import allow-list (`whispermacro`, `os`, `datetime`, `pathlib`, `re`, `time`, `json`, `math`).
- **Strict JSON healer boundary**: Ollama's selector healer may only return `{"selector": "<non-empty str>"}` (max 512 chars, no null bytes, no extra keys) — never executable Python.

---

## Project Structure

```text
Whisper_Macro/
├── docs/assets/                # Screenshots rendered in this README
├── scripts/demo.py             # CWD-independent 1-command self-healing demo
├── src/whispermacro/
│   ├── schema.py               # Trace / TraceEvent dataclasses & atomic JSON/JSONL I/O
│   ├── audio.py                # 16 kHz mono mic recorder, device listing & RMS probe
│   ├── recorder.py             # Playwright DOM recorder + in-browser password masking
│   ├── desktop.py              # Windows UIA recorder & controller (IsPassword-safe)
│   ├── transcriber.py          # faster-whisper CPU int8 + peak norm + fingerprint cache
│   ├── aligner.py              # Audio-offset alignment + typing-burst fill coalescing
│   ├── compiler.py             # Ollama qwen3:4b streaming compiler + AST validator
│   ├── healer.py               # DOM pruner, strict JSON healer & span-exact AST patcher
│   ├── runtime.py              # Tier-0/1/2 MacroRuntime + RunStats
│   ├── mcp_bridge.py           # Zero-dependency stdio MCP JSON-RPC 2.0 client
│   ├── hud.py                  # Thread-local borderless tkinter StatusHud + NullHud
│   ├── daemon.py               # GlobalHotKeys toggle daemon (main-thread safe)
│   └── cli.py                  # `wm` CLI entry point
└── tests/                      # Offline unit/integration tests + mock_portal v1/v2
```

---

## License

MIT License — see [LICENSE](LICENSE).
