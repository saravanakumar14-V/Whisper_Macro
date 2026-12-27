# WhisperMacro

Local-first demo-to-code workflow compiler for Windows 11.

Show a workflow once with voice narration -> compile it locally to deterministic Python -> replay at **0 LLM tokens** -> self-heal broken selectors only when the UI changes and **permanently patch the macro on disk**.

## Measured Self-Healing Benchmark

Measured locally on **Windows 11**, **local Ollama `qwen3:4b`** (6 GB VRAM budget, `num_ctx: 8192`), against `tests/fixtures/mock_portal_v1.html` and `mock_portal_v2.html` (renamed button ID, class, `data-testid`, text, and shifted layout):

| Run | Target | `steps_executed` | `healed_steps` | `llm_calls` | Duration |
|---|---|---:|---:|---:|---:|
| Run 1 | `mock_portal_v1.html` (happy path) | 4 | 0 | 0 | `1119.7 ms` |
| Run 2 | `mock_portal_v2.html` (UI drifted, live `qwen3:4b` heal + AST patch) | 4 | 1 | 1 | `22951.3 ms` |
| Run 3 | `mock_portal_v2.html` (patched replay) | 4 | 0 | 0 | **`269.7 ms`** |

Diff written automatically by the span-exact AST patcher:

```diff
-    wm.click(selector='[data-testid="submit-btn"]', intent="submit order", step_id="step_4")
+    wm.click(selector='[data-testid="confirm-order-cta"]', intent="submit order", step_id="step_4")
```

## Architecture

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

## Quickstart

```powershell
# 1. Check microphone devices and live signal level
wm devices --probe

# 2. Record a browser demo (+ voice narration)
wm record portal_demo --url https://example.com

# 3. Compile locally (faster-whisper tiny.en on CPU + Ollama qwen3:4b)
wm compile portal_demo

# 4. Run deterministically (0 LLM calls on happy path; heals & patches on drift)
wm run portal_demo

# 5. Optional: run the global hotkey daemon with floating status pill HUD
wm daemon --hotkey "<ctrl>+<shift>+r"
```

Run the self-contained 1-command demo (CWD-independent, mock healer by default, `--live` for real `qwen3:4b`):

```powershell
python scripts/demo.py --headless
```

## Hybrid Browser + Windows Desktop Mode

Capture native Windows UI Automation controls alongside Chromium using `--mode`:

```powershell
wm record invoice_flow --mode desktop
wm record invoice_flow --mode hybrid --url https://portal.example.com
```

In `hybrid` mode, clicks targeting the Chromium window are filtered out of `DesktopRecorder` to prevent duplicate events. Desktop steps compile to `wm.desktop_click`, `wm.desktop_type`, and `wm.desktop_hotkey` using ordered `uia:` selector candidates.

## Freefall MCP Tier-2 Fallback

If Tier-0 times out and Tier-1 local Ollama healing is disabled (`--no-heal`) or fails, `wm run` can delegate non-secret steps to any stdio MCP server (such as Freefall MCP):

```powershell
wm run portal_demo --mcp-fallback "freefall mcp"
wm run portal_demo --mcp-fallback "freefall mcp" --mcp-tool execute_action
```

Commands are parsed with `shlex.split(..., posix=(os.name != "nt"))` and spawned with `shell=False`. Secret steps fail closed and are **never** forwarded to MCP.

## Security & Privacy

- **Zero paid APIs / 100% local**: runs on CPU `faster-whisper` (`tiny.en`, `int8`) + local Ollama (`qwen3:4b`). Whisper is unloaded (`del model; gc.collect()`) before any Ollama call.
- **In-browser & UIA password masking**: `input[type="password"]`, `autocomplete="*password*"`, visibility-toggled password inputs (tracked via `WeakSet`), and UIA `IsPassword` controls emit `"[REDACTED]"` without ever reading raw secret values.
- **Env-injected secrets**: redacted inputs compile to `os.environ["WM_SECRET_<STEP>"]` with `is_secret=True` and are never logged or sent to MCP fallback.
- **AST-validated codegen**: rejects `eval`, `exec`, `compile`, `__import__`, `os.system`, `os.popen`, `subprocess(..., shell=...)`, relative imports, and enforces an explicit import allow-list.
- **Strict JSON healer boundary**: Ollama's selector healer may only return `{"selector": "..."}` — never executable Python.

## License

MIT License — see [LICENSE](LICENSE).
