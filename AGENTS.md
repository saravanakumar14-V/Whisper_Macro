# WhisperMacro — Engineering Rules

## Project Goal
Local-first demo-to-code workflow compiler for Windows 11 (Python 3.11+).
Pipeline: Record browser/OS actions + voice narration -> transcribe locally -> compile to deterministic Python -> run at 0-token cost -> self-heal selectors only on failure.

## Hardware & Local-Only Constraints
- Zero paid APIs or external cloud LLM calls.
- Target GPU budget: 6 GB VRAM / 16 GB RAM.
- Default Ollama model: `qwen3:4b-instruct` with `num_ctx: 8192`.
  - Omit `"think"` from Ollama payloads unless explicitly set (`think=True`/`think=False`) so non-thinking instruct models answer directly and thinking-only models (`qwen3:4b`) keep reasoning separated in `message.thinking`.
  - When `think=True`, default sampling to `temperature: 0.6`, `top_p: 0.95`. Otherwise use `temperature: 0.1` (`num_predict: 2048`) for compilation and `temperature: 0.0` (`num_predict: 256`) for selector healing.
- Strict VRAM lifecycle: never keep `faster-whisper` loaded in VRAM while calling Ollama. Unload Whisper (`del model; gc.collect()`) before any LLM request.

## Security & Safety Invariants
- NEVER record, log, or send raw values from password inputs (`input[type="password"]`). Mask them to `"[REDACTED]"` inside the capture listener before data leaves the browser.
- The self-healer LLM may ONLY return a strict JSON object (`{"selector": "..."}`), never arbitrary executable Python code.
- Never pass untrusted user or webpage strings to `shell=True`, `eval`, or `exec`.

## Repo Layout & Conventions
- `pyproject.toml`: package metadata + `wm` CLI entry point (`whispermacro.cli:main`).
- `src/whispermacro/`: typed, modular Python package (`schema.py`, `recorder.py`, `audio.py`, `cli.py`, later `transcriber.py`, `compiler.py`, `runtime.py`).
- `tests/`: `pytest` unit and integration tests with local HTML fixtures in `tests/fixtures/`.
- Keep interfaces explicitly typed (dataclasses / TypedDict / Pydantic) and errors explicit.

## Verification Standards
- Always activate or invoke the local venv: `.venv\Scripts\pytest -v`.
- Unit and integration tests must run offline and deterministically (mock microphone hardware in automated tests; keep live mic/Ollama tests opt-in).
- Never claim a command or test passed without running it and reporting exact output and exit codes.