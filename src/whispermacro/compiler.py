"""Local Ollama compiler turning aligned traces into validated Python macros."""

from __future__ import annotations

import ast
import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from whispermacro.aligner import AlignedTrace
from whispermacro.schema import _atomic_write_text

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:4b"
DEFAULT_NUM_CTX = 8192
DEFAULT_NUM_PREDICT = 4096
DEFAULT_COMPILE_TIMEOUT = 180.0
DEFAULT_COMPILE_TEMPERATURE = 0.6
DEFAULT_COMPILE_TOP_P = 0.95
DEFAULT_COMPILE_TOP_K = 20
DEFAULT_THINK_TEMPERATURE = 0.6
DEFAULT_THINK_TOP_P = 0.95
DEFAULT_THINK: bool | None = None

ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {"whispermacro", "os", "datetime", "pathlib", "re", "time", "json", "math"}
)
_BANNED_BUILTINS: frozenset[str] = frozenset({"eval", "exec", "__import__", "compile"})
_BANNED_OS_CALLS: frozenset[str] = frozenset({"system", "popen"})

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_PY_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```", flags=re.DOTALL | re.IGNORECASE
)

_SYSTEM_PROMPT = """You are WhisperMacro's local workflow compiler.
Convert the aligned browser trace JSON into a standalone Python macro module.

CRITICAL OUTPUT FORMAT:
Keep reasoning concise and brief. Start your final output with ```python and end with ```.
Do NOT write any explanation, analysis, summary, or prose before or after the code block.

Strict rules:
1. Define `def run_macro(wm: MacroRuntime) -> None:` containing every step in order.
2. Allowed imports ONLY: `whispermacro`, `os`, `datetime`, `pathlib`, `re`, `time`, `json`, `math`.
   Import `MacroRuntime, run_macro_cli` from `whispermacro.runtime`.
3. End with:
   if __name__ == "__main__":
       run_macro_cli(run_macro, __file__)
4. Every browser interaction calls `wm` with explicit keyword arguments `step_id`, `selector` (when applicable), and `intent`:
   - `wm.navigate(url="...", step_id="step_1")`
   - `wm.fill(selector="...", value=..., intent="...", step_id="step_2")`
   - `wm.click(selector="...", intent="...", step_id="step_3")`
   - `wm.select_or_change(selector="...", value=..., intent="...", step_id="step_4")`
   - `wm.keypress(key="...", intent="...", step_id="step_5")`
   For `event.target == "desktop"` (Windows UIA events), call:
   - `wm.desktop_click(selector="uia:...", intent="...", step_id="step_N")`
   - `wm.desktop_type(selector="uia:...", value=..., intent="...", step_id="step_N")`
   - `wm.desktop_hotkey(keys="ctrl+c", intent="...", step_id="step_N")`
5. Use the first entry of `event.selector_candidates` as `selector`.
6. Each `event.value` is only a sample captured during the demo. Whenever `narration` requests a dynamic value (e.g. "today's date"), replace the sample string with Python code (e.g. `date.today().isoformat()`).
7. For any event whose value is `"[REDACTED]"`, NEVER hardcode a secret; use `os.environ["WM_SECRET_<STEP_ID_UPPER>"]` AND pass `is_secret=True` (e.g. `step_3` -> `value=os.environ["WM_SECRET_STEP_3"], is_secret=True`).
8. Never use `eval`, `exec`, `compile`, `__import__`, `os.system`, or `subprocess`.

Example output:
```python
import os
from datetime import date
from whispermacro.runtime import MacroRuntime, run_macro_cli


def run_macro(wm: MacroRuntime) -> None:
    wm.navigate(url="https://example.local/", step_id="step_1")
    wm.fill(
        selector='[data-testid="date"]',
        value=date.today().isoformat(),
        intent="enter today's date",
        step_id="step_2",
    )
    wm.fill(
        selector='[data-testid="pw"]',
        value=os.environ["WM_SECRET_STEP_3"],
        intent="enter password",
        step_id="step_3",
        is_secret=True,
    )
    wm.click(
        selector='[data-testid="submit"]',
        intent="submit form",
        step_id="step_4",
    )


if __name__ == "__main__":
    run_macro_cli(run_macro, __file__)
```"""


class MacroValidationError(ValueError):
    """Raised when generated macro Python fails syntax, import, or safety checks."""


class CompilerError(RuntimeError):
    """Raised when Ollama compilation fails or exhausts retries."""


def extract_python_code(raw_text: str) -> str:
    """Strip reasoning tags and extract Python code from markdown fences if present."""
    cleaned = _THINK_TAG_RE.sub("", raw_text).strip()
    matches = _FENCED_PY_RE.findall(cleaned)
    if matches:
        return max(matches, key=len).strip() + "\n"
    return cleaned + ("\n" if cleaned else "")


class _MacroSafetyVisitor(ast.NodeVisitor):
    """AST validator enforcing import allow-list and banning unsafe dynamic execution."""

    def __init__(self) -> None:
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                self.violations.append(
                    f"Line {node.lineno}: disallowed import '{alias.name}'"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level > 0:
            self.violations.append(
                f"Line {node.lineno}: relative imports are disallowed"
            )
        elif node.module is None:
            self.violations.append(
                f"Line {node.lineno}: empty import module is disallowed"
            )
        else:
            root = node.module.split(".", 1)[0]
            if root not in ALLOWED_IMPORTS:
                self.violations.append(
                    f"Line {node.lineno}: disallowed import from '{node.module}'"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Name) and func.id in _BANNED_BUILTINS:
            self.violations.append(
                f"Line {node.lineno}: banned call '{func.id}()'"
            )
        elif isinstance(func, ast.Attribute):
            attr = func.attr
            if attr in _BANNED_BUILTINS and isinstance(func.value, ast.Name) and func.value.id == "builtins":
                self.violations.append(
                    f"Line {node.lineno}: banned call 'builtins.{attr}()'"
                )
            if isinstance(func.value, ast.Name) and func.value.id == "os" and attr in _BANNED_OS_CALLS:
                self.violations.append(
                    f"Line {node.lineno}: banned call 'os.{attr}()'"
                )
            if isinstance(func.value, ast.Name) and func.value.id == "subprocess":
                for kw in node.keywords:
                    if kw.arg == "shell":
                        if not (isinstance(kw.value, ast.Constant) and kw.value.value is False):
                            self.violations.append(
                                f"Line {node.lineno}: subprocess.{attr}(..., shell=...) is disallowed"
                            )
        self.generic_visit(node)


def validate_generated_macro(
    source: str,
    *,
    require_entrypoint: bool = True,
    expected_step_ids: Sequence[str] | None = None,
) -> ast.Module:
    """Parse and safety-validate generated Python macro source code."""
    if not source.strip():
        raise MacroValidationError("Generated macro source is empty.")

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise MacroValidationError(
            f"SyntaxError at line {exc.lineno}: {exc.msg}"
        ) from exc

    visitor = _MacroSafetyVisitor()
    visitor.visit(tree)

    run_macro_node: ast.FunctionDef | None = next(
        (
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_macro"
        ),
        None,
    )
    if require_entrypoint and run_macro_node is None:
        visitor.violations.append(
            "Missing required top-level function 'def run_macro(wm: MacroRuntime) -> None:'"
        )

    if visitor.violations:
        joined = "; ".join(visitor.violations)
        raise MacroValidationError(f"Macro validation failed: {joined}")

    if expected_step_ids and run_macro_node is not None:
        found_step_ids: set[str] = set()
        for node in ast.walk(run_macro_node):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if (
                    kw.arg == "step_id"
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                ):
                    found_step_ids.add(kw.value.value)
        missing = [sid for sid in expected_step_ids if sid not in found_step_ids]
        if missing:
            raise MacroValidationError(
                f"Generated macro omitted recorded steps: {missing}"
            )

    return tree


def _build_user_prompt(aligned: AlignedTrace) -> str:
    payload = json.dumps(aligned.to_dict(), indent=2, ensure_ascii=False)
    return (
        "Compile the following aligned WhisperMacro recording into Python:\n\n"
        f"{payload}\n"
    )


def _post_ollama_chat(
    *,
    ollama_url: str,
    payload: dict[str, Any],
    timeout: float,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    endpoint = f"{ollama_url.rstrip('/')}/api/chat"
    timeout_cfg = httpx.Timeout(
        connect=10.0,
        read=min(60.0, timeout),
        write=30.0,
        pool=10.0,
    )
    deadline = time.monotonic() + timeout
    owns_client = client is None
    http_client = client or httpx.Client(transport=transport, timeout=timeout_cfg)
    content_parts: list[str] = []
    saw_stream_chunk = False
    raw_lines: list[str] = []
    try:
        with http_client.stream(
            "POST", endpoint, json=payload, timeout=timeout_cfg
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if time.monotonic() > deadline:
                    raise CompilerError(
                        f"Ollama request timed out after {timeout:.1f}s ({endpoint})."
                    )
                stripped = line.strip()
                if not stripped:
                    continue
                raw_lines.append(stripped)
                try:
                    chunk = json.loads(stripped)
                except json.JSONDecodeError:
                    # Might be a pretty-printed single JSON mock response.
                    continue
                if not isinstance(chunk, dict):
                    continue
                if "error" in chunk:
                    raise CompilerError(f"Ollama returned error: {chunk['error']}")
                message = chunk.get("message")
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    content_parts.append(message["content"])
                    saw_stream_chunk = True
                if chunk.get("done") is True:
                    saw_stream_chunk = True
                    break
    except httpx.HTTPError as exc:
        raise CompilerError(f"Ollama request failed ({endpoint}): {exc}") from exc
    finally:
        if owns_client:
            http_client.close()

    if saw_stream_chunk:
        return "".join(content_parts)

    # Fallback for non-streaming single JSON payloads from mocks or older endpoints.
    if raw_lines:
        try:
            body = json.loads("\n".join(raw_lines))
        except json.JSONDecodeError as exc:
            raise CompilerError(f"Ollama returned invalid JSON: {exc}") from exc
        message = body.get("message") if isinstance(body, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            return content

    raise CompilerError("Ollama response missing string field 'message.content'.")


def compile_macro_source(
    aligned: AlignedTrace,
    *,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    think: bool | None = DEFAULT_THINK,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    temperature: float = DEFAULT_COMPILE_TEMPERATURE,
    top_p: float = DEFAULT_COMPILE_TOP_P,
    top_k: int = DEFAULT_COMPILE_TOP_K,
    timeout: float = DEFAULT_COMPILE_TIMEOUT,
    max_retries: int = 1,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Call local Ollama (streaming) to compile an AlignedTrace into validated Python.

    Omits ``"think"`` from the payload unless explicitly set to ``True`` or ``False``
    so thinking-only models like ``qwen3:4b`` separate reasoning into ``message.thinking``.
    Uses Qwen3-Thinking recommended sampling (``temperature=0.6``, ``top_p=0.95``,
    ``top_k=20``, ``num_predict=4096``, ``num_ctx=8192``).
    """
    options: dict[str, Any] = {
        "num_ctx": num_ctx,
        "num_predict": num_predict,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(aligned)},
    ]

    last_error: MacroValidationError | None = None
    attempts = max(1, 1 + max_retries)
    for attempt in range(attempts):
        payload: dict[str, Any] = {
            "model": model,
            "stream": True,
            "options": options,
            "messages": messages,
        }
        if think is not None:
            payload["think"] = think
        raw_content = _post_ollama_chat(
            ollama_url=ollama_url,
            payload=payload,
            timeout=timeout,
            client=client,
            transport=transport,
        )
        code = extract_python_code(raw_content)
        expected_ids = [step.step_id for step in aligned.steps]
        try:
            validate_generated_macro(
                code, require_entrypoint=True, expected_step_ids=expected_ids
            )
            return code
        except MacroValidationError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                if raw_content.strip():
                    messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed validation: {exc}\n"
                            "Keep thinking very brief and return ONLY valid Python code inside ```python ... ```."
                        ),
                    }
                )

    raise CompilerError(
        f"Failed to compile valid macro after {attempts} attempt(s): {last_error}"
    )


def compile_macro(
    aligned: AlignedTrace,
    output_path: Path | str,
    **kwargs: Any,
) -> Path:
    """Compile an AlignedTrace and atomically write the validated script to output_path."""
    source = compile_macro_source(aligned, **kwargs)
    return _atomic_write_text(Path(output_path), source)
