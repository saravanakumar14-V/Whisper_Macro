"""Local Ollama compiler turning aligned traces into validated Python macros."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import httpx

from whispermacro.aligner import AlignedTrace
from whispermacro.schema import _atomic_write_text

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:4b"
DEFAULT_NUM_CTX = 8192
DEFAULT_COMPILE_TIMEOUT = 120.0
DEFAULT_COMPILE_TEMPERATURE = 0.1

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
Convert the recorded browser trace and spoken narration into a clean, standalone Python macro module.

Output ONLY Python code (no prose outside code fences).

Strict rules:
1. Define `def run_macro(wm: MacroRuntime) -> None:` containing every step in order.
2. Allowed imports ONLY: `whispermacro`, `os`, `datetime`, `pathlib`, `re`, `time`, `json`, `math`.
   Import `MacroRuntime` (and `run_macro_cli`) from `whispermacro.runtime`.
3. Include a standalone entrypoint:
   ```python
   if __name__ == "__main__":
       run_macro_cli(run_macro, __file__)
   ```
4. Every browser interaction MUST call `wm` with explicit keyword arguments `step_id`, `selector` (when applicable), and `intent`:
   - `wm.navigate(url="...", step_id="step_1")`
   - `wm.fill(selector="...", value=..., intent="...", step_id="step_2")`
   - `wm.click(selector="...", intent="...", step_id="step_3")`
   - `wm.select_or_change(selector="...", value=..., intent="...", step_id="step_4")`
   - `wm.keypress(key="...", intent="...", step_id="step_5")`
5. Always prefer the first selector candidate from `event.selector_candidates`.
6. Follow spoken narration intent dynamically when applicable (for example, "type today's date" -> `date.today().isoformat()` instead of hardcoding a date string).
7. For any event whose value is `"[REDACTED]"`, NEVER hardcode a secret. Use `os.environ["WM_SECRET_<STEP_ID_UPPER>"]` (for example, `step_2` -> `os.environ["WM_SECRET_STEP_2"]`).
8. Never use `eval`, `exec`, `compile`, `__import__`, `os.system`, or `subprocess`."""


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
    source: str, *, require_entrypoint: bool = True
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

    if require_entrypoint:
        has_run_macro = any(
            isinstance(node, ast.FunctionDef) and node.name == "run_macro"
            for node in tree.body
        )
        if not has_run_macro:
            visitor.violations.append(
                "Missing required top-level function 'def run_macro(wm: MacroRuntime) -> None:'"
            )

    if visitor.violations:
        joined = "; ".join(visitor.violations)
        raise MacroValidationError(f"Macro validation failed: {joined}")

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
    owns_client = client is None
    http_client = client or httpx.Client(transport=transport, timeout=timeout)
    try:
        response = http_client.post(endpoint, json=payload, timeout=timeout)
        response.raise_for_status()
        body = response.json()
    except httpx.HTTPError as exc:
        raise CompilerError(f"Ollama request failed ({endpoint}): {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CompilerError(f"Ollama returned invalid JSON: {exc}") from exc
    finally:
        if owns_client:
            http_client.close()

    message = body.get("message") if isinstance(body, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise CompilerError("Ollama response missing string field 'message.content'.")
    return content


def compile_macro_source(
    aligned: AlignedTrace,
    *,
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    num_ctx: int = DEFAULT_NUM_CTX,
    temperature: float = DEFAULT_COMPILE_TEMPERATURE,
    timeout: float = DEFAULT_COMPILE_TIMEOUT,
    max_retries: int = 1,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Call Ollama with think=True to compile an AlignedTrace into validated Python."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(aligned)},
    ]

    last_error: MacroValidationError | None = None
    attempts = max(1, 1 + max_retries)
    for attempt in range(attempts):
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "think": True,
            "options": {"num_ctx": num_ctx, "temperature": temperature},
            "messages": messages,
        }
        raw_content = _post_ollama_chat(
            ollama_url=ollama_url,
            payload=payload,
            timeout=timeout,
            client=client,
            transport=transport,
        )
        code = extract_python_code(raw_content)
        try:
            validate_generated_macro(code, require_entrypoint=True)
            return code
        except MacroValidationError as exc:
            last_error = exc
            if attempt + 1 < attempts:
                messages.append({"role": "assistant", "content": raw_content})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed validation: {exc}\n"
                            "Fix every issue and return ONLY valid Python code."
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
