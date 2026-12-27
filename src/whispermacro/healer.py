"""DOM pruning, strict JSON selector healing, and span-exact AST macro patching."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import httpx
from playwright.sync_api import Page

from whispermacro.compiler import (
    CompilerError,
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_OLLAMA_URL,
    _post_ollama_chat,
)
from whispermacro.schema import _atomic_write_text

DEFAULT_HEAL_TIMEOUT = 90.0
DEFAULT_HEAL_TEMPERATURE = 0.6
DEFAULT_HEAL_TOP_P = 0.95
DEFAULT_HEAL_TOP_K = 20
DEFAULT_HEAL_NUM_PREDICT = 1024
DEFAULT_MAX_DOM_ELEMENTS = 120
MAX_SELECTOR_LENGTH = 512

_POSITIONAL_SELECTOR_METHODS: frozenset[str] = frozenset(
    {"click", "fill", "select_or_change"}
)

# Extracts compact metadata for visible interactive elements only.
# Never reads input.value to avoid leaking secrets into Ollama prompts.
_PRUNE_DOM_SCRIPT = r"""
(maxElements) => {
  const INTERACTIVE_QUERY = [
    "a[href]",
    "button",
    'input:not([type="hidden"])',
    "select",
    "textarea",
    '[role="button"]',
    '[role="link"]',
    '[role="textbox"]',
    '[role="combobox"]',
    '[role="checkbox"]',
    '[role="radio"]',
    '[tabindex]:not([tabindex="-1"])',
  ].join(",");

  function quoteVal(v) {
    return String(v).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
  }

  function cssEsc(v) {
    if (window.CSS && typeof window.CSS.escape === "function") {
      return window.CSS.escape(v);
    }
    return String(v).replace(/([^\w-])/g, "\\$1");
  }

  function norm(s) {
    return String(s || "").replace(/\s+/g, " ").trim();
  }

  function isVisible(el) {
    const rect = el.getBoundingClientRect();
    if (!rect || rect.width <= 0 || rect.height <= 0) return false;
    const style = window.getComputedStyle(el);
    if (!style) return true;
    if (style.display === "none" || style.visibility === "hidden" || style.opacity === "0") {
      return false;
    }
    return true;
  }

  function inferRole(el) {
    const explicit = (el.getAttribute("role") || "").trim().toLowerCase();
    if (explicit) return explicit;
    const tag = el.tagName.toLowerCase();
    if (tag === "button") return "button";
    if (tag === "a" && el.hasAttribute("href")) return "link";
    if (tag === "textarea") return "textbox";
    if (tag === "select") return "combobox";
    if (tag === "input") {
      const t = (el.getAttribute("type") || "text").toLowerCase();
      if (t === "button" || t === "submit" || t === "reset") return "button";
      if (t === "checkbox") return "checkbox";
      if (t === "radio") return "radio";
      return "textbox";
    }
    return "";
  }

  function visibleText(el) {
    const tag = el.tagName.toLowerCase();
    if (tag === "textarea" || tag === "select") return "";
    if (tag === "input") {
      const t = (el.getAttribute("type") || "text").toLowerCase();
      if (t === "button" || t === "submit" || t === "reset") {
        return norm(el.getAttribute("value") || "").slice(0, 80);
      }
      return "";
    }
    return norm(el.innerText || el.textContent || "").slice(0, 80);
  }

  function accessibleName(el, text) {
    const aria = norm(el.getAttribute("aria-label"));
    if (aria) return aria;
    const id = el.getAttribute("id");
    if (id) {
      try {
        const lbl = document.querySelector(`label[for="${quoteVal(id)}"]`);
        if (lbl) {
          const lt = norm(lbl.innerText || lbl.textContent || "");
          if (lt) return lt;
        }
      } catch (_err) {}
    }
    if (text) return text;
    return norm(el.getAttribute("placeholder") || el.getAttribute("title") || "");
  }

  function candidates(el, role, accName, text) {
    const out = [];
    const seen = new Set();
    const add = (s) => {
      if (s && !seen.has(s)) {
        seen.add(s);
        out.push(s);
      }
    };
    const testId = el.getAttribute("data-testid");
    if (testId) add(`[data-testid="${quoteVal(testId)}"]`);
    if (role && accName) add(`role=${role}[name="${quoteVal(accName)}"]`);
    const aria = norm(el.getAttribute("aria-label"));
    if (aria) add(`[aria-label="${quoteVal(aria)}"]`);
    if (text) add(`text="${quoteVal(text)}"`);
    const id = el.getAttribute("id");
    if (id) {
      try {
        const sel = `#${cssEsc(id)}`;
        if (document.querySelectorAll(sel).length === 1) add(sel);
      } catch (_err) {}
    }
    const nameAttr = el.getAttribute("name");
    if (nameAttr) {
      const sel = `${el.tagName.toLowerCase()}[name="${quoteVal(nameAttr)}"]`;
      try {
        if (document.querySelectorAll(sel).length === 1) add(sel);
      } catch (_err) {}
    }
    return out;
  }

  const results = [];
  const seenEls = new Set();
  const nodes = document.querySelectorAll(INTERACTIVE_QUERY);
  for (let i = 0; i < nodes.length && results.length < maxElements; i++) {
    const el = nodes[i];
    if (seenEls.has(el) || !isVisible(el)) continue;
    seenEls.add(el);
    const role = inferRole(el);
    const text = visibleText(el);
    const accName = accessibleName(el, text);
    results.push({
      tag: el.tagName.toLowerCase(),
      role,
      id: el.getAttribute("id") || "",
      data_testid: el.getAttribute("data-testid") || "",
      aria_label: el.getAttribute("aria-label") || "",
      name: el.getAttribute("name") || "",
      text,
      placeholder: el.getAttribute("placeholder") || "",
      type: el.getAttribute("type") || "",
      selector_candidates: candidates(el, role, accName, text),
    });
  }
  return results;
}
"""

_HEALER_SYSTEM_PROMPT = """You are WhisperMacro's selector recovery engine.
Given a failed Playwright selector, the user's intent, action kind, and a pruned list of currently visible interactive DOM elements, pick the single best replacement Playwright selector.

Return ONLY a strict JSON object with a single key:
{"selector": "<playwright selector>"}
Never return code, explanations, markdown, or extra keys."""


class HealError(RuntimeError):
    """Raised when selector healing fails or returns invalid JSON."""


def extract_pruned_dom(
    page: Page, *, max_elements: int = DEFAULT_MAX_DOM_ELEMENTS
) -> list[dict[str, Any]]:
    """Extract a compact list of visible interactive DOM elements from the page."""
    if max_elements <= 0:
        raise ValueError(f"max_elements must be positive, got {max_elements}")
    raw = page.evaluate(_PRUNE_DOM_SCRIPT, max_elements)
    if not isinstance(raw, list):
        return []
    return raw


def parse_healer_json(raw_content: str) -> str:
    """Strictly validate the healer LLM response as `{"selector": "<non-empty str>"}`."""
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise HealError(f"Healer response is not valid JSON: {exc}") from exc

    if not isinstance(parsed, dict):
        raise HealError("Healer response must be a JSON object.")
    if set(parsed.keys()) != {"selector"}:
        raise HealError(
            f"Healer JSON must contain ONLY the 'selector' key, got {sorted(parsed.keys())}."
        )

    selector = parsed["selector"]
    if not isinstance(selector, str):
        raise HealError("Healer 'selector' value must be a string.")
    selector = selector.strip()
    if not selector:
        raise HealError("Healer 'selector' value must be non-empty.")
    if len(selector) > MAX_SELECTOR_LENGTH:
        raise HealError(
            f"Healer 'selector' exceeds max length ({MAX_SELECTOR_LENGTH})."
        )
    if "\x00" in selector:
        raise HealError("Healer 'selector' must not contain null bytes.")
    return selector


def heal_selector(
    *,
    intent: str,
    action_kind: str,
    old_selector: str,
    pruned_dom: list[dict[str, Any]],
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    think: bool | None = None,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_HEAL_NUM_PREDICT,
    temperature: float = DEFAULT_HEAL_TEMPERATURE,
    top_p: float = DEFAULT_HEAL_TOP_P,
    top_k: int = DEFAULT_HEAL_TOP_K,
    timeout: float = DEFAULT_HEAL_TIMEOUT,
    client: httpx.Client | None = None,
    transport: httpx.BaseTransport | None = None,
) -> str:
    """Ask local Ollama (streaming, format=json) for a replacement Playwright selector.

    Omits ``"think"`` from the payload unless explicitly set to ``True`` or ``False``.
    Uses Qwen3-Thinking recommended sampling (``temperature=0.6``, ``top_p=0.95``,
    ``top_k=20``, ``num_predict=1024``, ``num_ctx=8192``).
    """
    options: dict[str, Any] = {
        "num_ctx": num_ctx,
        "num_predict": num_predict,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
    }

    user_payload = json.dumps(
        {
            "action_kind": action_kind,
            "intent": intent,
            "old_selector": old_selector,
            "visible_elements": pruned_dom,
        },
        ensure_ascii=False,
    )
    request_body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "format": "json",
        "options": options,
        "messages": [
            {"role": "system", "content": _HEALER_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    }
    if think is not None:
        request_body["think"] = think

    try:
        content = _post_ollama_chat(
            ollama_url=ollama_url,
            payload=request_body,
            timeout=timeout,
            client=client,
            transport=transport,
        )
    except CompilerError as exc:
        raise HealError(str(exc)) from exc
    return parse_healer_json(content)


class SelectorHealer:
    """Adapter connecting Playwright DOM pruning to Ollama selector healing."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        think: bool | None = None,
        timeout: float = DEFAULT_HEAL_TIMEOUT,
        max_dom_elements: int = DEFAULT_MAX_DOM_ELEMENTS,
        client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.ollama_url = ollama_url
        self.think = think
        self.timeout = timeout
        self.max_dom_elements = max_dom_elements
        self.client = client
        self.transport = transport

    def heal_selector(
        self,
        *,
        page: Page,
        intent: str,
        action_kind: str,
        old_selector: str,
        step_id: str,  # noqa: ARG002
    ) -> str:
        pruned = extract_pruned_dom(page, max_elements=self.max_dom_elements)
        return heal_selector(
            intent=intent,
            action_kind=action_kind,
            old_selector=old_selector,
            pruned_dom=pruned,
            model=self.model,
            ollama_url=self.ollama_url,
            think=self.think,
            timeout=self.timeout,
            client=self.client,
            transport=self.transport,
        )


def _node_byte_offset(source_bytes: bytes, line_starts: list[int], lineno: int, col: int) -> int:
    return line_starts[lineno - 1] + col


def _call_method_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _find_selector_node(call: ast.Call) -> ast.Constant | None:
    for kw in call.keywords:
        if kw.arg == "selector":
            if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                return kw.value
            return None
    method = _call_method_name(call)
    if method in _POSITIONAL_SELECTOR_METHODS and call.args:
        arg0 = call.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
            return arg0
    return None


def patch_macro_selector(
    macro_path: Path | str, step_id: str, new_selector: str
) -> bool:
    """Replace only the target step's selector string literal using span-exact AST offsets.

    Supports both keyword `selector="..."` and positional `args[0]` on
    `click`, `fill`, and `select_or_change`. Formats the replacement with
    `repr(new_selector)` so embedded quotes stay valid Python.
    """
    if not isinstance(new_selector, str) or not new_selector.strip():
        raise ValueError("new_selector must be a non-empty string")
    if "\x00" in new_selector:
        raise ValueError("new_selector must not contain null bytes")

    target = Path(macro_path)
    source = target.read_text(encoding="utf-8")
    tree = ast.parse(source)

    matches: list[ast.Constant] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        has_matching_step = any(
            kw.arg == "step_id"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value == step_id
            for kw in node.keywords
        )
        if not has_matching_step:
            continue
        sel_node = _find_selector_node(node)
        if sel_node is not None:
            matches.append(sel_node)

    if not matches:
        return False
    if len(matches) > 1:
        raise ValueError(
            f"Multiple macro calls matched step_id={step_id!r} in {target}"
        )

    node = matches[0]
    if node.end_lineno is None or node.end_col_offset is None:
        raise ValueError(f"AST node for step_id={step_id!r} lacks span information")

    source_bytes = source.encode("utf-8")
    lines = source_bytes.splitlines(keepends=True)
    line_starts: list[int] = [0]
    running = 0
    for line in lines:
        running += len(line)
        line_starts.append(running)

    start = _node_byte_offset(source_bytes, line_starts, node.lineno, node.col_offset)
    end = _node_byte_offset(source_bytes, line_starts, node.end_lineno, node.end_col_offset)

    replacement = repr(new_selector).encode("utf-8")
    patched_bytes = source_bytes[:start] + replacement + source_bytes[end:]
    patched = patched_bytes.decode("utf-8")

    # Verify patched module parses cleanly before replacing atomically on disk.
    ast.parse(patched)
    _atomic_write_text(target, patched)
    return True
