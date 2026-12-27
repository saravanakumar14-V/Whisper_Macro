"""Deterministic Playwright macro runner with optional self-healing and auto-patching."""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from playwright.sync_api import Page, TimeoutError as PlaywrightTimeoutError, sync_playwright

from whispermacro.compiler import validate_generated_macro
from whispermacro.healer import patch_macro_selector

DEFAULT_TIMEOUT_MS = 3000


@dataclass(slots=True)
class RunStats:
    """Execution metrics for a single macro run."""

    steps_executed: int = 0
    llm_calls: int = 0
    healed_steps: int = 0
    duration_ms: float = 0.0


class HealerProtocol(Protocol):
    """Interface for real and mock selector healers."""

    def heal_selector(
        self,
        *,
        page: Page,
        intent: str,
        action_kind: str,
        old_selector: str,
        step_id: str,
    ) -> str: ...


class _NoBytecodeSourceLoader(importlib.machinery.SourceFileLoader):
    """SourceFileLoader that always compiles fresh source and never reads/writes .pyc."""

    def get_code(self, fullname: str) -> Any:
        source_bytes = self.get_data(self.get_filename(fullname))
        return self.source_to_code(source_bytes, self.get_filename(fullname))


class MacroRuntime:
    """Executes deterministic Playwright steps at 0 LLM cost, healing only on TimeoutError."""

    def __init__(
        self,
        page: Page,
        *,
        macro_path: Path | str | None = None,
        healer: HealerProtocol | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")
        self.page = page
        self.macro_path = Path(macro_path) if macro_path is not None else None
        self.healer = healer
        self.timeout_ms = timeout_ms
        self._logger = logger
        self.stats = RunStats()
        self._start_mono: float | None = None

    def __enter__(self) -> MacroRuntime:
        self._start_mono = time.perf_counter()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._start_mono is not None:
            self.stats.duration_ms = (time.perf_counter() - self._start_mono) * 1000.0

    def _log(self, message: str) -> None:
        if self._logger is not None:
            self._logger(message)

    def _execute_with_heal(
        self,
        *,
        action_kind: str,
        selector: str,
        intent: str,
        step_id: str,
        action_fn: Callable[[str], None],
    ) -> None:
        # Never log values here — only action metadata and selectors.
        self._log(f"[{step_id or 'step'}] {action_kind} selector={selector!r}")
        try:
            action_fn(selector)
            self.stats.steps_executed += 1
            return
        except PlaywrightTimeoutError:
            if self.healer is None:
                raise

        new_selector = self.healer.heal_selector(
            page=self.page,
            intent=intent,
            action_kind=action_kind,
            old_selector=selector,
            step_id=step_id,
        )
        self.stats.llm_calls += 1
        self._log(
            f"[{step_id or 'step'}] healed {action_kind}: {selector!r} -> {new_selector!r}"
        )

        action_fn(new_selector)
        self.stats.steps_executed += 1
        self.stats.healed_steps += 1

        if self.macro_path is not None and step_id:
            patch_macro_selector(self.macro_path, step_id, new_selector)

    def navigate(
        self, url: str, *, step_id: str = "", intent: str = ""  # noqa: ARG002
    ) -> None:
        """Navigate the browser page to url."""
        self._log(f"[{step_id or 'step'}] navigate url={url!r}")
        self.page.goto(url, wait_until="domcontentloaded", timeout=max(self.timeout_ms, 10_000))
        self.stats.steps_executed += 1

    def fill(
        self,
        selector: str,
        value: str,
        intent: str = "",
        step_id: str = "",
    ) -> None:
        """Fill a text-like control. Never logs ``value``."""
        self._execute_with_heal(
            action_kind="fill",
            selector=selector,
            intent=intent,
            step_id=step_id,
            action_fn=lambda sel: self.page.locator(sel).first.fill(
                str(value), timeout=self.timeout_ms
            ),
        )

    def click(
        self,
        selector: str,
        intent: str = "",
        step_id: str = "",
    ) -> None:
        """Click the element matched by selector."""
        self._execute_with_heal(
            action_kind="click",
            selector=selector,
            intent=intent,
            step_id=step_id,
            action_fn=lambda sel: self.page.locator(sel).first.click(
                timeout=self.timeout_ms
            ),
        )

    def select_or_change(
        self,
        selector: str,
        value: str,
        intent: str = "",
        step_id: str = "",
    ) -> None:
        """Apply a change to `<select>`, checkbox/radio, or text input. Never logs ``value``."""

        def _apply(sel: str) -> None:
            locator = self.page.locator(sel).first
            meta = locator.evaluate(
                """(el) => ({
                  tag: el.tagName.toLowerCase(),
                  type: (el.getAttribute("type") || "").toLowerCase().trim(),
                })""",
                timeout=self.timeout_ms,
            )
            tag = meta.get("tag", "") if isinstance(meta, dict) else ""
            input_type = meta.get("type", "") if isinstance(meta, dict) else ""
            if tag == "select":
                locator.select_option(str(value), timeout=self.timeout_ms)
            elif tag == "input" and input_type in {"checkbox", "radio"}:
                checked = str(value).strip().lower() in {
                    "checked",
                    "true",
                    "1",
                    "yes",
                    "on",
                }
                locator.set_checked(checked, timeout=self.timeout_ms)
            else:
                locator.fill(str(value), timeout=self.timeout_ms)

        self._execute_with_heal(
            action_kind="select_or_change",
            selector=selector,
            intent=intent,
            step_id=step_id,
            action_fn=_apply,
        )

    def keypress(
        self,
        key: str,
        intent: str = "",  # noqa: ARG002
        step_id: str = "",
        selector: str | None = None,
    ) -> None:
        """Press a keyboard key globally or on a specific selector."""
        self._log(f"[{step_id or 'step'}] keypress key={key!r}")
        if selector is not None:
            self._execute_with_heal(
                action_kind="keypress",
                selector=selector,
                intent=intent,
                step_id=step_id,
                action_fn=lambda sel: self.page.locator(sel).first.press(
                    key, timeout=self.timeout_ms
                ),
            )
            return
        self.page.keyboard.press(key)
        self.stats.steps_executed += 1


def load_and_run_macro(macro_path: Path | str, runtime: MacroRuntime) -> RunStats:
    """AST-validate and run a macro file fresh (no .pyc / sys.modules staleness)."""
    target = Path(macro_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Macro file not found: {target}")

    source = target.read_text(encoding="utf-8")
    validate_generated_macro(source, require_entrypoint=True)

    module_name = f"_wm_macro_{uuid.uuid4().hex}"
    loader = _NoBytecodeSourceLoader(module_name, str(target))
    spec = importlib.util.spec_from_loader(module_name, loader, origin=str(target))
    if spec is None:
        raise RuntimeError(f"Unable to create module spec for {target}")

    importlib.invalidate_caches()
    prev_dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        loader.exec_module(module)
        entry = getattr(module, "run_macro", None)
        if not callable(entry):
            raise ValueError(f"Macro {target} does not define a callable 'run_macro'")
        entry(runtime)
    finally:
        sys.modules.pop(module_name, None)
        sys.dont_write_bytecode = prev_dont_write

    return runtime.stats


def run_macro_cli(
    run_fn: Callable[[MacroRuntime], None],
    macro_file: str,
    *,
    headless: bool = False,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> RunStats:
    """Standalone helper used by generated macros' `if __name__ == '__main__':` block."""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=headless)
        try:
            page = browser.new_page()
            with MacroRuntime(
                page, macro_path=Path(macro_file), timeout_ms=timeout_ms
            ) as wm:
                run_fn(wm)
            return wm.stats
        finally:
            browser.close()
