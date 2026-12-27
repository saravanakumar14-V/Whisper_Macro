"""Playwright DOM recorder with in-browser password masking."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from playwright.sync_api import (
    Browser,
    BrowserContext,
    Error as PlaywrightError,
    Frame,
    Page,
    Playwright,
    sync_playwright,
)

from whispermacro.audio import AudioRecorderProtocol, NoOpAudioRecorder
from whispermacro.schema import (
    ALLOWED_KEYPRESS_KEYS,
    Trace,
    TraceEvent,
    VALID_EVENT_KINDS,
    save_trace_json,
)

BINDING_NAME = "__wm_record_event"

_WINDOWS_INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)

# Injected into every page/frame before page scripts run.
# Password redaction happens STRICTLY inside JS before data crosses the binding.
INIT_SCRIPT = r"""
(() => {
  if (window.__wmInstalled) return;
  window.__wmInstalled = true;

  const REDACTED = "[REDACTED]";
  const ALLOWED_KEYS = new Set(["Enter", "Tab", "Escape"]);
  const DEBOUNCE_MS = 250;

  // Track every element ever observed with type="password" so toggling
  // visibility to type="text" stays masked even without autocomplete.
  const seenPasswordElements = new WeakSet();
  const pendingTimers = new Map();
  const pendingPayloads = new Map();
  const lastCommittedValues = new WeakMap();
  const inFlight = new Set();

  function markIfPassword(el) {
    if (!el || el.nodeType !== 1) return false;
    const tag = (el.tagName || "").toLowerCase();
    if (tag === "input") {
      const attrType = (el.getAttribute("type") || "").toLowerCase().trim();
      const propType = (typeof el.type === "string" ? el.type : "").toLowerCase().trim();
      if (attrType === "password" || propType === "password") {
        seenPasswordElements.add(el);
        return true;
      }
    }
    return false;
  }

  function scanTreeForPasswords(root) {
    if (!root || typeof root.querySelectorAll !== "function") return;
    if (root.nodeType === 1) {
      markIfPassword(root);
    }
    try {
      const nodes = root.querySelectorAll('input[type="password" i]');
      for (let i = 0; i < nodes.length; i++) {
        seenPasswordElements.add(nodes[i]);
      }
    } catch (_err) {
      // Fallback for older selector parsers without case-insensitive flag
      try {
        const nodes = root.querySelectorAll("input");
        for (let i = 0; i < nodes.length; i++) {
          markIfPassword(nodes[i]);
        }
      } catch (_ignored) {}
    }
  }

  function isPasswordElement(el) {
    if (!el || el.nodeType !== 1) return false;
    if (markIfPassword(el)) return true;
    if (seenPasswordElements.has(el)) return true;
    const autocomplete = (el.getAttribute("autocomplete") || "").toLowerCase();
    if (autocomplete.includes("password")) {
      seenPasswordElements.add(el);
      return true;
    }
    return false;
  }

  function startPasswordObserver() {
    scanTreeForPasswords(document);
    if (typeof MutationObserver !== "function") return;
    const observer = new MutationObserver((mutations) => {
      for (const mutation of mutations) {
        if (mutation.type === "attributes" && mutation.attributeName === "type") {
          const target = mutation.target;
          if ((mutation.oldValue || "").toLowerCase().trim() === "password") {
            seenPasswordElements.add(target);
          } else {
            markIfPassword(target);
          }
        } else if (mutation.type === "childList") {
          for (const node of mutation.addedNodes) {
            if (node && node.nodeType === 1) {
              scanTreeForPasswords(node);
            }
          }
        }
      }
    });
    const root = document.documentElement || document;
    try {
      observer.observe(root, {
        subtree: true,
        childList: true,
        attributes: true,
        attributeFilter: ["type"],
        attributeOldValue: true,
      });
    } catch (_err) {}
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => scanTreeForPasswords(document), true);
  }
  startPasswordObserver();

  function cssEscape(value) {
    if (window.CSS && typeof window.CSS.escape === "function") {
      return window.CSS.escape(value);
    }
    return String(value).replace(/([^\w-])/g, "\\$1");
  }

  function quoteSelectorValue(value) {
    return String(value).replace(/\\/g, "\\\\").replace(/"/g, '\\"');
  }

  function normalizeText(raw) {
    return String(raw || "").replace(/\s+/g, " ").trim();
  }

  function getElementRole(el) {
    const explicit = (el.getAttribute("role") || "").trim().toLowerCase();
    if (explicit) return explicit;
    const tag = (el.tagName || "").toLowerCase();
    if (tag === "button") return "button";
    if (tag === "a" && el.hasAttribute("href")) return "link";
    if (tag === "textarea") return "textbox";
    if (tag === "select") return el.hasAttribute("multiple") ? "listbox" : "combobox";
    if (tag === "input") {
      const type = (el.getAttribute("type") || "text").toLowerCase().trim();
      if (type === "button" || type === "submit" || type === "reset") return "button";
      if (type === "checkbox") return "checkbox";
      if (type === "radio") return "radio";
      if (type === "search") return "searchbox";
      if (type === "number") return "spinbutton";
      if (type === "range") return "slider";
      if (type === "hidden") return "";
      return "textbox";
    }
    return "";
  }

  function getVisibleText(el) {
    const tag = (el.tagName || "").toLowerCase();
    if (tag === "textarea" || tag === "select") return "";
    if (tag === "input") {
      if (isPasswordElement(el)) return "";
      const type = (el.getAttribute("type") || "text").toLowerCase().trim();
      if (type === "button" || type === "submit" || type === "reset") {
        return normalizeText(el.getAttribute("value") || el.value || "").slice(0, 80);
      }
      return "";
    }
    const text = normalizeText(el.innerText || el.textContent || "");
    return text.slice(0, 80);
  }

  function getAccessibleName(el) {
    const ariaLabel = normalizeText(el.getAttribute("aria-label"));
    if (ariaLabel) return ariaLabel;

    const labelledBy = (el.getAttribute("aria-labelledby") || "").trim();
    if (labelledBy) {
      const parts = labelledBy
        .split(/\s+/)
        .map((id) => document.getElementById(id))
        .filter(Boolean)
        .map((node) => normalizeText(node.innerText || node.textContent || ""))
        .filter(Boolean);
      if (parts.length) return parts.join(" ");
    }

    const id = el.getAttribute("id");
    if (id && typeof document.querySelector === "function") {
      try {
        const label = document.querySelector(`label[for="${quoteSelectorValue(id)}"]`);
        if (label) {
          const text = normalizeText(label.innerText || label.textContent || "");
          if (text) return text;
        }
      } catch (_err) {}
    }

    if (typeof el.closest === "function") {
      const wrappingLabel = el.closest("label");
      if (wrappingLabel) {
        const text = normalizeText(wrappingLabel.innerText || wrappingLabel.textContent || "");
        if (text) return text;
      }
    }

    const visible = getVisibleText(el);
    if (visible) return visible;

    const placeholder = normalizeText(el.getAttribute("placeholder"));
    if (placeholder) return placeholder;

    const title = normalizeText(el.getAttribute("title"));
    if (title) return title;

    return "";
  }

  function isUniqueCss(selector) {
    try {
      return document.querySelectorAll(selector).length === 1;
    } catch (_err) {
      return false;
    }
  }

  function buildCssSelector(el) {
    const id = el.getAttribute("id");
    if (id) {
      const candidate = `#${cssEscape(id)}`;
      if (isUniqueCss(candidate)) return candidate;
    }

    const tag = (el.tagName || "").toLowerCase();
    const nameAttr = el.getAttribute("name");
    if (nameAttr) {
      const candidate = `${tag}[name="${quoteSelectorValue(nameAttr)}"]`;
      if (isUniqueCss(candidate)) return candidate;
    }

    const parts = [];
    let current = el;
    while (current && current.nodeType === 1 && current !== document.body && current !== document.documentElement) {
      const curTag = (current.tagName || "").toLowerCase();
      const curId = current.getAttribute("id");
      if (curId) {
        const idSel = `#${cssEscape(curId)}`;
        if (isUniqueCss(idSel)) {
          parts.unshift(idSel);
          break;
        }
      }
      let index = 1;
      let sibling = current.previousElementSibling;
      while (sibling) {
        if ((sibling.tagName || "").toLowerCase() === curTag) index++;
        sibling = sibling.previousElementSibling;
      }
      parts.unshift(`${curTag}:nth-of-type(${index})`);
      const candidate = parts.join(" > ");
      if (isUniqueCss(candidate)) return candidate;
      current = current.parentElement;
    }
    return parts.join(" > ") || tag;
  }

  // Strictly ordered: [data-testid, role+name, aria-label, visible text, CSS selector]
  function extractSelectorCandidates(el) {
    if (!el || el.nodeType !== 1) return [];
    const candidates = [];
    const seen = new Set();
    function add(value) {
      if (value && !seen.has(value)) {
        seen.add(value);
        candidates.push(value);
      }
    }

    const testId = el.getAttribute("data-testid");
    if (testId) {
      add(`[data-testid="${quoteSelectorValue(testId)}"]`);
    }

    const role = getElementRole(el);
    const accessibleName = getAccessibleName(el);
    if (role && accessibleName) {
      add(`role=${role}[name="${quoteSelectorValue(accessibleName)}"]`);
    }

    const ariaLabel = normalizeText(el.getAttribute("aria-label"));
    if (ariaLabel) {
      add(`[aria-label="${quoteSelectorValue(ariaLabel)}"]`);
    }

    const visibleText = getVisibleText(el);
    if (visibleText) {
      add(`text="${quoteSelectorValue(visibleText)}"`);
    }

    add(buildCssSelector(el));
    return candidates;
  }

  function isTextLikeControl(el) {
    const tag = (el.tagName || "").toLowerCase();
    if (tag === "textarea") return true;
    if (tag !== "input") return false;
    const type = (el.getAttribute("type") || "text").toLowerCase().trim();
    return !["checkbox", "radio", "file", "button", "submit", "reset", "image", "hidden"].includes(type);
  }

  function readSafeValue(el) {
    if (isPasswordElement(el)) return REDACTED;
    const tag = (el.tagName || "").toLowerCase();
    if (tag === "input") {
      const type = (el.getAttribute("type") || "text").toLowerCase().trim();
      if (type === "checkbox" || type === "radio") {
        return el.checked ? "checked" : "unchecked";
      }
    }
    return typeof el.value === "string" ? el.value : "";
  }

  function emit(kind, el, value) {
    const fn = window.__wm_record_event;
    if (typeof fn !== "function") return Promise.resolve();
    const payload = {
      ts: Date.now() / 1000,
      kind,
      url: window.location.href,
      selector_candidates: el ? extractSelectorCandidates(el) : [],
      element_text: el ? getVisibleText(el) : "",
      value: value === undefined ? null : value,
    };
    let promise;
    try {
      promise = Promise.resolve(fn(payload));
    } catch (_err) {
      return Promise.resolve();
    }
    inFlight.add(promise);
    promise.finally(() => inFlight.delete(promise));
    return promise;
  }

  function cancelPending(el) {
    const timer = pendingTimers.get(el);
    if (timer !== undefined) {
      clearTimeout(timer);
      pendingTimers.delete(el);
    }
    pendingPayloads.delete(el);
  }

  function flushElement(el) {
    const timer = pendingTimers.get(el);
    if (timer !== undefined) {
      clearTimeout(timer);
      pendingTimers.delete(el);
    }
    const pending = pendingPayloads.get(el);
    if (!pending) return Promise.resolve();
    pendingPayloads.delete(el);
    const val = isPasswordElement(el) ? REDACTED : pending.value;
    lastCommittedValues.set(el, val);
    return emit(pending.kind, el, val);
  }

  function flushAll() {
    const promises = [];
    for (const el of Array.from(pendingPayloads.keys())) {
      promises.push(flushElement(el));
    }
    for (const p of inFlight) {
      promises.push(p);
    }
    return Promise.race([
      Promise.allSettled(promises),
      new Promise((resolve) => setTimeout(resolve, 1500)),
    ]).then(() => true);
  }

  window.__wmFlush = flushAll;

  document.addEventListener("input", (event) => {
    const el = event.target;
    if (!el || el.nodeType !== 1 || !isTextLikeControl(el)) return;
    // Mask immediately BEFORE scheduling the debounce timer.
    const safeValue = isPasswordElement(el) ? REDACTED : readSafeValue(el);
    cancelPending(el);
    pendingPayloads.set(el, { kind: "fill", value: safeValue });
    const timer = setTimeout(() => {
      flushElement(el);
    }, DEBOUNCE_MS);
    pendingTimers.set(el, timer);
  }, true);

  document.addEventListener("change", (event) => {
    const el = event.target;
    if (!el || el.nodeType !== 1) return;
    const tag = (el.tagName || "").toLowerCase();
    if (tag !== "input" && tag !== "textarea" && tag !== "select") return;

    const kind = isTextLikeControl(el) ? "fill" : "change";
    const safeValue = readSafeValue(el);
    cancelPending(el);
    if (kind === "fill" && lastCommittedValues.get(el) === safeValue) {
      return;
    }
    lastCommittedValues.set(el, safeValue);
    emit(kind, el, safeValue);
  }, true);

  document.addEventListener("blur", (event) => {
    const el = event.target;
    if (el && pendingPayloads.has(el)) {
      flushElement(el);
    }
  }, true);

  document.addEventListener("submit", () => {
    flushAll();
  }, true);

  document.addEventListener("click", (event) => {
    const el = event.target && event.target.nodeType === 1 ? event.target : null;
    // Flush any pending text fill before recording the click that follows it.
    if (pendingPayloads.size > 0) {
      for (const pendingEl of Array.from(pendingPayloads.keys())) {
        flushElement(pendingEl);
      }
    }
    if (!el) return;
    const interactive = typeof el.closest === "function"
      ? (el.closest('button, a, input, select, textarea, [role="button"], [role="link"]') || el)
      : el;
    markIfPassword(interactive);
    emit("click", interactive, null);
  }, true);

  document.addEventListener("keydown", (event) => {
    const el = event.target && event.target.nodeType === 1 ? event.target : null;
    if (el) markIfPassword(el);
    if (!ALLOWED_KEYS.has(event.key)) return;
    if (el && pendingPayloads.has(el)) {
      flushElement(el);
    }
    emit("keypress", el, event.key);
  }, true);

  window.addEventListener("pagehide", () => {
    flushAll();
  }, true);
})();
"""


def validate_recording_name(name: str) -> str:
    """Validate recording name against path traversal and Windows reserved names."""
    if not isinstance(name, str) or not name or name.strip() != name:
        raise ValueError(f"Invalid recording name: {name!r}")
    if name in (".", "..") or name.endswith(".") or name.endswith(" "):
        raise ValueError(f"Invalid recording name: {name!r}")
    if _WINDOWS_INVALID_CHARS.search(name) or ".." in name:
        raise ValueError(f"Invalid recording name: {name!r}")
    stem = name.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Recording name cannot be a Windows reserved name: {name!r}")
    return name


class BrowserRecorder:
    """Launches Chromium, records DOM events + audio, and flushes trace.json/audio.wav."""

    def __init__(
        self,
        name: str,
        start_url: str = "about:blank",
        output_dir: Path | str = Path("recordings"),
        headless: bool = False,
        audio_recorder: AudioRecorderProtocol | None = None,
        on_event: Callable[[TraceEvent], None] | None = None,
    ) -> None:
        self.name = validate_recording_name(name)
        self.start_url = start_url
        self.output_dir = Path(output_dir)
        self.recording_dir = self.output_dir / self.name
        self.trace_path = self.recording_dir / "trace.json"
        self.audio_path = self.recording_dir / "audio.wav"
        self.headless = headless
        self.audio_recorder: AudioRecorderProtocol = audio_recorder or NoOpAudioRecorder()
        self._on_event = on_event

        self._lock = threading.Lock()
        self._events: list[TraceEvent] = []
        self._last_nav_url: str | None = None
        self._started_at: float | None = None
        self._audio_started_at: float | None = None
        self._ended_at: float | None = None

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = None
        self._page: Page | None = None
        self._closed = False
        self._stopped = False

    @property
    def page(self) -> Page:
        """Return the active Playwright Page after start()."""
        if self._page is None:
            raise RuntimeError("BrowserRecorder has not been started")
        return self._page

    @property
    def events(self) -> list[TraceEvent]:
        """Return a snapshot copy of recorded events."""
        with self._lock:
            return list(self._events)

    def _record_event(self, event: TraceEvent) -> None:
        with self._lock:
            self._events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def _handle_browser_event(self, _source: dict[str, Any], payload: dict[str, Any]) -> None:
        if not isinstance(payload, dict):
            return
        kind = payload.get("kind")
        if kind not in VALID_EVENT_KINDS:
            return

        value = payload.get("value")
        if kind == "keypress":
            if value not in ALLOWED_KEYPRESS_KEYS:
                return
        elif value is not None:
            value = str(value)

        raw_selectors = payload.get("selector_candidates")
        selectors = (
            [str(item) for item in raw_selectors] if isinstance(raw_selectors, list) else []
        )

        raw_ts = payload.get("ts")
        ts = float(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) else time.time()

        event = TraceEvent(
            ts=ts,
            kind=kind,
            url=str(payload.get("url", "")),
            selector_candidates=selectors,
            element_text=str(payload.get("element_text", "")),
            value=value,
        )
        self._record_event(event)

    def _handle_navigation(self, frame: Frame) -> None:
        if self._page is None or frame != self._page.main_frame:
            return
        url = frame.url
        with self._lock:
            if url == self._last_nav_url:
                return
            self._last_nav_url = url
        self._record_event(
            TraceEvent(
                ts=time.time(),
                kind="navigate",
                url=url,
                selector_candidates=[],
                element_text="",
                value=None,
            )
        )

    def _handle_page_close(self, _page: Page) -> None:
        self._closed = True

    def start(self) -> Page:
        """Launch Chromium, inject recorder script, navigate, then start audio capture."""
        self.recording_dir.mkdir(parents=True, exist_ok=True)
        self._started_at = time.time()
        self._stopped = False
        self._closed = False

        self._playwright = sync_playwright().start()
        try:
            self._browser = self._playwright.chromium.launch(headless=self.headless)
            self._context = self._browser.new_context()
            self._context.expose_binding(BINDING_NAME, self._handle_browser_event)
            self._context.add_init_script(INIT_SCRIPT)
            self._page = self._context.new_page()
            self._page.on("framenavigated", self._handle_navigation)
            self._page.on("close", self._handle_page_close)

            if self.start_url and self.start_url != "about:blank":
                self._page.goto(self.start_url, wait_until="domcontentloaded")
            else:
                self._handle_navigation(self._page.main_frame)

            # Start audio right after the browser page is ready to avoid startup skew.
            self.audio_recorder.start()
            self._audio_started_at = time.time()
        except Exception:
            self.stop()
            raise

        return self._page

    def wait_until_stopped(self, poll_ms: int = 150) -> None:
        """Wait until the browser page is closed or KeyboardInterrupt is raised."""
        while not self._closed:
            if self._page is None or self._page.is_closed():
                self._closed = True
                break
            try:
                self._page.wait_for_timeout(poll_ms)
            except PlaywrightError:
                self._closed = True
                break

    def build_trace(self) -> Trace:
        """Construct the Trace dataclass representing the recorded session."""
        return Trace(
            name=self.name,
            start_url=self.start_url,
            started_at=self._started_at if self._started_at is not None else time.time(),
            ended_at=self._ended_at,
            audio_started_at=self._audio_started_at,
            events=self.events,
        )

    def stop(self) -> tuple[Path, Path | None]:
        """Flush pending events, stop audio, close browser, and atomically write trace.json."""
        if self._stopped:
            saved_audio = self.audio_path if self.audio_path.exists() else None
            return self.trace_path, saved_audio
        self._stopped = True

        # Best-effort flush of debounced input + in-flight binding calls.
        if self._page is not None and not self._closed:
            try:
                if not self._page.is_closed():
                    self._page.evaluate(
                        "() => window.__wmFlush ? window.__wmFlush() : Promise.resolve(true)"
                    )
            except Exception:
                pass

        saved_audio: Path | None = None
        try:
            saved_audio = self.audio_recorder.stop(self.audio_path)
        finally:
            self._ended_at = time.time()
            self._close_browser_resources()

        save_trace_json(self.build_trace(), self.trace_path)
        stale_transcript = self.recording_dir / "transcript.json"
        try:
            stale_transcript.unlink(missing_ok=True)
        except OSError:
            pass
        return self.trace_path, saved_audio

    def _close_browser_resources(self) -> None:
        for resource in (self._context, self._browser):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    pass
        if self._playwright is not None:
            try:
                self._playwright.stop()
            except Exception:
                pass
        self._page = None
        self._context = None
        self._browser = None
        self._playwright = None

    def __enter__(self) -> BrowserRecorder:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.stop()
