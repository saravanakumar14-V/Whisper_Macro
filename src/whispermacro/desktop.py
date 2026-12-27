"""Windows UI Automation (UIA) desktop recorder and controller for hybrid workflows."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Protocol

from whispermacro.schema import REDACTED_VALUE, TraceEvent

_UIA_KEY_MAP = {
    "enter": "Enter",
    "tab": "Tab",
    "esc": "Escape",
    "escape": "Escape",
}

_BROWSER_CLASS_NAMES = frozenset({"chrome_widgetwin_1", "chrome_widgetwin_0"})
_SELECTOR_NAME_RE = re.compile(r'\[name="((?:\\.|[^"])*)"\]$')


class UiaBackendProtocol(Protocol):
    """Injectable UIA backend protocol enabling offline desktop unit tests."""

    def com_scope(self) -> AbstractContextManager[Any]: ...

    def control_from_point(self, x: int, y: int) -> Any | None: ...

    def get_focused_control(self) -> Any | None: ...

    def get_top_level_window(self, control: Any) -> Any | None: ...

    def find_control(self, selector: str, timeout_ms: int) -> Any: ...

    def send_keys(self, keys: str) -> None: ...


def _quote(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def _unquote(value: str) -> str:
    return value.replace('\\"', '"').replace("\\\\", "\\")


def _safe_attr(obj: Any, attr: str, default: Any = "") -> Any:
    try:
        val = getattr(obj, attr, default)
        return default if val is None else val
    except Exception:
        return default


def _normalize_role(control_type_name: str) -> str:
    raw = control_type_name.strip()
    if raw.lower().endswith("control"):
        raw = raw[: -len("control")]
    return raw.lower()


def is_password_uia_control(control: Any) -> bool:
    """Return True if a UIA control represents a password input."""
    if control is None:
        return False
    try:
        if bool(getattr(control, "IsPassword", False)):
            return True
    except Exception:
        return True  # Fail closed if IsPassword cannot be inspected safely.

    role = _normalize_role(str(_safe_attr(control, "ControlTypeName", "")))
    if role in {"edit", "document"}:
        name = str(_safe_attr(control, "Name", "")).lower()
        auto_id = str(_safe_attr(control, "AutomationId", "")).lower()
        if "password" in name or "password" in auto_id or "passcode" in name:
            return True
    return False


def _read_control_value_safely(control: Any) -> str | None:
    """Read UIA ValuePattern ONLY after verifying the control is not a password field."""
    if control is None:
        return None
    if is_password_uia_control(control):
        return REDACTED_VALUE

    role = _normalize_role(str(_safe_attr(control, "ControlTypeName", "")))
    if role not in {"edit", "document", "combobox"}:
        return None

    try:
        pattern = control.GetValuePattern()
    except Exception:
        return None
    if pattern is None:
        return None
    try:
        val = getattr(pattern, "Value", None)
        return str(val) if val is not None else None
    except Exception:
        return None


def extract_uia_selector_candidates(control: Any) -> list[str]:
    """Extract ordered UIA selector candidates: automation_id, role+name, class+name."""
    if control is None:
        return []

    candidates: list[str] = []
    seen: set[str] = set()

    def _add(sel: str) -> None:
        if sel and sel not in seen:
            seen.add(sel)
            candidates.append(sel)

    auto_id = str(_safe_attr(control, "AutomationId", "")).strip()
    if auto_id:
        _add(f"uia:automation_id={auto_id}")

    role = _normalize_role(str(_safe_attr(control, "ControlTypeName", "")))
    name = " ".join(str(_safe_attr(control, "Name", "")).split()).strip()
    if role and name:
        _add(f'uia:role={role}[name="{_quote(name)}"]')

    cls_name = str(_safe_attr(control, "ClassName", "")).strip()
    if cls_name and name:
        _add(f'uia:class={cls_name}[name="{_quote(name)}"]')
    elif cls_name:
        _add(f"uia:class={cls_name}")

    return candidates


def parse_uia_selector(selector: str) -> dict[str, str]:
    """Parse a `uia:` selector string into lookup criteria."""
    if not isinstance(selector, str) or not selector.startswith("uia:"):
        raise ValueError(f"Expected 'uia:' selector, got {selector!r}")

    body = selector[4:].strip()
    if body.startswith("automation_id="):
        return {"automation_id": body[len("automation_id=") :]}

    for prefix, key in (("role=", "role"), ("class=", "class_name")):
        if body.startswith(prefix):
            rest = body[len(prefix) :]
            match = _SELECTOR_NAME_RE.search(rest)
            if match:
                return {
                    key: rest[: match.start()].strip(),
                    "name": _unquote(match.group(1)),
                }
            return {key: rest.strip()}

    raise ValueError(f"Unsupported UIA selector format: {selector!r}")


class _RealWindowsUiaBackend:
    """Windows UIA backend wrapping the `uiautomation` package."""

    def com_scope(self) -> AbstractContextManager[Any]:
        try:
            import uiautomation as auto

            return auto.UIAutomationInitializerInThread()
        except Exception:
            return nullcontext()

    def control_from_point(self, x: int, y: int) -> Any | None:
        import uiautomation as auto

        return auto.ControlFromPoint(int(x), int(y))

    def get_focused_control(self) -> Any | None:
        import uiautomation as auto

        return auto.GetFocusedControl()

    def get_top_level_window(self, control: Any) -> Any | None:
        if control is None:
            return None
        try:
            return control.GetTopLevelControl()
        except Exception:
            return None

    def _matches(self, control: Any, spec: dict[str, str]) -> bool:
        if "automation_id" in spec:
            return str(_safe_attr(control, "AutomationId", "")).strip() == spec["automation_id"]
        if "role" in spec:
            role = _normalize_role(str(_safe_attr(control, "ControlTypeName", "")))
            if role != spec["role"].lower():
                return False
        if "class_name" in spec:
            if str(_safe_attr(control, "ClassName", "")).strip() != spec["class_name"]:
                return False
        if "name" in spec:
            name = " ".join(str(_safe_attr(control, "Name", "")).split()).strip()
            if name != spec["name"]:
                return False
        return True

    def find_control(self, selector: str, timeout_ms: int) -> Any:
        import uiautomation as auto

        spec = parse_uia_selector(selector)
        deadline = time.monotonic() + (timeout_ms / 1000.0)
        root = auto.GetRootControl()
        while True:
            stack = [root]
            while stack:
                node = stack.pop()
                if self._matches(node, spec):
                    return node
                try:
                    children = node.GetChildren()
                except Exception:
                    children = []
                if children:
                    stack.extend(reversed(children))
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"UIA control not found within {timeout_ms}ms: {selector!r}"
                )
            time.sleep(0.1)

    def send_keys(self, keys: str) -> None:
        import uiautomation as auto

        auto.SendKeys(keys)


def _is_browser_window(window: Any, excluded_titles: Sequence[str] = ()) -> bool:
    if window is None:
        return False
    cls = str(_safe_attr(window, "ClassName", "")).strip().lower()
    title = str(_safe_attr(window, "Name", "")).strip().lower()
    if cls in _BROWSER_CLASS_NAMES:
        return True
    if "chromium" in title or "google chrome" in title:
        return True
    for needle in excluded_titles:
        if needle and needle.lower() in title:
            return True
    return False


class DesktopRecorder:
    """Records Windows UIA clicks, allow-listed keys, and safe focus-change text fills.

    Never installs a global printable keylogger: text values are read from UIA
    ``ValuePattern`` on focus change / Enter / Tab / stop ONLY after confirming
    ``not is_password_uia_control(control)``. Password controls emit ``"[REDACTED]"``
    without ever reading their value property.
    """

    def __init__(
        self,
        *,
        on_event: Callable[[TraceEvent], None] | None = None,
        uia_backend: UiaBackendProtocol | None = None,
        mouse_listener_factory: Callable[..., Any] | None = None,
        keyboard_listener_factory: Callable[..., Any] | None = None,
        exclude_browser_windows: bool = False,
        excluded_window_titles: Sequence[str] = (),
    ) -> None:
        self._on_event = on_event
        self._uia: UiaBackendProtocol = uia_backend or _RealWindowsUiaBackend()
        self._mouse_listener_factory = mouse_listener_factory
        self._keyboard_listener_factory = keyboard_listener_factory
        self.exclude_browser_windows = exclude_browser_windows
        self.excluded_window_titles = tuple(excluded_window_titles)

        self._lock = threading.Lock()
        self._events: list[TraceEvent] = []
        self._last_control: Any | None = None
        self._last_control_value: str | None = None
        self._last_window_title: str | None = None
        self._mouse_listener: Any | None = None
        self._keyboard_listener: Any | None = None
        self._running = False

    @property
    def events(self) -> list[TraceEvent]:
        with self._lock:
            return list(self._events)

    def _emit(self, event: TraceEvent) -> None:
        with self._lock:
            self._events.append(event)
        if self._on_event is not None:
            self._on_event(event)

    def _window_info(self, control: Any) -> tuple[Any | None, str | None]:
        top = self._uia.get_top_level_window(control)
        title = str(_safe_attr(top, "Name", "")).strip() or None if top is not None else None
        return top, title

    def _flush_control_value(self, control: Any | None, window_title: str | None) -> None:
        if control is None:
            return
        selectors = extract_uia_selector_candidates(control)
        if not selectors:
            return
        if is_password_uia_control(control):
            self._emit(
                TraceEvent(
                    ts=time.time(),
                    kind="fill",
                    url="",
                    selector_candidates=selectors,
                    element_text="",
                    value=REDACTED_VALUE,
                    target="desktop",
                    window_title=window_title,
                )
            )
            self._last_control_value = REDACTED_VALUE
            return

        val = _read_control_value_safely(control)
        if val is None or val == self._last_control_value:
            return
        self._last_control_value = val
        self._emit(
            TraceEvent(
                ts=time.time(),
                kind="fill",
                url="",
                selector_candidates=selectors,
                element_text="",
                value=val,
                target="desktop",
                window_title=window_title,
            )
        )

    def handle_click(self, x: int, y: int, pressed: bool = True) -> None:
        """Process a mouse click at screen coordinates (x, y)."""
        if not pressed:
            return
        with self._uia.com_scope():
            control = self._uia.control_from_point(x, y)
            if control is None:
                return
            top, title = self._window_info(control)
            if self.exclude_browser_windows and _is_browser_window(
                top, self.excluded_window_titles
            ):
                return

            if self._last_control is not None and self._last_control is not control:
                self._flush_control_value(self._last_control, self._last_window_title)

            selectors = extract_uia_selector_candidates(control)
            text = " ".join(str(_safe_attr(control, "Name", "")).split()).strip()[:80]
            if is_password_uia_control(control):
                text = ""

            self._emit(
                TraceEvent(
                    ts=time.time(),
                    kind="click",
                    url="",
                    selector_candidates=selectors,
                    element_text=text,
                    value=None,
                    target="desktop",
                    window_title=title,
                )
            )
            self._last_control = control
            self._last_window_title = title
            self._last_control_value = (
                REDACTED_VALUE
                if is_password_uia_control(control)
                else _read_control_value_safely(control)
            )

    def handle_key(self, key: Any) -> None:
        """Process a keyboard press (allow-listed Enter/Tab/Escape only)."""
        raw_name = getattr(key, "name", None)
        if raw_name is None and isinstance(key, str):
            raw_name = key
        if not isinstance(raw_name, str):
            return
        canonical = _UIA_KEY_MAP.get(raw_name.lower())
        if canonical is None:
            return

        with self._uia.com_scope():
            control = self._last_control or self._uia.get_focused_control()
            top, title = self._window_info(control)
            if self.exclude_browser_windows and _is_browser_window(
                top, self.excluded_window_titles
            ):
                return

            if canonical in {"Enter", "Tab"} and control is not None:
                self._flush_control_value(control, title)

            selectors = extract_uia_selector_candidates(control) if control is not None else []
            self._emit(
                TraceEvent(
                    ts=time.time(),
                    kind="keypress",
                    url="",
                    selector_candidates=selectors,
                    element_text="",
                    value=canonical,
                    target="desktop",
                    window_title=title,
                )
            )

    def start(self) -> None:
        """Start background mouse and keyboard listeners."""
        if self._running:
            return
        self._running = True

        def _on_click(x: int, y: int, _button: Any, pressed: bool) -> None:
            self.handle_click(x, y, pressed=pressed)

        if self._mouse_listener_factory is not None:
            mouse_listener = self._mouse_listener_factory(on_click=_on_click)
        else:
            from pynput import mouse

            mouse_listener = mouse.Listener(on_click=_on_click)

        if self._keyboard_listener_factory is not None:
            kb_listener = self._keyboard_listener_factory(on_press=self.handle_key)
        else:
            from pynput import keyboard

            kb_listener = keyboard.Listener(on_press=self.handle_key)

        self._mouse_listener = mouse_listener
        self._keyboard_listener = kb_listener
        mouse_listener.start()
        kb_listener.start()

    def stop(self, output_dir: Any = None) -> list[TraceEvent]:
        """Stop listeners and flush any active non-password/password control safely."""
        if not self._running:
            return self.events
        self._running = False

        for listener in (self._mouse_listener, self._keyboard_listener):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    pass
        self._mouse_listener = None
        self._keyboard_listener = None

        if self._last_control is not None:
            try:
                with self._uia.com_scope():
                    self._flush_control_value(self._last_control, self._last_window_title)
            except Exception:
                pass
            self._last_control = None

        if output_dir is not None:
            from pathlib import Path

            try:
                (Path(output_dir) / "transcript.json").unlink(missing_ok=True)
            except OSError:
                pass

        return self.events


class DesktopControllerProtocol(Protocol):
    """Interface for real and mock Windows UIA desktop controllers."""

    def click(self, selector: str, timeout_ms: int = 3000) -> None: ...

    def type_text(self, selector: str, value: str, timeout_ms: int = 3000) -> None: ...

    def hotkey(self, keys: Sequence[str] | str) -> None: ...


class DesktopController:
    """Executes deterministic desktop actions via Windows UI Automation."""

    def __init__(self, uia_backend: UiaBackendProtocol | None = None) -> None:
        self._uia: UiaBackendProtocol = uia_backend or _RealWindowsUiaBackend()

    def click(self, selector: str, timeout_ms: int = 3000) -> None:
        with self._uia.com_scope():
            control = self._uia.find_control(selector, timeout_ms=timeout_ms)
            control.Click()

    def type_text(self, selector: str, value: str, timeout_ms: int = 3000) -> None:
        # Never log value (may contain secrets).
        with self._uia.com_scope():
            control = self._uia.find_control(selector, timeout_ms=timeout_ms)
            control.Click()
            self._uia.send_keys(str(value))

    def hotkey(self, keys: Sequence[str] | str) -> None:
        if isinstance(keys, str):
            parts = [p.strip().lower() for p in keys.split("+") if p.strip()]
        else:
            parts = [str(p).strip().lower() for p in keys if str(p).strip()]
        token_map = {
            "ctrl": "{Ctrl}",
            "control": "{Ctrl}",
            "alt": "{Alt}",
            "shift": "{Shift}",
            "win": "{Win}",
            "enter": "{Enter}",
            "tab": "{Tab}",
            "esc": "{Escape}",
            "escape": "{Escape}",
        }
        encoded = "".join(token_map.get(part, part) for part in parts)
        with self._uia.com_scope():
            self._uia.send_keys(encoded)
