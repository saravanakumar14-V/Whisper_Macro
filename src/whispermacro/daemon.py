"""Global hotkey daemon toggling WhisperMacro recordings safely on the main thread."""

from __future__ import annotations

import queue
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from whispermacro.audio import AudioRecorder, resolve_device_arg
from whispermacro.hud import HudProtocol, NullHud
from whispermacro.recorder import BrowserRecorder

DEFAULT_HOTKEY = "<ctrl>+<shift>+r"


class RecordingSessionProtocol(Protocol):
    """Minimal session interface managed strictly on the daemon main loop thread."""

    def start(self) -> Any: ...

    def stop(self) -> Any: ...


class HotkeyListenerProtocol(Protocol):
    """Minimal hotkey listener interface compatible with pynput.keyboard.GlobalHotKeys."""

    def start(self) -> None: ...

    def stop(self) -> None: ...


HotkeyListenerFactory = Callable[[dict[str, Callable[[], None]]], HotkeyListenerProtocol]
SessionFactory = Callable[[str], RecordingSessionProtocol]


def _default_hotkey_listener_factory(
    mapping: dict[str, Callable[[], None]],
) -> HotkeyListenerProtocol:
    from pynput import keyboard

    return keyboard.GlobalHotKeys(mapping)


class HotkeyDaemon:
    """Listens for a global hotkey and toggles recording strictly on the main loop thread.

    The ``pynput`` callback ONLY pushes a ``"toggle"`` command into a ``queue.Queue``
    so Playwright's sync API is never accessed from a background thread.
    """

    def __init__(
        self,
        *,
        hotkey: str = DEFAULT_HOTKEY,
        start_url: str = "about:blank",
        device: int | str | None = None,
        output_dir: Path | str = Path("recordings"),
        hud: HudProtocol | None = None,
        hotkey_listener_factory: HotkeyListenerFactory | None = None,
        session_factory: SessionFactory | None = None,
    ) -> None:
        self.hotkey = hotkey
        self.start_url = start_url
        self.device = resolve_device_arg(device)
        self.output_dir = Path(output_dir)
        self.hud: HudProtocol = hud or NullHud()
        self._hotkey_listener_factory = (
            hotkey_listener_factory or _default_hotkey_listener_factory
        )
        self._session_factory = session_factory or self._default_session_factory
        self._cmd_queue: queue.Queue[str] = queue.Queue()
        self._active_session: RecordingSessionProtocol | None = None
        self._active_name: str | None = None
        self.completed_recordings: list[str] = []

    def _default_session_factory(self, name: str) -> RecordingSessionProtocol:
        return BrowserRecorder(
            name=name,
            start_url=self.start_url,
            output_dir=self.output_dir,
            headless=False,
            audio_recorder=AudioRecorder(device=self.device),
        )

    def request_toggle(self) -> None:
        """Enqueue a toggle command (safe to call from any hotkey callback thread)."""
        self._cmd_queue.put("toggle")

    def request_stop(self) -> None:
        """Enqueue a daemon shutdown command."""
        self._cmd_queue.put("quit")

    def _next_recording_name(self) -> str:
        return "daemon_" + datetime.now().strftime("%Y%m%d_%H%M%S")

    def _handle_toggle(self) -> None:
        if self._active_session is None:
            name = self._next_recording_name()
            session = self._session_factory(name)
            try:
                session.start()
            except Exception as exc:
                self.hud.update("ERROR", f"Start failed: {exc}")
                return
            self._active_session = session
            self._active_name = name
            self.hud.update("RECORDING", name)
            print(f"[daemon] Recording started: {name} (press {self.hotkey} to stop)", flush=True)
            return

        session = self._active_session
        name = self._active_name or "recording"
        self._active_session = None
        self._active_name = None
        try:
            session.stop()
            self.completed_recordings.append(name)
            self.hud.update("DONE", f"Saved {name}")
            print(f"[daemon] Recording saved: {name}", flush=True)
        except Exception as exc:
            self.hud.update("ERROR", f"Stop failed: {exc}")

    def run(self, *, poll_timeout: float = 0.2) -> None:
        """Start the hotkey listener and process toggle/quit commands on this thread."""
        listener = self._hotkey_listener_factory({self.hotkey: self.request_toggle})
        self.hud.start()
        self.hud.update("IDLE", f"Hotkey {self.hotkey}")
        listener.start()
        print(
            f"[daemon] Listening on {self.hotkey} (url={self.start_url}). Press Ctrl+C to quit.",
            flush=True,
        )
        try:
            while True:
                try:
                    cmd = self._cmd_queue.get(timeout=poll_timeout)
                except queue.Empty:
                    continue
                if cmd == "toggle":
                    self._handle_toggle()
                elif cmd == "quit":
                    break
        except KeyboardInterrupt:
            print("\n[daemon] Shutting down...", flush=True)
        finally:
            try:
                listener.stop()
            except Exception:
                pass
            if self._active_session is not None:
                self._handle_toggle()
            self.hud.close()
