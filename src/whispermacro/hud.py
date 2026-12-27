"""Lightweight floating status pill HUD built with stdlib tkinter."""

from __future__ import annotations

import gc
import queue
import threading
from typing import Any, Literal, Protocol

HudState = Literal[
    "IDLE",
    "RECORDING",
    "COMPILING",
    "RUNNING",
    "HEALED",
    "DONE",
    "ERROR",
]

_STATE_COLORS: dict[str, str] = {
    "IDLE": "#94a3b8",
    "RECORDING": "#ef4444",
    "COMPILING": "#f59e0b",
    "RUNNING": "#38bdf8",
    "HEALED": "#4ade80",
    "DONE": "#10b981",
    "ERROR": "#f43f5e",
}

_QUIT_SENTINEL = None


class HudProtocol(Protocol):
    """Interface shared by StatusHud and NullHud."""

    def start(self) -> None: ...

    def update(self, state: HudState, detail: str = "") -> None: ...

    def close(self) -> None: ...


class NullHud:
    """No-op HUD used in --headless, --no-hud, CI, and test environments."""

    def __init__(self) -> None:
        self.last_state: HudState = "IDLE"
        self.last_detail: str = ""
        self.history: list[tuple[HudState, str]] = []
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True

    def update(self, state: HudState, detail: str = "") -> None:
        self.last_state = state
        self.last_detail = detail
        self.history.append((state, detail))

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> NullHud:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def _run_tk_hud_thread(
    title: str,
    cmd_queue: queue.Queue[tuple[HudState, str] | None],
    ready_event: threading.Event,
) -> None:
    """Own Tk root, widgets, event loop, and GC cleanup strictly on this thread."""
    try:
        import tkinter as tk
    except Exception:
        ready_event.set()
        return

    root = None
    frame = None
    dot_label = None
    state_label = None
    detail_label = None
    _poll_queue = None
    _position_bottom_right = None
    after_id = None

    try:
        root = tk.Tk()
        root.title(title)
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        try:
            root.attributes("-alpha", 0.90)
        except tk.TclError:
            pass
        root.configure(bg="#111827")

        frame = tk.Frame(
            root,
            bg="#111827",
            padx=12,
            pady=8,
            highlightthickness=1,
            highlightbackground="#374151",
        )
        frame.pack(fill="both", expand=True)

        dot_label = tk.Label(
            frame,
            text="●",
            bg="#111827",
            fg=_STATE_COLORS["IDLE"],
            font=("Segoe UI", 10, "bold"),
        )
        dot_label.pack(side="left", padx=(0, 6))

        state_label = tk.Label(
            frame,
            text="IDLE",
            bg="#111827",
            fg="#f9fafb",
            font=("Segoe UI", 9, "bold"),
        )
        state_label.pack(side="left")

        detail_label = tk.Label(
            frame,
            text="Ready",
            bg="#111827",
            fg="#cbd5e1",
            font=("Segoe UI", 9),
        )
        detail_label.pack(side="left", padx=(8, 0))

        def _position_bottom_right() -> None:
            root.update_idletasks()
            width = max(root.winfo_reqwidth(), 190)
            height = max(root.winfo_reqheight(), 36)
            screen_w = root.winfo_screenwidth()
            screen_h = root.winfo_screenheight()
            x = max(0, screen_w - width - 20)
            y = max(0, screen_h - height - 60)
            root.geometry(f"{width}x{height}+{x}+{y}")

        _position_bottom_right()
        ready_event.set()

        def _poll_queue() -> None:
            nonlocal after_id
            updated = False
            should_quit = False
            while True:
                try:
                    item = cmd_queue.get_nowait()
                except queue.Empty:
                    break
                if item is _QUIT_SENTINEL:
                    should_quit = True
                    break
                state, detail = item
                state_label.configure(text=state)
                detail_label.configure(text=detail or state.title())
                dot_label.configure(fg=_STATE_COLORS.get(state, "#94a3b8"))
                updated = True

            if should_quit:
                after_id = None
                root.quit()
                return
            if updated:
                _position_bottom_right()
            after_id = root.after(50, _poll_queue)

        after_id = root.after(50, _poll_queue)
        root.mainloop()
    except Exception:
        ready_event.set()
    finally:
        if root is not None:
            if after_id is not None:
                try:
                    root.after_cancel(after_id)
                except Exception:
                    pass
            try:
                root.destroy()
            except Exception:
                pass
        # Drop every local Tk/Tcl reference and force GC on the owning HUD thread
        # so Tcl_AsyncDelete / RuntimeError never fires on the main thread later.
        del after_id, _poll_queue, _position_bottom_right
        del detail_label, state_label, dot_label, frame, root
        gc.collect()


class StatusHud:
    """Always-on-top borderless bottom-right status pill running tkinter on its own thread.

    No Tk root, widget, or Variable is ever stored on ``self``; all updates flow
    through a thread-safe ``queue.Queue`` and teardown executes strictly inside
    the HUD thread.
    """

    def __init__(self, *, title: str = "WhisperMacro") -> None:
        self.title = title
        self._queue: queue.Queue[tuple[HudState, str] | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._closed = False
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start the dedicated tkinter HUD thread."""
        with self._lock:
            if self._thread is not None:
                return
            self._closed = False
            self._ready.clear()
            thread = threading.Thread(
                target=_run_tk_hud_thread,
                args=(self.title, self._queue, self._ready),
                name="wm-status-hud",
                daemon=True,
            )
            self._thread = thread
            thread.start()
        self._ready.wait(timeout=3.0)

    def update(self, state: HudState, detail: str = "") -> None:
        """Thread-safely enqueue a HUD state/detail update."""
        with self._lock:
            if self._closed:
                return
        self._queue.put((state, detail))

    def close(self) -> None:
        """Send a quit sentinel and wait for the HUD thread to destroy Tk cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        self._queue.put(_QUIT_SENTINEL)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def __enter__(self) -> StatusHud:
        self.start()
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()
