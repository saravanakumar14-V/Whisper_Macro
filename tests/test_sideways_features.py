"""Offline tests for all 4 sideways modules: audio/HUD/daemon, desktop UIA, MCP bridge, demo."""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from playwright.sync_api import sync_playwright

from whispermacro.audio import (
    AudioRecorder,
    list_input_devices,
    probe_input_device,
    resolve_device_arg,
)
from whispermacro.cli import _warn_if_silent
from whispermacro.daemon import HotkeyDaemon
from whispermacro.desktop import (
    DesktopController,
    DesktopRecorder,
    extract_uia_selector_candidates,
    is_password_uia_control,
    parse_uia_selector,
)
from whispermacro.hud import NullHud
from whispermacro.mcp_bridge import McpBridgeClient, McpBridgeError, parse_mcp_command
from whispermacro.runtime import MacroRuntime
from whispermacro.schema import REDACTED_VALUE, TraceEvent

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeStream:
    def __init__(self, chunks: list[np.ndarray], *, callback: Any, **_kwargs: Any) -> None:
        self._chunks = chunks
        self._callback = callback
        self.started = False
        self.closed = False

    def start(self) -> None:
        self.started = True
        for chunk in self._chunks:
            self._callback(chunk, len(chunk), None, None)

    def stop(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_audio_devices_probe_and_silent_warning(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    def _provider() -> tuple[list[dict[str, Any]], int | None]:
        return (
            [
                {"name": "Speakers", "max_input_channels": 0, "default_samplerate": 48000},
                {"name": "Built-in Mic", "max_input_channels": 1, "default_samplerate": 16000},
                {"name": "USB Headset", "max_input_channels": 2, "default_samplerate": 44100},
            ],
            1,
        )

    devices = list_input_devices(device_provider=_provider)
    assert len(devices) == 2
    assert devices[0]["name"] == "Built-in Mic"
    assert devices[0]["is_default"] is True
    assert devices[1]["name"] == "USB Headset"
    assert devices[1]["is_default"] is False

    assert resolve_device_arg("2") == 2
    assert resolve_device_arg("USB Headset") == "USB Headset"
    assert resolve_device_arg(None) is None

    loud_chunk = np.full((160, 1), 1000, dtype=np.int16)
    probe = probe_input_device(
        device="1",
        duration_sec=0.01,
        device_provider=_provider,
        stream_factory=lambda **kw: _FakeStream([loud_chunk], **kw),
    )
    assert probe["index"] == 1
    assert probe["rms"] == pytest.approx(1000.0)
    assert probe["max_amplitude"] == 1000
    assert probe["signal_detected"] is True

    silent_rec = AudioRecorder(stream_factory=lambda **kw: _FakeStream([], **kw))
    silent_rec.start()
    wav_path = silent_rec.stop(tmp_path / "silent.wav")
    assert wav_path is not None
    _warn_if_silent(silent_rec, wav_path)
    err = capsys.readouterr().err
    assert "wm devices --probe" in err
    assert "rms=0.0" in err


def test_null_hud_and_hotkey_daemon_toggle_on_main_thread() -> None:
    hud = NullHud()
    main_thread_id = threading.get_ident()
    session_threads: list[int] = []
    started: list[str] = []
    stopped: list[str] = []
    callback_ref: dict[str, Any] = {}

    class _FakeListener:
        def __init__(self, mapping: dict[str, Any]) -> None:
            callback_ref["cb"] = next(iter(mapping.values()))
            self.stopped = False

        def start(self) -> None:
            pass

        def stop(self) -> None:
            self.stopped = True

    class _FakeSession:
        def __init__(self, name: str) -> None:
            self.name = name

        def start(self) -> None:
            session_threads.append(threading.get_ident())
            started.append(self.name)

        def stop(self) -> None:
            session_threads.append(threading.get_ident())
            stopped.append(self.name)

    daemon = HotkeyDaemon(
        hud=hud,
        hotkey_listener_factory=_FakeListener,
        session_factory=_FakeSession,
    )

    def _trigger_from_bg() -> None:
        time.sleep(0.05)
        callback_ref["cb"]()  # Toggle ON
        time.sleep(0.05)
        callback_ref["cb"]()  # Toggle OFF
        time.sleep(0.05)
        daemon.request_stop()

    bg = threading.Thread(target=_trigger_from_bg, daemon=True)
    bg.start()
    daemon.run(poll_timeout=0.05)
    bg.join(timeout=2.0)

    assert len(started) == 1
    assert stopped == started
    assert all(tid == main_thread_id for tid in session_threads)
    assert hud.started and hud.closed
    assert any(state == "RECORDING" for state, _ in hud.history)
    assert any(state == "DONE" for state, _ in hud.history)


def test_trace_event_v1_backwards_compatibility() -> None:
    v1_payload = {
        "ts": 10.0,
        "kind": "click",
        "url": "https://example.local/",
        "selector_candidates": ["#ok"],
        "element_text": "OK",
        "value": None,
    }
    ev = TraceEvent.from_dict(v1_payload)
    assert ev.target == "browser"
    assert ev.window_title is None

    desktop_ev = TraceEvent(
        ts=11.0,
        kind="click",
        url="",
        selector_candidates=["uia:automation_id=SaveBtn"],
        element_text="Save",
        target="desktop",
        window_title="Notepad",
    )
    roundtrip = TraceEvent.from_dict(desktop_ev.to_dict())
    assert roundtrip == desktop_ev


def test_desktop_uia_selectors_password_redaction_and_controller() -> None:
    class _FakeValuePattern:
        def __init__(self, value: str) -> None:
            self.Value = value

    class _FakeControl:
        def __init__(
            self,
            *,
            auto_id: str = "",
            role: str = "EditControl",
            name: str = "",
            cls: str = "Edit",
            is_password: bool = False,
            value: str = "",
            forbid_value_read: bool = False,
        ) -> None:
            self.AutomationId = auto_id
            self.ControlTypeName = role
            self.Name = name
            self.ClassName = cls
            self.IsPassword = is_password
            self._value = value
            self._forbid_value_read = forbid_value_read
            self.clicked = False
            self.value_reads = 0

        def GetValuePattern(self) -> _FakeValuePattern:
            self.value_reads += 1
            if self._forbid_value_read:
                raise AssertionError("Password control ValuePattern MUST NEVER be read!")
            return _FakeValuePattern(self._value)

        def Click(self) -> None:
            self.clicked = True

    class _FakeWindow:
        def __init__(self, name: str, cls: str = "Notepad") -> None:
            self.Name = name
            self.ClassName = cls

    user_box = _FakeControl(auto_id="UserField", role="EditControl", name="Username", value="")
    pw_box = _FakeControl(
        auto_id="PwField",
        role="EditControl",
        name="User Input",
        is_password=True,
        forbid_value_read=True,
    )
    save_btn = _FakeControl(auto_id="SaveBtn", role="ButtonControl", name="Save", cls="Button")
    chrome_win = _FakeWindow("Chromium", cls="Chrome_WidgetWin_1")
    app_win = _FakeWindow("Expense App", cls="WpfWindow")

    assert extract_uia_selector_candidates(save_btn) == [
        "uia:automation_id=SaveBtn",
        'uia:role=button[name="Save"]',
        'uia:class=Button[name="Save"]',
    ]
    assert parse_uia_selector("uia:automation_id=SaveBtn") == {"automation_id": "SaveBtn"}
    assert parse_uia_selector('uia:role=button[name="Save"]') == {
        "role": "button",
        "name": "Save",
    }
    assert is_password_uia_control(pw_box) is True
    assert is_password_uia_control(user_box) is False

    points = {
        (10, 10): (user_box, app_win),
        (20, 20): (pw_box, app_win),
        (30, 30): (save_btn, chrome_win),
    }
    sent_keys: list[str] = []

    class _FakeUia:
        def com_scope(self):
            return nullcontext()

        def control_from_point(self, x: int, y: int):
            pair = points.get((x, y))
            return pair[0] if pair else None

        def get_focused_control(self):
            return pw_box

        def get_top_level_window(self, control: Any):
            for ctrl, win in points.values():
                if ctrl is control:
                    return win
            return app_win

        def find_control(self, selector: str, timeout_ms: int):  # noqa: ARG002
            if selector == "uia:automation_id=SaveBtn":
                return save_btn
            if selector == "uia:automation_id=UserField":
                return user_box
            raise TimeoutError(selector)

        def send_keys(self, keys: str) -> None:
            sent_keys.append(keys)

    uia = _FakeUia()
    recorder = DesktopRecorder(uia_backend=uia, exclude_browser_windows=True)
    recorder.handle_click(10, 10)  # Click empty username box in desktop app
    user_box._value = "Ada"        # User types into username box
    recorder.handle_click(20, 20)  # Switch focus to password -> flushes username="Ada"
    recorder.handle_key("enter")   # Press Enter inside password -> emits REDACTED without reading ValuePattern
    recorder.handle_click(30, 30)  # Click inside Chromium window -> ignored in hybrid mode

    assert pw_box.value_reads == 0
    assert any(e.kind == "fill" and e.value == "Ada" and e.target == "desktop" for e in recorder.events)
    assert any(
        e.kind == "fill"
        and e.value == REDACTED_VALUE
        and "uia:automation_id=PwField" in e.selector_candidates
        for e in recorder.events
    )
    assert any(e.kind == "keypress" and e.value == "Enter" for e in recorder.events)
    assert not any("uia:automation_id=SaveBtn" in e.selector_candidates for e in recorder.events)

    controller = DesktopController(uia_backend=uia)
    controller.click("uia:automation_id=SaveBtn")
    assert save_btn.clicked is True
    controller.type_text("uia:automation_id=UserField", "Grace")
    controller.hotkey(["ctrl", "s"])
    assert sent_keys == ["Grace", "{Ctrl}s"]


def test_mcp_bridge_stdio_roundtrip_tier2_fallback_and_secret_block(tmp_path: Path) -> None:
    # Windows backslash path parsing keeps backslashes intact.
    parsed = parse_mcp_command(r'"C:\Program Files\Freefall\freefall.exe" mcp')
    assert parsed[0] == r"C:\Program Files\Freefall\freefall.exe"
    assert parsed[1] == "mcp"

    fake_server = tmp_path / "fake_mcp_server.py"
    fake_server.write_text(
        """
import json, sys

for i in range(10):
    sys.stderr.write(f"log line {i}\\n")
sys.stderr.flush()

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    if method == "initialize":
        print(json.dumps({"jsonrpc": "2.0", "method": "notifications/log", "params": {"info": "boot"}}), flush=True)
        print("", flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"capabilities": {}}}), flush=True)
    elif method == "tools/list":
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": [{"name": "execute_action"}]}}), flush=True)
    elif method == "tools/call":
        args = msg.get("params", {}).get("arguments", {})
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"ok:{args.get('step_id')}"}]}}), flush=True)
""",
        encoding="utf-8",
    )

    with McpBridgeClient([sys.executable, str(fake_server)], timeout=10.0) as client:
        tools = client.list_tools()
        assert [t["name"] for t in tools] == ["execute_action"]
        res = client.run_fallback_step(
            action_kind="click",
            intent="submit form",
            old_selector="#missing",
            step_id="step_9",
        )
        assert res["content"][0]["text"] == "ok:step_9"

        # Negative security test: secret steps MUST fail closed.
        with pytest.raises(McpBridgeError):
            client.run_fallback_step(
                action_kind="fill",
                intent="enter password",
                old_selector="#pw",
                step_id="step_pw",
                value="TopSecret!",
                is_secret=True,
            )

    # Full Tier-0 -> Tier-1 fail -> Tier-2 MCP succeeds integration test in MacroRuntime.
    class _FailingHealer:
        def heal_selector(self, **_kw: Any) -> str:
            raise RuntimeError("Ollama unavailable")

    mcp_calls: list[dict[str, Any]] = []

    class _SpyMcp:
        def run_fallback_step(self, **kw: Any) -> dict[str, Any]:
            mcp_calls.append(kw)
            return {"content": [{"type": "text", "text": "ok"}]}

    html = tmp_path / "missing.html"
    html.write_text("<html><body><p>Empty</p></body></html>", encoding="utf-8")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(html.resolve().as_uri())
            with MacroRuntime(
                page, healer=_FailingHealer(), mcp_fallback=_SpyMcp(), timeout_ms=250
            ) as wm:
                wm.click("#does-not-exist", intent="click save", step_id="step_1")
                assert wm.stats.mcp_calls == 1
                assert wm.stats.steps_executed == 1

                # Negative security test: secret fill MUST NOT invoke MCP fallback.
                with pytest.raises(Exception):
                    wm.fill(
                        "#missing-pw",
                        "SuperSecret99!",
                        intent="enter password",
                        step_id="step_2",
                        is_secret=True,
                    )
                assert wm.stats.mcp_calls == 1
        finally:
            browser.close()

    assert len(mcp_calls) == 1
    assert mcp_calls[0]["step_id"] == "step_1"


def test_cli_sideways_help_and_demo_syntax() -> None:
    wm_exe = Path(sys.executable).parent / "wm.exe"
    cmd = [str(wm_exe)] if wm_exe.exists() else [sys.executable, "-m", "whispermacro.cli"]

    for sub, expected in (
        (["devices"], "--probe"),
        (["daemon"], "--hotkey"),
        (["record"], "--mode"),
        (["run"], "--mcp-fallback"),
    ):
        res = subprocess.run(
            [*cmd, *sub, "--help"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert res.returncode == 0
        assert expected in res.stdout

    demo_path = REPO_ROOT / "scripts" / "demo.py"
    py_compile.compile(str(demo_path), doraise=True)


def test_real_status_hud_teardown_no_tk_errors() -> None:
    # Skip only if tkinter cannot open a display in this environment.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import tkinter as tk; r = tk.Tk(); r.withdraw(); r.destroy()",
        ],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"No display available for tkinter: {probe.stderr.strip()}")

    script = (
        "import time\n"
        "from whispermacro.hud import StatusHud\n"
        "hud = StatusHud(title='WhisperMacro Test')\n"
        "hud.start()\n"
        "hud.update('RECORDING', 'demo')\n"
        "time.sleep(0.12)\n"
        "hud.update('HEALED', 'step_3 in 1.2s')\n"
        "time.sleep(0.12)\n"
        "hud.update('DONE', '120 ms · 0 LLM calls')\n"
        "time.sleep(0.12)\n"
        "hud.close()\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert res.returncode == 0, f"HUD subprocess failed: stderr={res.stderr!r}"
    assert "Tcl_AsyncDelete" not in res.stderr
    assert "RuntimeError" not in res.stderr
