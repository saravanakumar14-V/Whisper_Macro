"""Offline Phase 1 tests for schema, audio, CLI, and Playwright DOM recorder."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.io import wavfile

from whispermacro.audio import (
    AudioRecorder,
    DEFAULT_CHANNELS,
    DEFAULT_SAMPLE_RATE,
    NoOpAudioRecorder,
)
from whispermacro.recorder import BrowserRecorder, validate_recording_name
from whispermacro.schema import (
    REDACTED_VALUE,
    SCHEMA_VERSION,
    Trace,
    TraceEvent,
    append_event_jsonl,
    load_events_jsonl,
    load_trace_json,
    save_events_jsonl,
    save_trace_json,
)

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "sample_form.html"
FIXTURE_URL = FIXTURE_PATH.resolve().as_uri()


class _FakeStream:
    """In-memory fake sounddevice.InputStream for deterministic offline tests."""

    def __init__(
        self,
        chunks: list[np.ndarray],
        *,
        samplerate: int,
        channels: int,
        dtype: str,
        callback: Any,
        device: Any = None,
    ) -> None:
        self.chunks = chunks
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.callback = callback
        self.device = device
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self) -> None:
        self.started = True
        for chunk in self.chunks:
            self.callback(chunk, len(chunk), None, None)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


class _SpyAudioRecorder:
    """Mock AudioRecorderProtocol recording lifecycle calls without hardware."""

    def __init__(self) -> None:
        self.start_calls = 0
        self.stop_calls: list[Path | None] = []
        self._recording = False

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        self.start_calls += 1
        self._recording = True

    def stop(self, output_path: Path | None = None) -> Path | None:
        self.stop_calls.append(output_path)
        self._recording = False
        return None


def test_schema_json_and_jsonl_roundtrip(tmp_path: Path) -> None:
    events = [
        TraceEvent(
            ts=100.25,
            kind="navigate",
            url="https://example.local/",
            selector_candidates=[],
            element_text="",
            value=None,
        ),
        TraceEvent(
            ts=101.5,
            kind="fill",
            url="https://example.local/",
            selector_candidates=['[data-testid="username-input"]', "#username"],
            element_text="",
            value="alice",
        ),
        TraceEvent(
            ts=102.0,
            kind="keypress",
            url="https://example.local/",
            selector_candidates=['[data-testid="username-input"]'],
            element_text="",
            value="Tab",
        ),
    ]
    trace = Trace(
        name="demo",
        start_url="https://example.local/",
        started_at=100.0,
        ended_at=103.0,
        audio_started_at=100.5,
        events=events,
    )

    json_path = tmp_path / "trace.json"
    save_trace_json(trace, json_path)
    loaded = load_trace_json(json_path)
    assert loaded == trace
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.audio_started_at == 100.5

    jsonl_path = tmp_path / "events.jsonl"
    save_events_jsonl(events[:2], jsonl_path)
    append_event_jsonl(events[2], jsonl_path)
    assert load_events_jsonl(jsonl_path) == events

    with pytest.raises(ValueError, match="Invalid TraceEvent.kind"):
        TraceEvent.from_dict(
            {
                "ts": 1.0,
                "kind": "invalid",
                "url": "",
                "selector_candidates": [],
                "element_text": "",
            }
        )


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        ".",
        "..",
        "../escape",
        "dir/name",
        "dir\\name",
        "bad:name",
        "trailing.",
        "trailing ",
        " leading",
        "CON",
        "con",
        "CON.txt",
        "PRN",
        "AUX",
        "NUL",
        "COM1",
        "com9",
        "LPT1",
        "lpt9.json",
    ],
)
def test_validate_recording_name_rejects_unsafe_names(bad_name: str) -> None:
    with pytest.raises(ValueError):
        validate_recording_name(bad_name)


def test_validate_recording_name_accepts_valid_names() -> None:
    assert validate_recording_name("demo-1") == "demo-1"
    assert validate_recording_name("login_flow.v1") == "login_flow.v1"
    assert validate_recording_name("console_test") == "console_test"


def test_audio_recorder_writes_16khz_mono_wav_and_is_idempotent(tmp_path: Path) -> None:
    chunk1 = np.array([[0], [100], [-100], [200]], dtype=np.int16)
    chunk2 = np.array([[300], [-300]], dtype=np.int16)
    created: list[_FakeStream] = []

    def factory(**kwargs: Any) -> _FakeStream:
        stream = _FakeStream([chunk1, chunk2], **kwargs)
        created.append(stream)
        return stream

    recorder = AudioRecorder(stream_factory=factory)
    assert not recorder.is_recording

    recorder.start()
    recorder.start()  # Double start is a no-op
    assert recorder.is_recording
    assert len(created) == 1
    assert created[0].samplerate == DEFAULT_SAMPLE_RATE
    assert created[0].channels == DEFAULT_CHANNELS
    assert created[0].dtype == "int16"

    wav_path = tmp_path / "audio.wav"
    saved = recorder.stop(wav_path)
    assert saved == wav_path
    assert wav_path.exists()
    assert not recorder.is_recording
    assert created[0].stopped and created[0].closed

    sr, data = wavfile.read(str(wav_path))
    assert sr == 16_000
    assert data.dtype == np.int16
    assert data.ndim == 1
    assert list(data) == [0, 100, -100, 200, 300, -300]

    # Double stop is safe and returns None
    assert recorder.stop(wav_path) is None


def test_audio_recorder_empty_buffer_and_noop(tmp_path: Path) -> None:
    recorder = AudioRecorder(stream_factory=lambda **kw: _FakeStream([], **kw))
    recorder.start()
    wav_path = tmp_path / "empty.wav"
    assert recorder.stop(wav_path) == wav_path
    sr, data = wavfile.read(str(wav_path))
    assert sr == 16_000
    assert data.dtype == np.int16
    assert len(data) == 0

    noop = NoOpAudioRecorder()
    noop.start()
    assert noop.is_recording
    assert noop.stop(tmp_path / "noop.wav") is None
    assert not noop.is_recording
    assert not (tmp_path / "noop.wav").exists()


def test_cli_help() -> None:
    wm_exe = Path(sys.executable).parent / "wm.exe"
    cmd = [str(wm_exe)] if wm_exe.exists() else [sys.executable, "-m", "whispermacro.cli"]

    res_root = subprocess.run(
        [*cmd, "--help"], capture_output=True, text=True, check=False, timeout=15
    )
    assert res_root.returncode == 0
    assert "record" in res_root.stdout

    res_rec = subprocess.run(
        [*cmd, "record", "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert res_rec.returncode == 0
    assert "--url" in res_rec.stdout
    assert "--no-audio" in res_rec.stdout


def test_recorder_captures_events_selectors_and_audio_timestamp(tmp_path: Path) -> None:
    audio_spy = _SpyAudioRecorder()
    recorder = BrowserRecorder(
        name="form-demo",
        start_url=FIXTURE_URL,
        output_dir=tmp_path,
        headless=True,
        audio_recorder=audio_spy,
    )

    page = recorder.start()
    try:
        # Audio starts right after page is ready
        assert audio_spy.start_calls == 1
        assert audio_spy.is_recording

        page.locator("#username").press("a")  # Must NOT emit keypress
        page.locator("#username").fill("alice")
        page.locator("#username").press("Tab")
        page.locator("#submit-btn").click()
        assert page.locator("#status").inner_text() == "Submitted"
    finally:
        trace_path, saved_audio = recorder.stop()

    assert saved_audio is None
    assert audio_spy.stop_calls == [tmp_path / "form-demo" / "audio.wav"]
    assert trace_path == tmp_path / "form-demo" / "trace.json"
    assert trace_path.exists()

    trace = load_trace_json(trace_path)
    assert trace.name == "form-demo"
    assert trace.audio_started_at is not None
    assert trace.ended_at is not None
    assert trace.started_at <= trace.audio_started_at <= trace.ended_at

    # Navigate event captured
    nav_events = [e for e in trace.events if e.kind == "navigate"]
    assert any("sample_form.html" in e.url for e in nav_events)

    # Text fill event captured with ordered selector candidates
    username_fills = [
        e
        for e in trace.events
        if e.kind == "fill" and '[data-testid="username-input"]' in e.selector_candidates
    ]
    assert len(username_fills) == 1
    selectors = username_fills[0].selector_candidates
    assert username_fills[0].value == "alice"
    assert selectors[0] == '[data-testid="username-input"]'
    assert selectors[1] == 'role=textbox[name="Username"]'
    assert selectors[2] == '[aria-label="Username"]'
    assert "#username" in selectors

    # Allow-listed keypress carries the key name; printable key 'a' is ignored
    keypress_events = [e for e in trace.events if e.kind == "keypress"]
    assert any(e.value == "Tab" for e in keypress_events)
    assert all(e.value in {"Enter", "Tab", "Escape"} for e in keypress_events)

    # Click event on submit button with ordered semantic selectors including text
    clicks = [
        e
        for e in trace.events
        if e.kind == "click" and '[data-testid="submit-button"]' in e.selector_candidates
    ]
    assert len(clicks) == 1
    btn_sel = clicks[0].selector_candidates
    assert btn_sel[0] == '[data-testid="submit-button"]'
    assert btn_sel[1] == 'role=button[name="Sign in"]'
    assert 'text="Sign in"' in btn_sel
    assert "#submit-btn" in btn_sel
    assert clicks[0].element_text == "Sign in"


def test_password_never_leaks_across_binding_or_trace(tmp_path: Path) -> None:
    raw_binding_payloads: list[dict[str, Any]] = []
    secrets = (
        "SuperSecret123!",
        "SuperSecret",
        "AutocompleteSecret99!",
        "AutocompleteSecret",
        "ToggledSecret77!",
        "ToggledSecret",
    )

    recorder = BrowserRecorder(
        name="security-check",
        start_url=FIXTURE_URL,
        output_dir=tmp_path,
        headless=True,
        audio_recorder=NoOpAudioRecorder(),
    )
    original_handler = recorder._handle_browser_event

    def spy_handler(source: dict[str, Any], payload: dict[str, Any]) -> None:
        raw_binding_payloads.append(payload)
        original_handler(source, payload)

    recorder._handle_browser_event = spy_handler  # type: ignore[method-assign]

    page = recorder.start()
    try:
        # 1. Standard input[type="password"]
        page.locator("#password").fill("SuperSecret123!")
        page.locator("#password").press("Tab")

        # 2. autocomplete="new-password" on a text input
        page.evaluate(
            """() => {
              const form = document.getElementById("login-form");
              const ac = document.createElement("input");
              ac.id = "ac-secret";
              ac.type = "text";
              ac.setAttribute("autocomplete", "new-password");
              ac.setAttribute("data-testid", "ac-password");
              form.appendChild(ac);

              const tog = document.createElement("input");
              tog.id = "toggle-secret";
              tog.type = "password";
              tog.setAttribute("data-testid", "toggle-password");
              form.appendChild(tog);
            }"""
        )
        page.locator("#ac-secret").fill("AutocompleteSecret99!")

        # 3. Password input toggled to type="text" with NO autocomplete attribute
        page.evaluate(
            """() => {
              const el = document.getElementById("toggle-secret");
              el.type = "text";
            }"""
        )
        page.locator("#toggle-secret").fill("ToggledSecret77!")

        page.locator("#submit-btn").click()
    finally:
        trace_path, _ = recorder.stop()

    raw_blob = json.dumps(raw_binding_payloads)
    trace_text = trace_path.read_text(encoding="utf-8")

    for secret in secrets:
        assert secret not in raw_blob, f"Secret leaked into binding payload: {secret}"
        assert secret not in trace_text, f"Secret leaked into trace.json: {secret}"

    trace = load_trace_json(trace_path)
    for test_id in ("password-input", "ac-password", "toggle-password"):
        matching = [
            e
            for e in trace.events
            if e.kind == "fill" and f'[data-testid="{test_id}"]' in e.selector_candidates
        ]
        assert len(matching) == 1, f"Expected fill event for {test_id}"
        assert matching[0].value == REDACTED_VALUE


def test_manual_browser_close_still_flushes_trace_and_stops_audio(tmp_path: Path) -> None:
    audio_spy = _SpyAudioRecorder()
    recorder = BrowserRecorder(
        name="manual-close",
        start_url=FIXTURE_URL,
        output_dir=tmp_path,
        headless=True,
        audio_recorder=audio_spy,
    )

    page = recorder.start()
    page.locator("#username").fill("bob")
    # Ensure the browser has delivered the event over CDP before simulating manual close.
    page.evaluate("() => window.__wmFlush()")
    # Simulate user closing the browser window directly before stop() is called.
    page.close()
    recorder.wait_until_stopped(poll_ms=50)
    trace_path, saved_audio = recorder.stop()

    assert saved_audio is None
    assert audio_spy.stop_calls == [tmp_path / "manual-close" / "audio.wav"]
    assert trace_path.exists()
    trace = load_trace_json(trace_path)
    assert any(e.kind == "fill" and e.value == "bob" for e in trace.events)
