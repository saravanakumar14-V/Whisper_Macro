"""Tests for the WhisperMacro core engine (transcriber, aligner, compiler, healer, runtime)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from playwright.sync_api import sync_playwright

from whispermacro.aligner import align_trace_and_transcript
from whispermacro.compiler import (
    CompilerError,
    MacroValidationError,
    compile_macro,
    compile_macro_source,
    extract_python_code,
    validate_generated_macro,
)
from whispermacro.healer import (
    HealError,
    SelectorHealer,
    extract_pruned_dom,
    heal_selector,
    parse_healer_json,
    patch_macro_selector,
)
from whispermacro.runtime import MacroRuntime, load_and_run_macro
from whispermacro.schema import REDACTED_VALUE, Trace, TraceEvent
from whispermacro.recorder import BrowserRecorder
from whispermacro.transcriber import (
    TranscriptSegment,
    load_transcript_json,
    normalize_audio_peak,
    transcribe_audio,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PORTAL_V1 = FIXTURES_DIR / "mock_portal_v1.html"
PORTAL_V2 = FIXTURES_DIR / "mock_portal_v2.html"


def _make_sample_trace() -> Trace:
    return Trace(
        name="invoice-flow",
        start_url="https://portal.local/",
        started_at=100.0,
        audio_started_at=105.0,
        ended_at=120.0,
        events=[
            TraceEvent(
                ts=105.2,
                kind="navigate",
                url="https://portal.local/",
                selector_candidates=[],
                element_text="",
                value=None,
            ),
            TraceEvent(
                ts=110.0,
                kind="fill",
                url="https://portal.local/",
                selector_candidates=['[data-testid="date-input"]', "#date"],
                element_text="",
                value="2026-12-27",
            ),
            TraceEvent(
                ts=114.0,
                kind="fill",
                url="https://portal.local/",
                selector_candidates=['[data-testid="password-input"]'],
                element_text="",
                value=REDACTED_VALUE,
            ),
            TraceEvent(
                ts=118.0,
                kind="click",
                url="https://portal.local/",
                selector_candidates=['[data-testid="submit-btn"]', "#submit-btn"],
                element_text="Submit Order",
                value=None,
            ),
        ],
    )


def test_transcriber_caches_and_cleans_up_model(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"fake-wav")
    cache_path = tmp_path / "transcript.json"

    class _FakeSeg:
        def __init__(self, start: float, end: float, text: str) -> None:
            self.start = start
            self.end = end
            self.text = text

    calls: list[tuple[str, str, str]] = []

    class _FakeModel:
        def __init__(self, model_name: str, *, device: str, compute_type: str) -> None:
            calls.append((model_name, device, compute_type))

        def transcribe(self, path: str, *, vad_filter: bool = True):
            assert path == str(audio_path)
            assert vad_filter is True
            return [_FakeSeg(0.5, 2.0, "  enter today's date  "), _FakeSeg(2.0, 3.0, "   ")], None

    segments = transcribe_audio(
        audio_path,
        cache_path=cache_path,
        model_factory=_FakeModel,
    )
    assert len(calls) == 1
    assert calls[0] == ("tiny.en", "cpu", "int8")
    assert len(segments) == 1
    assert segments[0].text == "enter today's date"
    assert cache_path.exists()
    assert load_transcript_json(cache_path) == segments

    # Cache hit skips model loading completely.
    def _should_not_be_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Model should not be loaded when transcript cache exists")

    cached = transcribe_audio(
        audio_path, cache_path=cache_path, model_factory=_should_not_be_called
    )
    assert cached == segments

    # force=True bypasses the cache.
    recomputed = transcribe_audio(
        audio_path, cache_path=cache_path, force=True, model_factory=_FakeModel
    )
    assert len(calls) == 2
    assert recomputed == segments


def test_transcriber_invalidates_cache_on_audio_or_model_change(tmp_path: Path) -> None:
    audio_path = tmp_path / "audio.wav"
    audio_path.write_bytes(b"audio-v1")
    cache_path = tmp_path / "transcript.json"
    calls: list[str] = []

    class _FakeSeg:
        def __init__(self, text: str) -> None:
            self.start = 0.0
            self.end = 1.0
            self.text = text

    class _FakeModel:
        def __init__(self, model_name: str, *, device: str, compute_type: str) -> None:  # noqa: ARG002
            calls.append(model_name)

        def transcribe(self, _audio: Any, **_kwargs: Any):
            return [_FakeSeg(f"run-{len(calls)}")], None

    s1 = transcribe_audio(audio_path, cache_path=cache_path, model_factory=_FakeModel)
    assert len(calls) == 1
    meta = json.loads(cache_path.read_text(encoding="utf-8"))
    assert meta["audio_size"] == audio_path.stat().st_size
    assert meta["audio_mtime_ns"] == audio_path.stat().st_mtime_ns

    # Same audio + same model -> cache hit
    s2 = transcribe_audio(audio_path, cache_path=cache_path, model_factory=_FakeModel)
    assert len(calls) == 1
    assert s2 == s1

    # Different model -> invalidates cache
    transcribe_audio(
        audio_path, cache_path=cache_path, model_name="small.en", model_factory=_FakeModel
    )
    assert len(calls) == 2

    # Changed audio.wav -> invalidates cache automatically
    audio_path.write_bytes(b"audio-v2-different-length")
    transcribe_audio(
        audio_path, cache_path=cache_path, model_name="small.en", model_factory=_FakeModel
    )
    assert len(calls) == 3

    # BrowserRecorder.stop() removes any stale transcript.json in recording_dir
    rec_dir = tmp_path / "rec_clean"
    rec_dir.mkdir(parents=True, exist_ok=True)
    stale = rec_dir / "transcript.json"
    stale.write_text('{"segments": []}', encoding="utf-8")
    recorder = BrowserRecorder(name="rec_clean", output_dir=tmp_path, headless=True)
    recorder.stop()
    assert not stale.exists()


def test_transcriber_peak_normalizes_quiet_audio(tmp_path: Path) -> None:
    import numpy as np
    from scipy.io import wavfile

    # Quiet (0.05 peak) -> gain=14.0x (< 25.0x cap) -> boosted to 0.7
    quiet = np.array([0.0, 0.05, -0.05], dtype=np.float32)
    norm_quiet = normalize_audio_peak(quiet)
    assert norm_quiet.dtype == np.float32
    assert float(np.max(np.abs(norm_quiet))) == pytest.approx(0.7, abs=1e-4)

    # Very quiet (0.005 peak) -> gain capped at 25.0x -> 0.125
    very_quiet = np.array([0.0, 0.005, -0.005], dtype=np.float32)
    norm_capped = normalize_audio_peak(very_quiet)
    assert float(np.max(np.abs(norm_capped))) == pytest.approx(0.125, abs=1e-4)

    # Below 0.002 silence floor -> untouched
    silent = np.array([0.0, 0.0005, -0.0005], dtype=np.float32)
    norm_silent = normalize_audio_peak(silent)
    assert float(np.max(np.abs(norm_silent))) == pytest.approx(0.0005, abs=1e-6)

    # Already loud (0.8 peak) -> untouched
    loud = np.array([0.0, 0.8, -0.8], dtype=np.float32)
    norm_loud = normalize_audio_peak(loud)
    assert float(np.max(np.abs(norm_loud))) == pytest.approx(0.8, abs=1e-6)

    # Real quiet int16 WAV -> passed to transcribe as float32 with condition_on_previous_text=False
    wav_path = tmp_path / "quiet.wav"
    samples = (np.sin(np.linspace(0, 20, 1600)) * 1638).astype(np.int16)  # ~0.05 peak
    wavfile.write(str(wav_path), 16_000, samples)
    seen_kwargs: dict[str, Any] = {}
    seen_audio: list[Any] = []

    class _FakeModel:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def transcribe(self, audio: Any, **kwargs: Any):
            seen_audio.append(audio)
            seen_kwargs.update(kwargs)
            return [], None

    transcribe_audio(wav_path, model_factory=_FakeModel)
    assert isinstance(seen_audio[0], np.ndarray)
    assert seen_audio[0].dtype == np.float32
    assert float(np.max(np.abs(seen_audio[0]))) == pytest.approx(0.7, abs=1e-2)
    assert seen_kwargs["vad_filter"] is True
    assert seen_kwargs["condition_on_previous_text"] is False


def test_compiler_rejects_and_retries_omitted_step_ids() -> None:
    aligned = align_trace_and_transcript(
        _make_sample_trace(),
        [TranscriptSegment(start=3.2, end=4.8, text="enter today's date")],
    )
    incomplete_macro = (
        "```python\n"
        "from whispermacro.runtime import MacroRuntime\n"
        "def run_macro(wm: MacroRuntime) -> None:\n"
        "    wm.navigate(url='https://portal.local/', step_id='step_1')\n"
        "    wm.fill(selector='[data-testid=\"date-input\"]', value='2026-12-27', intent='date', step_id='step_2')\n"
        "    wm.click(selector='[data-testid=\"submit-btn\"]', intent='submit', step_id='step_4')\n"
        "```\n"
    )
    complete_macro = (
        "```python\n"
        "import os\n"
        "from whispermacro.runtime import MacroRuntime\n"
        "def run_macro(wm: MacroRuntime) -> None:\n"
        "    wm.navigate(url='https://portal.local/', step_id='step_1')\n"
        "    wm.fill(selector='[data-testid=\"date-input\"]', value='2026-12-27', intent='date', step_id='step_2')\n"
        "    wm.fill(selector='[data-testid=\"password-input\"]', value=os.environ['WM_SECRET_STEP_3'], intent='pw', step_id='step_3', is_secret=True)\n"
        "    wm.click(selector='[data-testid=\"submit-btn\"]', intent='submit', step_id='step_4')\n"
        "```\n"
    )
    requests_seen: list[dict[str, Any]] = []
    drafts = [incomplete_macro, complete_macro]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        return httpx.Response(
            200, json={"message": {"content": drafts[len(requests_seen) - 1]}}
        )

    code = compile_macro_source(aligned, transport=httpx.MockTransport(handler))
    assert len(requests_seen) == 2
    assert "omitted recorded steps: ['step_3']" in requests_seen[1]["messages"][-1]["content"]
    assert "step_3" in code


def test_aligner_merges_audio_offset_and_narration() -> None:
    trace = _make_sample_trace()
    segments = [
        TranscriptSegment(start=3.2, end=4.8, text="enter today's date"),
        TranscriptSegment(start=8.0, end=10.0, text="enter my secret password"),
        TranscriptSegment(start=12.5, end=13.5, text="click submit"),
        TranscriptSegment(start=30.0, end=31.0, text="unrelated later note"),
    ]

    aligned = align_trace_and_transcript(trace, segments)
    # Uses trace.audio_started_at (105.0), NOT started_at (100.0).
    assert aligned.anchor_ts == 105.0
    assert aligned.full_narration == (
        "enter today's date enter my secret password click submit unrelated later note"
    )
    assert [s.step_id for s in aligned.steps] == ["step_1", "step_2", "step_3", "step_4"]

    date_step = aligned.steps[1]
    assert date_step.event_offset_sec == pytest.approx(5.0)
    # Window is [3.0, 6.5] -> matches [3.2, 4.8]
    assert date_step.narration == "enter today's date"

    pw_step = aligned.steps[2]
    assert pw_step.event_offset_sec == pytest.approx(9.0)
    assert pw_step.narration == "enter my secret password"

    click_step = aligned.steps[3]
    assert click_step.event_offset_sec == pytest.approx(13.0)
    assert click_step.narration == "click submit"

    # Falls back to started_at when audio_started_at is None.
    no_audio_trace = Trace(
        name="fallback",
        start_url="https://portal.local/",
        started_at=100.0,
        audio_started_at=None,
        events=[trace.events[1]],
    )
    aligned_fallback = align_trace_and_transcript(no_audio_trace, segments)
    assert aligned_fallback.anchor_ts == 100.0
    assert aligned_fallback.steps[0].event_offset_sec == pytest.approx(10.0)


def test_aligner_coalesces_consecutive_fills_same_selector() -> None:
    trace = Trace(
        name="typing-burst",
        start_url="https://portal.local/",
        started_at=100.0,
        audio_started_at=100.0,
        events=[
            TraceEvent(
                ts=102.0,
                kind="fill",
                url="https://portal.local/",
                selector_candidates=['[data-testid="name-input"]', "#full-name"],
                element_text="",
                value="Sar",
            ),
            TraceEvent(
                ts=103.0,
                kind="fill",
                url="https://portal.local/",
                selector_candidates=['[data-testid="name-input"]', "#full-name"],
                element_text="",
                value="Sara",
            ),
            TraceEvent(
                ts=105.0,
                kind="fill",
                url="https://portal.local/",
                selector_candidates=['[data-testid="name-input"]', "#full-name"],
                element_text="",
                value="Saravana",
            ),
            TraceEvent(
                ts=106.0,
                kind="fill",
                url="https://portal.local/",
                selector_candidates=['[data-testid="email-input"]'],
                element_text="",
                value="s@example.local",
            ),
        ],
    )
    segments = [
        TranscriptSegment(start=1.0, end=2.2, text="type customer name"),
        TranscriptSegment(start=5.5, end=6.5, text="then email"),
    ]
    aligned = align_trace_and_transcript(trace, segments)
    assert len(aligned.steps) == 2
    assert aligned.steps[0].event.value == "Saravana"
    assert "type customer name" in aligned.steps[0].narration
    assert aligned.steps[1].event.value == "s@example.local"

    # Opt-out preserves raw events.
    raw_aligned = align_trace_and_transcript(trace, segments, coalesce_fills=False)
    assert len(raw_aligned.steps) == 4


def test_compiler_extracts_validates_retries_and_blocks_unsafe_ast(
    tmp_path: Path,
) -> None:
    # Fence + <think> stripping
    fenced = (
        "<think>reasoning here</think>\n"
        "```python\n"
        "from whispermacro.runtime import MacroRuntime\n"
        "def run_macro(wm: MacroRuntime) -> None:\n"
        "    wm.click(selector='#ok', intent='ok', step_id='step_1')\n"
        "```\n"
    )
    extracted = extract_python_code(fenced)
    assert "<think>" not in extracted
    assert extracted.startswith("from whispermacro.runtime import MacroRuntime")

    # Unsafe AST patterns must all be rejected.
    bad_snippets = [
        "def run_macro(wm):\n    eval('1+1')\n",
        "def run_macro(wm):\n    exec('x=1')\n",
        "def run_macro(wm):\n    compile('x=1', '<x>', 'exec')\n",
        "def run_macro(wm):\n    __import__('os')\n",
        "import os\ndef run_macro(wm):\n    os.system('whoami')\n",
        "import subprocess\ndef run_macro(wm):\n    subprocess.run('dir', shell=True)\n",
        "import urllib.request\ndef run_macro(wm):\n    pass\n",
        "from . import helper\ndef run_macro(wm):\n    pass\n",
    ]
    for snippet in bad_snippets:
        with pytest.raises(MacroValidationError):
            validate_generated_macro(snippet)

    # Mock Ollama: 1st response uses eval() (unsafe), 2nd response is clean valid macro.
    requests_seen: list[dict[str, Any]] = []
    valid_macro = (
        "```python\n"
        "import os\n"
        "from datetime import date\n"
        "from whispermacro.runtime import MacroRuntime, run_macro_cli\n\n"
        "def run_macro(wm: MacroRuntime) -> None:\n"
        "    wm.navigate(url='https://portal.local/', step_id='step_1')\n"
        "    wm.fill(selector='[data-testid=\"date-input\"]', value=date.today().isoformat(), "
        "intent=\"enter today's date\", step_id='step_2')\n"
        "    wm.fill(selector='[data-testid=\"password-input\"]', value=os.environ['WM_SECRET_STEP_3'], "
        "intent='password', step_id='step_3')\n"
        "    wm.click(selector='[data-testid=\"submit-btn\"]', intent='submit', step_id='step_4')\n\n"
        "if __name__ == '__main__':\n"
        "    run_macro_cli(run_macro, __file__)\n"
        "```\n"
    )
    responses = [
        "```python\ndef run_macro(wm):\n    eval('bad')\n```\n",
        valid_macro,
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        requests_seen.append(body)
        idx = len(requests_seen) - 1
        return httpx.Response(200, json={"message": {"content": responses[idx]}})

    aligned = align_trace_and_transcript(
        _make_sample_trace(),
        [TranscriptSegment(start=3.2, end=4.8, text="enter today's date")],
    )
    out_path = tmp_path / "macros" / "invoice.py"
    written = compile_macro(
        aligned,
        out_path,
        transport=httpx.MockTransport(handler),
    )

    assert written == out_path and out_path.exists()
    assert len(requests_seen) == 2
    assert requests_seen[0]["model"] == "qwen3:4b"
    assert requests_seen[0]["stream"] is True
    assert "think" not in requests_seen[0]
    assert requests_seen[0]["options"]["num_ctx"] == 8192
    assert requests_seen[0]["options"]["num_predict"] == 4096
    assert requests_seen[0]["options"]["temperature"] == 0.6
    assert requests_seen[0]["options"]["top_p"] == 0.95
    assert requests_seen[0]["options"]["top_k"] == 20
    # Retry message feeds validation error back to Ollama.
    assert "eval()" in requests_seen[1]["messages"][-1]["content"]

    # Explicit think=True keeps sampling and NDJSON streaming ignores message.thinking.
    think_requests: list[dict[str, Any]] = []

    def streaming_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        think_requests.append(body)
        half = len(valid_macro) // 2
        lines = [
            json.dumps({"message": {"thinking": "internal reasoning", "content": ""}, "done": False}),
            json.dumps({"message": {"content": valid_macro[:half]}, "done": False}),
            json.dumps({"message": {"content": valid_macro[half:]}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True}),
        ]
        return httpx.Response(
            200,
            headers={"content-type": "application/x-ndjson"},
            content=("\n".join(lines) + "\n").encode("utf-8"),
        )

    streamed = compile_macro_source(
        aligned,
        think=True,
        transport=httpx.MockTransport(streaming_handler),
    )
    assert "def run_macro" in streamed
    assert "internal reasoning" not in streamed
    assert think_requests[0]["think"] is True
    assert think_requests[0]["options"]["temperature"] == 0.6
    assert think_requests[0]["options"]["top_p"] == 0.95
    assert think_requests[0]["options"]["top_k"] == 20
    assert think_requests[0]["options"]["num_predict"] == 4096

    # If both attempts are invalid, raises CompilerError.
    def always_bad(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": "def run_macro(wm):\n    exec('x')"}}
        )

    with pytest.raises(CompilerError):
        compile_macro_source(aligned, transport=httpx.MockTransport(always_bad))


def test_healer_strict_json_validation() -> None:
    assert parse_healer_json('{"selector": "[data-testid=\\"ok\\"]"}') == '[data-testid="ok"]'

    invalid_payloads = [
        "not json at all",
        '["#btn"]',
        '{"selector": ""}',
        '{"selector": "   "}',
        '{"selector": 123}',
        '{"selector": "#btn", "code": "import os"}',
        '{"other": "#btn"}',
        '{"selector": "#btn\\u0000"}',
    ]
    for bad in invalid_payloads:
        with pytest.raises(HealError):
            parse_healer_json(bad)


def test_ast_patcher_updates_only_target_step_selector(tmp_path: Path) -> None:
    macro_file = tmp_path / "sample_macro.py"
    original = (
        "# Header comment with UTF-8: café\n"
        "from whispermacro.runtime import MacroRuntime\n\n"
        "def run_macro(wm: MacroRuntime) -> None:\n"
        "    # Step 1: keyword selector\n"
        '    wm.fill(selector="[data-testid=\\"name-input\\"]", value="Alice", intent="name", step_id="step_1")\n'
        "    # Step 2: positional selector\n"
        '    wm.click("#old-submit", intent="submit order", step_id="step_2")\n'
    )
    macro_file.write_text(original, encoding="utf-8")

    # Patch positional step_2 with embedded double and single quotes.
    new_btn_selector = 'role=button[name="Confirm \'Order\'"]'
    assert patch_macro_selector(macro_file, "step_2", new_btn_selector) is True

    after_step2 = macro_file.read_text(encoding="utf-8")
    assert "# Header comment with UTF-8: café" in after_step2
    assert "# Step 2: positional selector" in after_step2
    assert 'selector="[data-testid=\\"name-input\\"]"' in after_step2
    assert repr(new_btn_selector) in after_step2
    assert "#old-submit" not in after_step2
    validate_generated_macro(after_step2)

    # Patch keyword step_1 with embedded quotes.
    new_input_selector = '[data-testid="customer-name-field"]'
    assert patch_macro_selector(macro_file, "step_1", new_input_selector) is True
    after_step1 = macro_file.read_text(encoding="utf-8")
    assert f"selector={repr(new_input_selector)}" in after_step1
    assert repr(new_btn_selector) in after_step1
    validate_generated_macro(after_step1)

    # Unknown step_id returns False without modifying file.
    assert patch_macro_selector(macro_file, "step_999", "#nope") is False
    assert macro_file.read_text(encoding="utf-8") == after_step1


def test_self_healing_full_lifecycle(tmp_path: Path) -> None:
    portal_html = tmp_path / "portal.html"
    portal_url = portal_html.resolve().as_uri()
    macro_path = tmp_path / "order_macro.py"

    macro_source = (
        "from whispermacro.runtime import MacroRuntime\n\n"
        "def run_macro(wm: MacroRuntime) -> None:\n"
        f"    wm.navigate(url={portal_url!r}, step_id='step_1')\n"
        "    wm.fill(selector='[data-testid=\"name-input\"]', value='Ada', "
        "intent='enter customer name', step_id='step_2')\n"
        "    wm.click(selector='[data-testid=\"submit-btn\"]', "
        "intent='submit the order', step_id='step_3')\n"
    )
    macro_path.write_text(macro_source, encoding="utf-8")

    healer_requests: list[dict[str, Any]] = []

    def mock_ollama_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        healer_requests.append(body)
        assert body["model"] == "qwen3:4b"
        assert body["stream"] is True
        assert "think" not in body
        assert body["format"] == "json"
        assert body["options"]["num_ctx"] == 8192
        assert body["options"]["num_predict"] == 1024
        assert body["options"]["temperature"] == 0.6
        assert body["options"]["top_p"] == 0.95
        assert body["options"]["top_k"] == 20
        user_data = json.loads(body["messages"][-1]["content"])
        dom = user_data["visible_elements"]
        # Pick the redesigned submit button from pruned DOM.
        match = next(
            el for el in dom if el.get("data_testid") == "confirm-order-cta"
        )
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps({"selector": match["selector_candidates"][0]})}},
        )

    transport = httpx.MockTransport(mock_ollama_handler)
    healer = SelectorHealer(transport=transport)

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            # --- Run 1: mock_portal_v1.html -> 0 LLM calls ---
            shutil.copyfile(PORTAL_V1, portal_html)
            page1 = browser.new_page()
            with MacroRuntime(
                page1, macro_path=macro_path, healer=healer, timeout_ms=3000
            ) as wm1:
                stats1 = load_and_run_macro(macro_path, wm1)
            assert page1.locator('[data-testid="order-status"]').inner_text() == "Order Submitted: Ada"
            page1.close()
            assert stats1.llm_calls == 0
            assert stats1.healed_steps == 0
            assert len(healer_requests) == 0

            # --- Run 2: overwrite with mock_portal_v2.html -> self-heals & patches ---
            shutil.copyfile(PORTAL_V2, portal_html)
            page2 = browser.new_page()
            # Sanity check DOM pruner sees renamed button and omits values.
            page2.goto(portal_url, wait_until="domcontentloaded")
            pruned = extract_pruned_dom(page2)
            assert any(el.get("data_testid") == "confirm-order-cta" for el in pruned)

            with MacroRuntime(
                page2, macro_path=macro_path, healer=healer, timeout_ms=3000
            ) as wm2:
                stats2 = load_and_run_macro(macro_path, wm2)
            assert page2.locator('[data-testid="order-status"]').inner_text() == "Order Submitted: Ada"
            page2.close()
            assert stats2.llm_calls == 1
            assert stats2.healed_steps == 1
            assert len(healer_requests) == 1

            patched_text = macro_path.read_text(encoding="utf-8")
            assert "confirm-order-cta" in patched_text
            assert "submit-btn" not in patched_text

            # --- Run 3: re-run patched macro on v2 -> 0 LLM calls ---
            page3 = browser.new_page()
            with MacroRuntime(
                page3, macro_path=macro_path, healer=healer, timeout_ms=3000
            ) as wm3:
                stats3 = load_and_run_macro(macro_path, wm3)
            assert page3.locator('[data-testid="order-status"]').inner_text() == "Order Submitted: Ada"
            page3.close()
            assert stats3.llm_calls == 0
            assert stats3.healed_steps == 0
            assert len(healer_requests) == 1
        finally:
            browser.close()


def test_select_or_change_dispatches_by_element_type(tmp_path: Path) -> None:
    html = tmp_path / "controls.html"
    html.write_text(
        """
        <html><body>
          <select id="color"><option value="red">Red</option><option value="blue">Blue</option></select>
          <input id="agree" type="checkbox">
          <input id="note" type="text">
        </body></html>
        """,
        encoding="utf-8",
    )
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(html.resolve().as_uri())
            with MacroRuntime(page, timeout_ms=1000) as wm:
                wm.select_or_change("#color", "blue", intent="pick blue", step_id="step_1")
                wm.select_or_change("#agree", "checked", intent="agree", step_id="step_2")
                wm.select_or_change("#note", "hello", intent="note", step_id="step_3")
            assert page.locator("#color").input_value() == "blue"
            assert page.locator("#agree").is_checked() is True
            assert page.locator("#note").input_value() == "hello"
        finally:
            browser.close()


def test_cli_compile_and_run_help() -> None:
    wm_exe = Path(sys.executable).parent / "wm.exe"
    cmd = [str(wm_exe)] if wm_exe.exists() else [sys.executable, "-m", "whispermacro.cli"]

    for sub, expected in (
        ([], "compile"),
        (["compile"], "--force-transcribe"),
        (["run"], "--no-heal"),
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


@pytest.mark.live
def test_live_ollama_compiles_dynamic_date_intent() -> None:
    import time

    aligned = align_trace_and_transcript(
        _make_sample_trace(),
        [TranscriptSegment(start=3.2, end=4.8, text="enter today's date")],
    )
    t0 = time.perf_counter()
    code = compile_macro_source(aligned)
    elapsed = time.perf_counter() - t0
    print(f"\n[LIVE OLLAMA] elapsed={elapsed:.2f}s\n--- GENERATED MACRO ---\n{code}--- END MACRO ---")
    validate_generated_macro(code, require_entrypoint=True)
    assert "today" in code or "datetime" in code
