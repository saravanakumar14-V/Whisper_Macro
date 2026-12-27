"""WhisperMacro command-line interface (`wm`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from whispermacro.aligner import align_trace_and_transcript
from whispermacro.audio import AudioRecorder, AudioRecorderProtocol, NoOpAudioRecorder
from whispermacro.compiler import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    compile_macro,
)
from whispermacro.healer import SelectorHealer
from whispermacro.recorder import BrowserRecorder, validate_recording_name
from whispermacro.runtime import DEFAULT_TIMEOUT_MS, MacroRuntime, load_and_run_macro
from whispermacro.schema import load_trace_json
from whispermacro.transcriber import (
    DEFAULT_WHISPER_DEVICE,
    DEFAULT_WHISPER_MODEL,
    TranscriptSegment,
    transcribe_audio,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ArgumentParser for `wm`."""
    parser = argparse.ArgumentParser(
        prog="wm",
        description="WhisperMacro: local-first demo-to-code workflow compiler.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    record_parser = subparsers.add_parser(
        "record",
        help="Record browser DOM events and microphone narration.",
    )
    record_parser.add_argument(
        "name",
        help="Recording name (written under recordings/<name>/).",
    )
    record_parser.add_argument(
        "--url",
        default="about:blank",
        help="Initial URL to open in Chromium (default: about:blank).",
    )
    record_parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable microphone recording and only write trace.json.",
    )

    compile_parser = subparsers.add_parser(
        "compile",
        help="Transcribe narration, align with trace, and compile a Python macro via Ollama.",
    )
    compile_parser.add_argument(
        "name",
        help="Recording name under recordings/<name>/ (outputs macros/<name>.py).",
    )
    compile_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model to use (default: {DEFAULT_MODEL}).",
    )
    compile_parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip audio transcription and compile from DOM events only.",
    )
    compile_parser.add_argument(
        "--whisper-model",
        default=DEFAULT_WHISPER_MODEL,
        help=f"faster-whisper model name (default: {DEFAULT_WHISPER_MODEL}).",
    )
    compile_parser.add_argument(
        "--whisper-device",
        default=DEFAULT_WHISPER_DEVICE,
        choices=("cpu", "cuda"),
        help=f"Device for faster-whisper (default: {DEFAULT_WHISPER_DEVICE}).",
    )
    compile_parser.add_argument(
        "--force-transcribe",
        action="store_true",
        help="Re-run Whisper even if transcript.json is already cached.",
    )
    compile_parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Local Ollama base URL (default: {DEFAULT_OLLAMA_URL}).",
    )
    compile_parser.add_argument(
        "--think",
        action="store_true",
        default=None,
        help="Explicitly enable Ollama thinking mode (omitted by default; sets temperature=0.6, top_p=0.95).",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Execute a compiled macro deterministically with optional self-healing.",
    )
    run_parser.add_argument(
        "name",
        help="Macro name (reads macros/<name>.py).",
    )
    run_parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Chromium in headless mode.",
    )
    run_parser.add_argument(
        "--no-heal",
        action="store_true",
        help="Disable Ollama selector self-healing on TimeoutError.",
    )
    run_parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Ollama model for self-healing (default: {DEFAULT_MODEL}).",
    )
    run_parser.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_TIMEOUT_MS,
        help=f"Per-step Playwright locator timeout in ms (default: {DEFAULT_TIMEOUT_MS}).",
    )
    run_parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA_URL,
        help=f"Local Ollama base URL (default: {DEFAULT_OLLAMA_URL}).",
    )

    return parser


def _cmd_record(args: argparse.Namespace) -> int:
    name = validate_recording_name(args.name)
    audio_recorder: AudioRecorderProtocol = (
        NoOpAudioRecorder() if args.no_audio else AudioRecorder()
    )
    recorder = BrowserRecorder(
        name=name,
        start_url=args.url,
        output_dir=Path("recordings"),
        headless=False,
        audio_recorder=audio_recorder,
    )

    try:
        recorder.start()
        audio_note = "disabled" if args.no_audio else str(recorder.audio_path)
        print(f"Recording '{name}' started (url={args.url}, audio={audio_note}).")
        print("Close the browser window or press Ctrl+C to stop and save.")
        recorder.wait_until_stopped()
    except KeyboardInterrupt:
        print("\nStopping recording...")
    finally:
        trace_path, saved_audio = recorder.stop()

    print(f"Saved {len(recorder.events)} event(s) to {trace_path}")
    if saved_audio is not None:
        print(f"Saved audio to {saved_audio}")
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    name = validate_recording_name(args.name)
    recording_dir = Path("recordings") / name
    trace_path = recording_dir / "trace.json"
    audio_path = recording_dir / "audio.wav"
    transcript_path = recording_dir / "transcript.json"
    macro_path = Path("macros") / f"{name}.py"

    if not trace_path.exists():
        raise FileNotFoundError(f"Trace file not found: {trace_path}")
    trace = load_trace_json(trace_path)

    segments: list[TranscriptSegment] = []
    if args.no_audio or not audio_path.exists():
        print("[1/3] Skipping audio transcription.", flush=True)
    elif transcript_path.exists() and not args.force_transcribe:
        print(f"[1/3] Using cached transcript.json ({transcript_path})...", flush=True)
        segments = transcribe_audio(
            audio_path,
            cache_path=transcript_path,
            model_name=args.whisper_model,
            device=args.whisper_device,
            force=False,
        )
    else:
        print(
            f"[1/3] Transcribing audio with {args.whisper_model} ({args.whisper_device})...",
            flush=True,
        )
        segments = transcribe_audio(
            audio_path,
            cache_path=transcript_path,
            model_name=args.whisper_model,
            device=args.whisper_device,
            force=args.force_transcribe,
        )

    print(
        f"[2/3] Aligning {len(trace.events)} events with {len(segments)} transcript segments...",
        flush=True,
    )
    aligned = align_trace_and_transcript(trace, segments)
    print(f"[3/3] Compiling macro with {args.model}...", flush=True)
    compiled_path = compile_macro(
        aligned,
        macro_path,
        model=args.model,
        ollama_url=args.ollama_url,
        think=args.think,
    )
    print(
        f"Compiled {len(aligned.steps)} step(s) "
        f"({len(segments)} transcript segment(s)) -> {compiled_path}"
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    name = validate_recording_name(args.name)
    macro_path = Path("macros") / f"{name}.py"
    if not macro_path.exists():
        raise FileNotFoundError(f"Macro file not found: {macro_path}")

    healer = (
        None
        if args.no_heal
        else SelectorHealer(model=args.model, ollama_url=args.ollama_url)
    )

    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=args.headless)
        try:
            page = browser.new_page()
            with MacroRuntime(
                page,
                macro_path=macro_path,
                healer=healer,
                timeout_ms=args.timeout_ms,
            ) as runtime:
                stats = load_and_run_macro(macro_path, runtime)
        finally:
            browser.close()

    print(
        f"steps_executed={stats.steps_executed} "
        f"healed_steps={stats.healed_steps} "
        f"llm_calls={stats.llm_calls} "
        f"duration_ms={stats.duration_ms:.1f}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `wm` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            return _cmd_record(args)
        if args.command == "compile":
            return _cmd_compile(args)
        if args.command == "run":
            return _cmd_run(args)
        parser.error(f"Unknown command: {args.command}")
    except KeyError as exc:
        missing = str(exc.args[0]) if exc.args else str(exc)
        if missing.startswith("WM_SECRET_"):
            print(
                f"Error: Missing required secret environment variable '{missing}'. "
                f"Set it before running this macro.",
                file=sys.stderr,
            )
            return 1
        print(f"Error: Missing key {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
