"""WhisperMacro command-line interface (`wm`)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from whispermacro.audio import AudioRecorder, AudioRecorderProtocol, NoOpAudioRecorder
from whispermacro.recorder import BrowserRecorder, validate_recording_name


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


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the `wm` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "record":
            return _cmd_record(args)
        parser.error(f"Unknown command: {args.command}")
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
