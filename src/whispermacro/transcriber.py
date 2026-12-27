"""Local audio transcription via faster-whisper with strict model cleanup."""

from __future__ import annotations

import gc
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from whispermacro.schema import _atomic_write_text

TRANSCRIPT_SCHEMA_VERSION = 1
DEFAULT_WHISPER_MODEL = "tiny.en"
DEFAULT_WHISPER_DEVICE = "cpu"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"

ModelFactory = Callable[..., Any]


@dataclass(slots=True)
class TranscriptSegment:
    """A timestamped speech segment relative to the start of audio.wav."""

    start: float
    end: float
    text: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this segment to a plain JSON-compatible dictionary."""
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TranscriptSegment:
        """Deserialize and validate a TranscriptSegment from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(
                f"TranscriptSegment must be a mapping, got {type(data).__name__}"
            )
        for key in ("start", "end", "text"):
            if key not in data:
                raise ValueError(f"TranscriptSegment missing required field: {key}")

        start = data["start"]
        end = data["end"]
        text = data["text"]
        if isinstance(start, bool) or not isinstance(start, (int, float)):
            raise ValueError("TranscriptSegment.start must be a number")
        if isinstance(end, bool) or not isinstance(end, (int, float)):
            raise ValueError("TranscriptSegment.end must be a number")
        if not isinstance(text, str):
            raise ValueError("TranscriptSegment.text must be a string")

        return cls(start=float(start), end=float(end), text=text)


def save_transcript_json(
    segments: Sequence[TranscriptSegment],
    path: Path | str,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    device: str = DEFAULT_WHISPER_DEVICE,
) -> Path:
    """Atomically save transcript segments as UTF-8 JSON."""
    payload = {
        "schema_version": TRANSCRIPT_SCHEMA_VERSION,
        "model": model_name,
        "device": device,
        "segments": [seg.to_dict() for seg in segments],
    }
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    return _atomic_write_text(Path(path), text)


def load_transcript_json(path: Path | str) -> list[TranscriptSegment]:
    """Load and validate transcript segments from a cached JSON file."""
    target = Path(path)
    raw = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw_segments = raw
    elif isinstance(raw, Mapping) and isinstance(raw.get("segments"), list):
        raw_segments = raw["segments"]
    else:
        raise ValueError(f"Invalid transcript JSON structure in {target}")
    return [TranscriptSegment.from_dict(item) for item in raw_segments]


def _default_model_factory(
    model_name: str, *, device: str, compute_type: str
) -> Any:
    # Avoid Hugging Face symlink warnings and Xet download stalls on Windows.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device=device, compute_type=compute_type)


def transcribe_audio(
    audio_path: Path | str,
    *,
    cache_path: Path | str | None = None,
    model_name: str = DEFAULT_WHISPER_MODEL,
    device: str = DEFAULT_WHISPER_DEVICE,
    compute_type: str | None = None,
    force: bool = False,
    model_factory: ModelFactory | None = None,
) -> list[TranscriptSegment]:
    """Transcribe a WAV file locally using faster-whisper and free the model afterward.

    Defaults to CPU int8 so it uses 0 VRAM and avoids Windows cuDNN DLL issues.
    If ``cache_path`` exists and ``force`` is False, returns cached segments
    without loading Whisper.
    """
    cache_target = Path(cache_path) if cache_path is not None else None
    if cache_target is not None and cache_target.exists() and not force:
        return load_transcript_json(cache_target)

    audio_target = Path(audio_path)
    if not audio_target.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_target}")

    resolved_compute = compute_type
    if resolved_compute is None:
        resolved_compute = "int8" if device == "cpu" else "int8_float16"

    factory = model_factory or _default_model_factory
    model: Any | None = None
    segments: list[TranscriptSegment] = []
    try:
        model = factory(model_name, device=device, compute_type=resolved_compute)
        raw_segments, _info = model.transcribe(str(audio_target), vad_filter=True)
        for seg in raw_segments:
            text = str(seg.text).strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    start=float(seg.start),
                    end=float(seg.end),
                    text=text,
                )
            )
    finally:
        # Strict VRAM/RAM lifecycle: always release Whisper before any Ollama call.
        del model
        gc.collect()

    if cache_target is not None:
        save_transcript_json(
            segments,
            cache_target,
            model_name=model_name,
            device=device,
        )
    return segments
