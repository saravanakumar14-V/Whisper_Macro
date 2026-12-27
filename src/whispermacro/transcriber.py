"""Local audio transcription via faster-whisper with cache validation and quiet-mic normalization."""

from __future__ import annotations

import gc
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import wavfile

from whispermacro.schema import _atomic_write_text

TRANSCRIPT_SCHEMA_VERSION = 1
DEFAULT_WHISPER_MODEL = "tiny.en"
DEFAULT_WHISPER_DEVICE = "cpu"
DEFAULT_WHISPER_COMPUTE_TYPE = "int8"

QUIET_MIN_PEAK = 0.002
QUIET_MAX_PEAK = 0.35
NORMALIZE_TARGET_PEAK = 0.7
NORMALIZE_MAX_GAIN = 25.0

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


def normalize_audio_peak(
    audio: np.ndarray,
    *,
    min_peak: float = QUIET_MIN_PEAK,
    max_peak: float = QUIET_MAX_PEAK,
    target_peak: float = NORMALIZE_TARGET_PEAK,
    max_gain: float = NORMALIZE_MAX_GAIN,
) -> np.ndarray:
    """Convert PCM/float audio to mono float32 [-1, 1] and safely boost quiet signals."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.empty((0,), dtype=np.float32)

    if arr.dtype == np.int16:
        mono = arr.astype(np.float32) / 32768.0
    elif arr.dtype == np.int32:
        mono = arr.astype(np.float32) / 2147483648.0
    elif arr.dtype == np.uint8:
        mono = (arr.astype(np.float32) - 128.0) / 128.0
    else:
        mono = arr.astype(np.float32)

    if mono.ndim > 1:
        mono = np.mean(mono, axis=1, dtype=np.float32)

    peak = float(np.max(np.abs(mono)))
    if min_peak <= peak < max_peak:
        gain = min(target_peak / peak, max_gain)
        mono = mono * np.float32(gain)

    return np.clip(mono, -1.0, 1.0).astype(np.float32, copy=False)


def _load_wav_float32(audio_path: Path) -> np.ndarray | None:
    """Read a WAV file into normalized mono float32; return None if not a standard WAV."""
    try:
        _sr, data = wavfile.read(str(audio_path))
    except Exception:
        return None
    return normalize_audio_peak(data)


def _audio_fingerprint(audio_path: Path) -> tuple[int, int]:
    st = audio_path.stat()
    return int(st.st_size), int(st.st_mtime_ns)


def save_transcript_json(
    segments: Sequence[TranscriptSegment],
    path: Path | str,
    *,
    model_name: str = DEFAULT_WHISPER_MODEL,
    device: str = DEFAULT_WHISPER_DEVICE,
    audio_size: int | None = None,
    audio_mtime_ns: int | None = None,
) -> Path:
    """Atomically save transcript segments and source-audio fingerprint as UTF-8 JSON."""
    payload: dict[str, Any] = {
        "schema_version": TRANSCRIPT_SCHEMA_VERSION,
        "model": model_name,
        "device": device,
        "segments": [seg.to_dict() for seg in segments],
    }
    if audio_size is not None:
        payload["audio_size"] = audio_size
    if audio_mtime_ns is not None:
        payload["audio_mtime_ns"] = audio_mtime_ns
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


def _is_cache_valid(
    cache_path: Path, audio_path: Path, model_name: str
) -> bool:
    if not cache_path.exists() or not audio_path.exists():
        return False
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(raw, Mapping):
        return False
    if raw.get("model") != model_name:
        return False
    audio_size, audio_mtime_ns = _audio_fingerprint(audio_path)
    return (
        raw.get("audio_size") == audio_size
        and raw.get("audio_mtime_ns") == audio_mtime_ns
    )


def _default_model_factory(
    model_name: str, *, device: str, compute_type: str
) -> Any:
    # Avoid Hugging Face symlink warnings and Xet download stalls on Windows.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from faster_whisper import WhisperModel

    return WhisperModel(model_name, device=device, compute_type=compute_type)


def _call_model_transcribe(model: Any, audio_input: Any) -> Any:
    """Call model.transcribe with anti-hallucination kwargs, falling back for simple mocks."""
    try:
        return model.transcribe(
            audio_input,
            vad_filter=True,
            condition_on_previous_text=False,
        )
    except TypeError:
        try:
            return model.transcribe(audio_input, vad_filter=True)
        except TypeError:
            return model.transcribe(audio_input)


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
    Reuses ``cache_path`` only when ``force=False`` AND ``model``, ``audio_size``,
    and ``audio_mtime_ns`` match the current ``audio.wav``.
    """
    audio_target = Path(audio_path)
    if not audio_target.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_target}")

    cache_target = Path(cache_path) if cache_path is not None else None
    if (
        cache_target is not None
        and not force
        and _is_cache_valid(cache_target, audio_target, model_name)
    ):
        return load_transcript_json(cache_target)

    audio_size, audio_mtime_ns = _audio_fingerprint(audio_target)
    resolved_compute = compute_type
    if resolved_compute is None:
        resolved_compute = "int8" if device == "cpu" else "int8_float16"

    normalized = _load_wav_float32(audio_target)
    audio_input: Any = normalized if normalized is not None else str(audio_target)

    factory = model_factory or _default_model_factory
    model: Any | None = None
    segments: list[TranscriptSegment] = []
    try:
        model = factory(model_name, device=device, compute_type=resolved_compute)
        raw_segments, _info = _call_model_transcribe(model, audio_input)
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
            audio_size=audio_size,
            audio_mtime_ns=audio_mtime_ns,
        )
    return segments
