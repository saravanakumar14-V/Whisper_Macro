"""Local 16 kHz mono WAV microphone recorder with device discovery and probing."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.io import wavfile

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1
LOW_AUDIO_RMS_THRESHOLD = 25.0

StreamFactory = Callable[..., Any]
DeviceProvider = Callable[[], tuple[list[dict[str, Any]], int | None]]


class AudioRecorderProtocol(Protocol):
    """Interface implemented by real and mock audio recorders."""

    @property
    def is_recording(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self, output_path: Path | None = None) -> Path | None: ...


def compute_audio_rms(audio_data: np.ndarray) -> float:
    """Compute float64 root-mean-square amplitude for an int16 audio array."""
    arr = np.asarray(audio_data, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


def resolve_device_arg(raw: str | int | None) -> int | str | None:
    """Convert CLI device strings like '1' into int indices while preserving names."""
    if raw is None or isinstance(raw, int):
        return raw
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return stripped


def _default_device_provider() -> tuple[list[dict[str, Any]], int | None]:
    import sounddevice as sd

    devices = list(sd.query_devices())
    default_pair = getattr(sd.default, "device", (None, None))
    default_in: int | None = None
    if isinstance(default_pair, (tuple, list)) and default_pair:
        cand = default_pair[0]
        if isinstance(cand, int) and cand >= 0:
            default_in = cand
    elif isinstance(default_pair, int) and default_pair >= 0:
        default_in = default_pair
    return devices, default_in


def list_input_devices(
    device_provider: DeviceProvider | None = None,
) -> list[dict[str, Any]]:
    """Return all available audio input devices with default flag metadata."""
    provider = device_provider or _default_device_provider
    raw_devices, default_index = provider()
    results: list[dict[str, Any]] = []
    for idx, dev in enumerate(raw_devices):
        max_in = int(dev.get("max_input_channels", 0) or 0)
        if max_in <= 0:
            continue
        results.append(
            {
                "index": idx,
                "name": str(dev.get("name", f"Device {idx}")),
                "channels": max_in,
                "default_samplerate": float(dev.get("default_samplerate", DEFAULT_SAMPLE_RATE)),
                "is_default": idx == default_index,
            }
        )
    return results


def probe_input_device(
    device: int | str | None = None,
    duration_sec: float = 1.0,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    stream_factory: StreamFactory | None = None,
    device_provider: DeviceProvider | None = None,
) -> dict[str, Any]:
    """Briefly record from an input device and return RMS/max amplitude diagnostics."""
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")

    resolved = resolve_device_arg(device)
    devices = list_input_devices(device_provider=device_provider)
    matched: dict[str, Any] | None = None
    if resolved is None:
        matched = next((d for d in devices if d["is_default"]), devices[0] if devices else None)
    elif isinstance(resolved, int):
        matched = next((d for d in devices if d["index"] == resolved), None)
    else:
        needle = resolved.lower()
        matched = next((d for d in devices if needle in d["name"].lower()), None)

    recorder = AudioRecorder(
        sample_rate=sample_rate,
        channels=DEFAULT_CHANNELS,
        device=resolved,
        stream_factory=stream_factory,
    )
    recorder.start()
    try:
        time.sleep(duration_sec)
    finally:
        samples = recorder.stop_and_get_samples()

    rms = compute_audio_rms(samples)
    max_amp = int(np.max(np.abs(samples))) if samples.size > 0 else 0
    return {
        "index": matched["index"] if matched is not None else resolved,
        "name": matched["name"] if matched is not None else (str(resolved) if resolved is not None else "default"),
        "is_default": bool(matched["is_default"]) if matched is not None else False,
        "duration_sec": float(duration_sec),
        "samples": int(samples.size),
        "rms": rms,
        "max_amplitude": max_amp,
        "signal_detected": rms >= LOW_AUDIO_RMS_THRESHOLD,
    }


class AudioRecorder:
    """Records 16 kHz mono int16 PCM audio in a background sounddevice stream."""

    def __init__(
        self,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        channels: int = DEFAULT_CHANNELS,
        device: int | str | None = None,
        stream_factory: StreamFactory | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}")

        self.sample_rate = sample_rate
        self.channels = channels
        self.device = resolve_device_arg(device)
        self._stream_factory = stream_factory
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream: Any | None = None
        self._recording = False
        self.last_rms: float = 0.0
        self.last_max_amplitude: int = 0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def _default_stream_factory(self, **kwargs: Any) -> Any:
        import sounddevice as sd

        return sd.InputStream(**kwargs)

    def _audio_callback(
        self,
        indata: np.ndarray,
        frames: int,  # noqa: ARG002
        time_info: Any,  # noqa: ARG002
        status: Any,  # noqa: ARG002
    ) -> None:
        chunk = np.asarray(indata, dtype=np.int16).copy()
        with self._lock:
            if self._recording:
                self._frames.append(chunk)

    def start(self) -> None:
        """Start capturing microphone audio in the background."""
        with self._lock:
            if self._recording:
                return
            self._frames = []
            self._recording = True
            self.last_rms = 0.0
            self.last_max_amplitude = 0
            factory = self._stream_factory or self._default_stream_factory

        # Create and start the stream outside self._lock so synchronous mock
        # callbacks and PortAudio's callback thread cannot deadlock on it.
        stream: Any | None = None
        try:
            stream = factory(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                device=self.device,
                callback=self._audio_callback,
            )
            stream.start()
        except Exception:
            with self._lock:
                self._recording = False
                self._stream = None
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            raise

        should_close = False
        with self._lock:
            if self._recording:
                self._stream = stream
            else:
                should_close = True
        if should_close:
            try:
                stream.stop()
            finally:
                stream.close()

    def _stop_and_drain(self) -> tuple[bool, list[np.ndarray]]:
        with self._lock:
            stream = self._stream
            was_recording = self._recording
            self._stream = None
            self._recording = False
            frames = self._frames
            self._frames = []

        if stream is not None:
            try:
                stream.stop()
            finally:
                stream.close()
        return was_recording, frames

    def stop_and_get_samples(self) -> np.ndarray:
        """Stop capturing and return the recorded int16 PCM samples without writing WAV."""
        _was_recording, frames = self._stop_and_drain()
        audio_data = self._concatenate_frames(frames)
        self.last_rms = compute_audio_rms(audio_data)
        self.last_max_amplitude = int(np.max(np.abs(audio_data))) if audio_data.size > 0 else 0
        return audio_data

    def stop(self, output_path: Path | None = None) -> Path | None:
        """Stop capturing and optionally write recorded audio to a WAV file."""
        was_recording, frames = self._stop_and_drain()
        audio_data = self._concatenate_frames(frames)
        self.last_rms = compute_audio_rms(audio_data)
        self.last_max_amplitude = int(np.max(np.abs(audio_data))) if audio_data.size > 0 else 0

        if output_path is None or not was_recording:
            return None

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        wavfile.write(str(target), self.sample_rate, audio_data)
        return target

    def _concatenate_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        if not frames:
            if self.channels == 1:
                return np.empty((0,), dtype=np.int16)
            return np.empty((0, self.channels), dtype=np.int16)

        normalized: list[np.ndarray] = []
        for frame in frames:
            arr = np.asarray(frame, dtype=np.int16)
            if self.channels == 1 and arr.ndim == 2 and arr.shape[1] == 1:
                arr = arr[:, 0]
            normalized.append(arr)
        return np.concatenate(normalized, axis=0)


class NoOpAudioRecorder:
    """Audio recorder stub used when --no-audio is specified."""

    def __init__(self) -> None:
        self._recording = False
        self.last_rms: float = 0.0
        self.last_max_amplitude: int = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        self._recording = True

    def stop(self, output_path: Path | None = None) -> Path | None:  # noqa: ARG002
        self._recording = False
        return None
