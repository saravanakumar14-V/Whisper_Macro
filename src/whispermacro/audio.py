"""Local 16 kHz mono WAV microphone recorder with a mockable interface."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.io import wavfile

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1

StreamFactory = Callable[..., Any]


class AudioRecorderProtocol(Protocol):
    """Interface implemented by real and mock audio recorders."""

    @property
    def is_recording(self) -> bool: ...

    def start(self) -> None: ...

    def stop(self, output_path: Path | None = None) -> Path | None: ...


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
        self.device = device
        self._stream_factory = stream_factory
        self._lock = threading.Lock()
        self._frames: list[np.ndarray] = []
        self._stream: Any | None = None
        self._recording = False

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

    def stop(self, output_path: Path | None = None) -> Path | None:
        """Stop capturing and optionally write recorded audio to a WAV file."""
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

        if output_path is None or not was_recording:
            return None

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        audio_data = self._concatenate_frames(frames)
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

    @property
    def is_recording(self) -> bool:
        return self._recording

    def start(self) -> None:
        self._recording = True

    def stop(self, output_path: Path | None = None) -> Path | None:  # noqa: ARG002
        self._recording = False
        return None
