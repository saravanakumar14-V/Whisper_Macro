"""Time-alignment between recorded DOM TraceEvents and spoken narration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from whispermacro.schema import Trace, TraceEvent
from whispermacro.transcriber import TranscriptSegment

DEFAULT_WINDOW_BEFORE = 2.0
DEFAULT_WINDOW_AFTER = 1.5


@dataclass(slots=True)
class AlignedStep:
    """A single recorded action paired with nearby spoken narration."""

    step_id: str
    index: int
    event: TraceEvent
    event_offset_sec: float
    narration: str
    segments: list[TranscriptSegment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this aligned step for compiler prompts and inspection."""
        return {
            "step_id": self.step_id,
            "index": self.index,
            "event_offset_sec": round(self.event_offset_sec, 3),
            "narration": self.narration,
            "event": self.event.to_dict(),
        }


@dataclass(slots=True)
class AlignedTrace:
    """Full aligned trace ready for compilation by the local LLM."""

    name: str
    start_url: str
    anchor_ts: float
    full_narration: str
    steps: list[AlignedStep] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this aligned trace to a plain dictionary."""
        return {
            "name": self.name,
            "start_url": self.start_url,
            "anchor_ts": self.anchor_ts,
            "full_narration": self.full_narration,
            "steps": [step.to_dict() for step in self.steps],
        }


def align_trace_and_transcript(
    trace: Trace,
    segments: Sequence[TranscriptSegment],
    *,
    window_before: float = DEFAULT_WINDOW_BEFORE,
    window_after: float = DEFAULT_WINDOW_AFTER,
) -> AlignedTrace:
    """Attach spoken TranscriptSegments within [-window_before, +window_after] of each event."""
    if window_before < 0 or window_after < 0:
        raise ValueError("Alignment window bounds must be non-negative")

    anchor_ts = (
        trace.audio_started_at if trace.audio_started_at is not None else trace.started_at
    )
    ordered_segments = sorted(segments, key=lambda seg: (seg.start, seg.end))
    full_narration = " ".join(
        seg.text.strip() for seg in ordered_segments if seg.text.strip()
    )

    steps: list[AlignedStep] = []
    for idx, event in enumerate(trace.events, start=1):
        offset = event.ts - anchor_ts
        win_start = offset - window_before
        win_end = offset + window_after

        matched = [
            seg
            for seg in ordered_segments
            if seg.end >= win_start and seg.start <= win_end
        ]
        narration = " ".join(seg.text.strip() for seg in matched if seg.text.strip())
        steps.append(
            AlignedStep(
                step_id=f"step_{idx}",
                index=idx,
                event=event,
                event_offset_sec=offset,
                narration=narration,
                segments=matched,
            )
        )

    return AlignedTrace(
        name=trace.name,
        start_url=trace.start_url,
        anchor_ts=anchor_ts,
        full_narration=full_narration,
        steps=steps,
    )
