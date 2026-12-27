"""Typed trace schema and JSON/JSONL serialization helpers."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION = 1
REDACTED_VALUE = "[REDACTED]"

EventKind = Literal["click", "fill", "change", "keypress", "navigate"]
EventTarget = Literal["browser", "desktop"]
VALID_EVENT_KINDS: frozenset[str] = frozenset(
    {"click", "fill", "change", "keypress", "navigate"}
)
VALID_EVENT_TARGETS: frozenset[str] = frozenset({"browser", "desktop"})
ALLOWED_KEYPRESS_KEYS: frozenset[str] = frozenset({"Enter", "Tab", "Escape"})


@dataclass(slots=True)
class TraceEvent:
    """A single recorded browser or desktop interaction event."""

    ts: float
    kind: EventKind
    url: str
    selector_candidates: list[str]
    element_text: str
    value: str | None = None
    target: EventTarget = "browser"
    window_title: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this event to a plain JSON-compatible dictionary."""
        return {
            "ts": self.ts,
            "kind": self.kind,
            "url": self.url,
            "selector_candidates": list(self.selector_candidates),
            "element_text": self.element_text,
            "value": self.value,
            "target": self.target,
            "window_title": self.window_title,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceEvent:
        """Deserialize and validate a TraceEvent from a mapping (v1 compatible)."""
        if not isinstance(data, Mapping):
            raise ValueError(f"TraceEvent must be a mapping, got {type(data).__name__}")

        required = ("ts", "kind", "url", "selector_candidates", "element_text")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"TraceEvent missing required field(s): {', '.join(missing)}")

        ts = data["ts"]
        if isinstance(ts, bool) or not isinstance(ts, (int, float)):
            raise ValueError(f"TraceEvent.ts must be a number, got {type(ts).__name__}")

        kind = data["kind"]
        if not isinstance(kind, str) or kind not in VALID_EVENT_KINDS:
            raise ValueError(f"Invalid TraceEvent.kind: {kind!r}")

        url = data["url"]
        if not isinstance(url, str):
            raise ValueError(f"TraceEvent.url must be a str, got {type(url).__name__}")

        raw_selectors = data["selector_candidates"]
        if not isinstance(raw_selectors, list) or not all(
            isinstance(item, str) for item in raw_selectors
        ):
            raise ValueError("TraceEvent.selector_candidates must be a list of strings")

        element_text = data["element_text"]
        if not isinstance(element_text, str):
            raise ValueError(
                f"TraceEvent.element_text must be a str, got {type(element_text).__name__}"
            )

        value = data.get("value")
        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"TraceEvent.value must be a str or None, got {type(value).__name__}"
            )

        target = data.get("target", "browser")
        if not isinstance(target, str) or target not in VALID_EVENT_TARGETS:
            raise ValueError(f"Invalid TraceEvent.target: {target!r}")

        window_title = data.get("window_title")
        if window_title is not None and not isinstance(window_title, str):
            raise ValueError(
                f"TraceEvent.window_title must be a str or None, got {type(window_title).__name__}"
            )

        return cls(
            ts=float(ts),
            kind=kind,  # type: ignore[arg-type]
            url=url,
            selector_candidates=list(raw_selectors),
            element_text=element_text,
            value=value,
            target=target,  # type: ignore[arg-type]
            window_title=window_title,
        )


@dataclass(slots=True)
class Trace:
    """Recorded session metadata and ordered list of TraceEvents."""

    name: str
    start_url: str
    started_at: float
    ended_at: float | None = None
    audio_started_at: float | None = None
    events: list[TraceEvent] = field(default_factory=list)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialize this trace wrapper and all events to a plain dictionary."""
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "start_url": self.start_url,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "audio_started_at": self.audio_started_at,
            "events": [event.to_dict() for event in self.events],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Trace:
        """Deserialize and validate a Trace from a mapping."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Trace must be a mapping, got {type(data).__name__}")

        required = ("name", "start_url", "started_at", "events")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"Trace missing required field(s): {', '.join(missing)}")

        name = data["name"]
        if not isinstance(name, str) or not name:
            raise ValueError("Trace.name must be a non-empty string")

        start_url = data["start_url"]
        if not isinstance(start_url, str):
            raise ValueError("Trace.start_url must be a string")

        started_at = data["started_at"]
        if isinstance(started_at, bool) or not isinstance(started_at, (int, float)):
            raise ValueError("Trace.started_at must be a number")

        ended_at = data.get("ended_at")
        if ended_at is not None and (
            isinstance(ended_at, bool) or not isinstance(ended_at, (int, float))
        ):
            raise ValueError("Trace.ended_at must be a number or None")

        audio_started_at = data.get("audio_started_at")
        if audio_started_at is not None and (
            isinstance(audio_started_at, bool)
            or not isinstance(audio_started_at, (int, float))
        ):
            raise ValueError("Trace.audio_started_at must be a number or None")

        raw_events = data["events"]
        if not isinstance(raw_events, list):
            raise ValueError("Trace.events must be a list")

        schema_version = data.get("schema_version", SCHEMA_VERSION)
        if isinstance(schema_version, bool) or not isinstance(schema_version, int):
            raise ValueError("Trace.schema_version must be an int")

        return cls(
            name=name,
            start_url=start_url,
            started_at=float(started_at),
            ended_at=float(ended_at) if ended_at is not None else None,
            audio_started_at=(
                float(audio_started_at) if audio_started_at is not None else None
            ),
            events=[TraceEvent.from_dict(item) for item in raw_events],
            schema_version=schema_version,
        )


def _atomic_write_text(path: Path, content: str) -> Path:
    """Write UTF-8 text atomically using a sibling temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def save_trace_json(trace: Trace, path: Path | str) -> Path:
    """Atomically write a Trace as formatted UTF-8 JSON."""
    target = Path(path)
    payload = json.dumps(trace.to_dict(), indent=2, ensure_ascii=False) + "\n"
    return _atomic_write_text(target, payload)


def load_trace_json(path: Path | str) -> Trace:
    """Load and validate a Trace from a JSON file."""
    target = Path(path)
    data = json.loads(target.read_text(encoding="utf-8"))
    return Trace.from_dict(data)


def save_events_jsonl(events: Sequence[TraceEvent], path: Path | str) -> Path:
    """Atomically write TraceEvents as UTF-8 JSON Lines."""
    target = Path(path)
    lines = [json.dumps(event.to_dict(), ensure_ascii=False) for event in events]
    content = ("\n".join(lines) + "\n") if lines else ""
    return _atomic_write_text(target, content)


def append_event_jsonl(event: TraceEvent, path: Path | str) -> None:
    """Append a single TraceEvent as one line in a UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event.to_dict(), ensure_ascii=False) + "\n"
    with target.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line)


def load_events_jsonl(path: Path | str) -> list[TraceEvent]:
    """Load and validate TraceEvents from a UTF-8 JSONL file."""
    target = Path(path)
    events: list[TraceEvent] = []
    for lineno, line in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {lineno} of {target}: {exc}") from exc
        events.append(TraceEvent.from_dict(raw))
    return events
