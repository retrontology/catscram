from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": self.confidence,
            "box": list(self.box),
        }


@dataclass
class AppSnapshot:
    started_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    frame_count: int = 0
    detection_count: int = 0
    cat_present: bool = False
    cat_confidence: float = 0.0
    consecutive_cat_frames: int = 0
    last_cat_seen_at: datetime | None = None
    gpio_active: bool = False
    last_triggered_at: datetime | None = None
    cooldown_until: datetime | None = None
    detections: list[Detection] = field(default_factory=list)
    health: str = "starting"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "started_at": _iso(self.started_at),
            "updated_at": _iso(self.updated_at),
            "frame_count": self.frame_count,
            "detection_count": self.detection_count,
            "cat_present": self.cat_present,
            "cat_confidence": self.cat_confidence,
            "consecutive_cat_frames": self.consecutive_cat_frames,
            "last_cat_seen_at": _iso(self.last_cat_seen_at),
            "gpio_active": self.gpio_active,
            "last_triggered_at": _iso(self.last_triggered_at),
            "cooldown_until": _iso(self.cooldown_until),
            "detections": [detection.to_dict() for detection in self.detections],
            "health": self.health,
            "error": self.error,
        }


class SharedState:
    def __init__(self) -> None:
        self._lock = Lock()
        self._snapshot = AppSnapshot()
        self._jpeg: bytes | None = None

    def update_detection(
        self,
        *,
        frame_count: int,
        detections: list[Detection],
        cat_present: bool,
        cat_confidence: float,
        consecutive_cat_frames: int,
        jpeg: bytes | None,
    ) -> None:
        with self._lock:
            now = utc_now()
            self._snapshot.updated_at = now
            self._snapshot.frame_count = frame_count
            self._snapshot.detection_count = len(detections)
            self._snapshot.cat_present = cat_present
            self._snapshot.cat_confidence = cat_confidence
            self._snapshot.consecutive_cat_frames = consecutive_cat_frames
            self._snapshot.detections = list(detections)
            self._snapshot.health = "running"
            self._snapshot.error = None
            if cat_present:
                self._snapshot.last_cat_seen_at = now
            if jpeg is not None:
                self._jpeg = jpeg

    def update_noisemaker(
        self,
        *,
        gpio_active: bool,
        last_triggered_at: datetime | None = None,
        cooldown_until: datetime | None = None,
    ) -> None:
        with self._lock:
            self._snapshot.updated_at = utc_now()
            self._snapshot.gpio_active = gpio_active
            if last_triggered_at is not None:
                self._snapshot.last_triggered_at = last_triggered_at
            if cooldown_until is not None:
                self._snapshot.cooldown_until = cooldown_until

    def set_error(self, message: str) -> None:
        with self._lock:
            self._snapshot.updated_at = utc_now()
            self._snapshot.health = "error"
            self._snapshot.error = message

    def snapshot(self) -> AppSnapshot:
        with self._lock:
            copy = AppSnapshot()
            copy.started_at = self._snapshot.started_at
            copy.updated_at = self._snapshot.updated_at
            copy.frame_count = self._snapshot.frame_count
            copy.detection_count = self._snapshot.detection_count
            copy.cat_present = self._snapshot.cat_present
            copy.cat_confidence = self._snapshot.cat_confidence
            copy.consecutive_cat_frames = self._snapshot.consecutive_cat_frames
            copy.last_cat_seen_at = self._snapshot.last_cat_seen_at
            copy.gpio_active = self._snapshot.gpio_active
            copy.last_triggered_at = self._snapshot.last_triggered_at
            copy.cooldown_until = self._snapshot.cooldown_until
            copy.detections = list(self._snapshot.detections)
            copy.health = self._snapshot.health
            copy.error = self._snapshot.error
            return copy

    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()
