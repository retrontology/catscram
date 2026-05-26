from __future__ import annotations

from datetime import datetime, timezone

from catscram.config import DetectionConfig, GPIOConfig
from catscram.noisemaker import Noisemaker
from catscram.state import SharedState


class FakeGPIO:
    def __init__(self) -> None:
        self.values: list[bool] = []

    def set_active(self, active: bool) -> None:
        self.values.append(active)

    def close(self) -> None:
        pass


def test_noisemaker_requires_consecutive_cat_frames():
    gpio = FakeGPIO()
    state = SharedState()
    noisemaker = Noisemaker(
        gpio,
        GPIOConfig(dry_run=True, pulse_seconds=0.0, cooldown_seconds=10.0),
        DetectionConfig(consecutive_frames=2),
        state,
    )
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    first = noisemaker.observe(True, now=now)
    second = noisemaker.observe(True, now=now)

    assert first.triggered is False
    assert second.triggered is True
    assert gpio.values == [True, False]


def test_noisemaker_respects_cooldown():
    gpio = FakeGPIO()
    state = SharedState()
    noisemaker = Noisemaker(
        gpio,
        GPIOConfig(dry_run=True, pulse_seconds=0.0, cooldown_seconds=10.0),
        DetectionConfig(consecutive_frames=1),
        state,
    )
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    first = noisemaker.observe(True, now=now)
    second = noisemaker.observe(True, now=now)

    assert first.triggered is True
    assert second.triggered is False
    assert gpio.values == [True, False]
