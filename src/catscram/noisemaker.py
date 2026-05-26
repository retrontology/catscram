from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from time import sleep

from catscram.config import DetectionConfig, GPIOConfig
from catscram.gpio import GPIOOutput
from catscram.state import SharedState


@dataclass(frozen=True)
class TriggerResult:
    triggered: bool
    consecutive_cat_frames: int
    last_triggered_at: datetime | None
    cooldown_until: datetime | None


class Noisemaker:
    def __init__(
        self,
        gpio: GPIOOutput,
        gpio_config: GPIOConfig,
        detection_config: DetectionConfig,
        state: SharedState,
    ) -> None:
        self._gpio = gpio
        self._gpio_config = gpio_config
        self._detection_config = detection_config
        self._state = state
        self._consecutive_cat_frames = 0
        self._last_triggered_at: datetime | None = None
        self._cooldown_until: datetime | None = None

    @property
    def consecutive_cat_frames(self) -> int:
        return self._consecutive_cat_frames

    def observe(self, cat_present: bool, now: datetime | None = None) -> TriggerResult:
        current_time = now or datetime.now(timezone.utc)
        if cat_present:
            self._consecutive_cat_frames += 1
        else:
            self._consecutive_cat_frames = 0

        should_trigger = (
            self._consecutive_cat_frames >= self._detection_config.consecutive_frames
            and not self._in_cooldown(current_time)
        )
        if should_trigger:
            self._trigger(current_time)
            return TriggerResult(
                triggered=True,
                consecutive_cat_frames=self._consecutive_cat_frames,
                last_triggered_at=self._last_triggered_at,
                cooldown_until=self._cooldown_until,
            )

        self._state.update_noisemaker(
            gpio_active=False,
            last_triggered_at=self._last_triggered_at,
            cooldown_until=self._cooldown_until,
        )
        return TriggerResult(
            triggered=False,
            consecutive_cat_frames=self._consecutive_cat_frames,
            last_triggered_at=self._last_triggered_at,
            cooldown_until=self._cooldown_until,
        )

    def close(self) -> None:
        self._gpio.close()

    def _trigger(self, now: datetime) -> None:
        self._last_triggered_at = now
        self._cooldown_until = now + timedelta(seconds=self._gpio_config.cooldown_seconds)
        self._state.update_noisemaker(
            gpio_active=True,
            last_triggered_at=self._last_triggered_at,
            cooldown_until=self._cooldown_until,
        )
        self._gpio.set_active(True)
        sleep(self._gpio_config.pulse_seconds)
        self._gpio.set_active(False)
        self._state.update_noisemaker(
            gpio_active=False,
            last_triggered_at=self._last_triggered_at,
            cooldown_until=self._cooldown_until,
        )

    def _in_cooldown(self, now: datetime) -> bool:
        return self._cooldown_until is not None and now < self._cooldown_until
