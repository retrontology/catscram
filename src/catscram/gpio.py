from __future__ import annotations

from dataclasses import dataclass

from catscram.config import GPIOConfig


class GPIOError(RuntimeError):
    """Raised when GPIO output cannot be configured or changed."""


@dataclass
class GPIOOutput:
    config: GPIOConfig

    def __post_init__(self) -> None:
        self._request = None
        self._line_settings = None
        self._value_active = None
        self._value_inactive = None

        if not self.config.enabled or self.config.dry_run:
            return

        try:
            import gpiod
            from gpiod.line import Direction, Value
        except ImportError as exc:
            raise GPIOError("python3-libgpiod is required for GPIO output") from exc

        self._gpiod = gpiod
        self._value_active = Value.ACTIVE if self.config.active_high else Value.INACTIVE
        self._value_inactive = Value.INACTIVE if self.config.active_high else Value.ACTIVE
        self._line_settings = gpiod.LineSettings(
            direction=Direction.OUTPUT,
            output_value=self._value_inactive,
        )
        self._request = gpiod.request_lines(
            self.config.chip,
            consumer="catscram",
            config={self.config.line: self._line_settings},
        )

    @property
    def available(self) -> bool:
        return self.config.enabled

    @property
    def dry_run(self) -> bool:
        return self.config.dry_run or not self.config.enabled

    def set_active(self, active: bool) -> None:
        if not self.config.enabled:
            return
        if self.config.dry_run:
            return
        if self._request is None:
            raise GPIOError("GPIO line has not been requested")
        value = self._value_active if active else self._value_inactive
        self._request.set_value(self.config.line, value)

    def close(self) -> None:
        if self._request is None:
            return
        self.set_active(False)
        self._request.release()
        self._request = None
