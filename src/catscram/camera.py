from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from catscram.config import CameraConfig


class CameraError(RuntimeError):
    """Raised when a camera source cannot be opened or read."""


class FrameSource(Protocol):
    def read(self) -> object:
        """Return the next BGR frame."""

    def close(self) -> None:
        """Release camera resources."""


@dataclass
class OpenCVCamera:
    config: CameraConfig

    def __post_init__(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise CameraError("OpenCV is required for camera capture") from exc

        self._cv2 = cv2
        if self.config.source == "csi":
            if not self.config.gst_pipeline:
                raise CameraError("camera.gst_pipeline is required when camera.source = 'csi'")
            self._capture = cv2.VideoCapture(self.config.gst_pipeline, cv2.CAP_GSTREAMER)
        else:
            self._capture = cv2.VideoCapture(self.config.device)
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self._capture.set(cv2.CAP_PROP_FPS, self.config.fps)

        if not self._capture.isOpened():
            raise CameraError(f"Could not open {self.config.source} camera source")

    def read(self) -> object:
        ok, frame = self._capture.read()
        if not ok or frame is None:
            raise CameraError("Failed to read a frame from the camera")
        return frame

    def close(self) -> None:
        self._capture.release()


def create_camera(config: CameraConfig) -> FrameSource:
    return OpenCVCamera(config)
