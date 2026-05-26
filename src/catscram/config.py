from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
import tomllib


COCO_CLASS_NAMES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


@dataclass(frozen=True)
class CameraConfig:
    source: Literal["usb", "csi"] = "usb"
    device: int | str = 0
    gst_pipeline: str | None = None
    width: int = 1280
    height: int = 720
    fps: int = 15


@dataclass(frozen=True)
class ModelConfig:
    path: Path = Path("models/cat-detector.rknn")
    input_width: int = 640
    input_height: int = 640
    cat_class_id: int = 15
    class_names: list[str] = field(default_factory=lambda: list(COCO_CLASS_NAMES))


@dataclass(frozen=True)
class DetectionConfig:
    confidence_threshold: float = 0.45
    nms_iou_threshold: float = 0.45
    consecutive_frames: int = 3
    loop_sleep_seconds: float = 0.01
    save_debug_frames: bool = False
    debug_frame_dir: Path = Path("debug-frames")


@dataclass(frozen=True)
class GPIOConfig:
    enabled: bool = True
    dry_run: bool = False
    chip: str = "/dev/gpiochip3"
    line: int = 21
    active_high: bool = True
    pulse_seconds: float = 0.5
    cooldown_seconds: float = 20.0


@dataclass(frozen=True)
class WebConfig:
    enabled: bool = True
    host: str = "0.0.0.0"
    port: int = 8080
    mjpeg_fps: float = 5.0


@dataclass(frozen=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    gpio: GPIOConfig = field(default_factory=GPIOConfig)
    web: WebConfig = field(default_factory=WebConfig)


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("rb") as file:
        raw = tomllib.load(file)
    return parse_config(raw, base_dir=config_path.parent)


def parse_config(raw: dict[str, Any], base_dir: Path | None = None) -> AppConfig:
    base = base_dir or Path.cwd()
    return AppConfig(
        camera=_camera_config(raw.get("camera", {})),
        model=_model_config(raw.get("model", {}), base),
        detection=_detection_config(raw.get("detection", {}), base),
        gpio=_gpio_config(raw.get("gpio", {})),
        web=_web_config(raw.get("web", {})),
    )


def _camera_config(raw: dict[str, Any]) -> CameraConfig:
    return CameraConfig(
        source=raw.get("source", CameraConfig.source),
        device=raw.get("device", CameraConfig.device),
        gst_pipeline=raw.get("gst_pipeline"),
        width=int(raw.get("width", CameraConfig.width)),
        height=int(raw.get("height", CameraConfig.height)),
        fps=int(raw.get("fps", CameraConfig.fps)),
    )


def _model_config(raw: dict[str, Any], base: Path) -> ModelConfig:
    path = _resolve_path(raw.get("path", ModelConfig.path), base)
    class_names = raw.get("class_names", COCO_CLASS_NAMES)
    return ModelConfig(
        path=path,
        input_width=int(raw.get("input_width", ModelConfig.input_width)),
        input_height=int(raw.get("input_height", ModelConfig.input_height)),
        cat_class_id=int(raw.get("cat_class_id", ModelConfig.cat_class_id)),
        class_names=list(class_names),
    )


def _detection_config(raw: dict[str, Any], base: Path) -> DetectionConfig:
    return DetectionConfig(
        confidence_threshold=float(
            raw.get("confidence_threshold", DetectionConfig.confidence_threshold)
        ),
        nms_iou_threshold=float(
            raw.get("nms_iou_threshold", DetectionConfig.nms_iou_threshold)
        ),
        consecutive_frames=int(raw.get("consecutive_frames", DetectionConfig.consecutive_frames)),
        loop_sleep_seconds=float(
            raw.get("loop_sleep_seconds", DetectionConfig.loop_sleep_seconds)
        ),
        save_debug_frames=bool(raw.get("save_debug_frames", DetectionConfig.save_debug_frames)),
        debug_frame_dir=_resolve_path(raw.get("debug_frame_dir", DetectionConfig.debug_frame_dir), base),
    )


def _gpio_config(raw: dict[str, Any]) -> GPIOConfig:
    return GPIOConfig(
        enabled=bool(raw.get("enabled", GPIOConfig.enabled)),
        dry_run=bool(raw.get("dry_run", GPIOConfig.dry_run)),
        chip=str(raw.get("chip", GPIOConfig.chip)),
        line=int(raw.get("line", GPIOConfig.line)),
        active_high=bool(raw.get("active_high", GPIOConfig.active_high)),
        pulse_seconds=float(raw.get("pulse_seconds", GPIOConfig.pulse_seconds)),
        cooldown_seconds=float(raw.get("cooldown_seconds", GPIOConfig.cooldown_seconds)),
    )


def _web_config(raw: dict[str, Any]) -> WebConfig:
    return WebConfig(
        enabled=bool(raw.get("enabled", WebConfig.enabled)),
        host=str(raw.get("host", WebConfig.host)),
        port=int(raw.get("port", WebConfig.port)),
        mjpeg_fps=float(raw.get("mjpeg_fps", WebConfig.mjpeg_fps)),
    )


def _resolve_path(value: str | Path, base: Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return base / path
