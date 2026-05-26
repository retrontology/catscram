from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from catscram.config import DetectionConfig, ModelConfig
from catscram.state import Detection


class DetectorError(RuntimeError):
    """Raised when the RKNN detector cannot run."""


@dataclass(frozen=True)
class DetectionSummary:
    detections: list[Detection]
    cat_present: bool
    cat_confidence: float


class CatDetector:
    def detect(self, frame: object) -> DetectionSummary:
        raise NotImplementedError

    def annotate(self, frame: object, detections: Sequence[Detection]) -> object:
        raise NotImplementedError

    def close(self) -> None:
        pass


class RKNNDetector(CatDetector):
    def __init__(self, model: ModelConfig, detection: DetectionConfig) -> None:
        self.model = model
        self.detection = detection
        self._rknn = _load_rknn(model.path)
        self._input_size = (model.input_width, model.input_height)

    def detect(self, frame: object) -> DetectionSummary:
        input_tensor, scale = preprocess_frame(frame, self._input_size)
        outputs = self._rknn.inference(inputs=[input_tensor])
        detections = decode_yolo_output(
            outputs,
            class_names=self.model.class_names,
            confidence_threshold=self.detection.confidence_threshold,
            nms_iou_threshold=self.detection.nms_iou_threshold,
            frame_shape=_frame_shape(frame),
            model_input_size=self._input_size,
            scale=scale,
        )
        return summarize_cat_detections(detections, self.model.cat_class_id)

    def annotate(self, frame: object, detections: Sequence[Detection]) -> object:
        try:
            import cv2
        except ImportError as exc:
            raise DetectorError("OpenCV is required for annotation") from exc

        annotated = frame.copy()
        for detection in detections:
            x1, y1, x2, y2 = detection.box
            color = (0, 0, 255) if detection.class_id == self.model.cat_class_id else (0, 255, 0)
            label = f"{detection.label} {detection.confidence:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )
        return annotated

    def close(self) -> None:
        self._rknn.release()


def create_detector(model: ModelConfig, detection: DetectionConfig) -> CatDetector:
    return RKNNDetector(model, detection)


def summarize_cat_detections(
    detections: Sequence[Detection], cat_class_id: int
) -> DetectionSummary:
    cat_confidences = [
        detection.confidence for detection in detections if detection.class_id == cat_class_id
    ]
    cat_confidence = max(cat_confidences, default=0.0)
    return DetectionSummary(
        detections=list(detections),
        cat_present=cat_confidence > 0.0,
        cat_confidence=cat_confidence,
    )


def preprocess_frame(frame: object, input_size: tuple[int, int]) -> tuple[np.ndarray, float]:
    try:
        import cv2
    except ImportError as exc:
        raise DetectorError("OpenCV is required for preprocessing") from exc

    height, width = _frame_shape(frame)
    input_width, input_height = input_size
    resized = cv2.resize(frame, (input_width, input_height))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = np.expand_dims(rgb, axis=0).astype(np.uint8)
    scale = min(input_width / width, input_height / height)
    return tensor, scale


def decode_yolo_output(
    outputs: Sequence[np.ndarray],
    *,
    class_names: Sequence[str],
    confidence_threshold: float,
    nms_iou_threshold: float,
    frame_shape: tuple[int, int],
    model_input_size: tuple[int, int],
    scale: float = 1.0,
) -> list[Detection]:
    predictions = _flatten_predictions(outputs)
    if predictions.size == 0:
        return []

    detections: list[Detection] = []
    frame_height, frame_width = frame_shape
    input_width, input_height = model_input_size
    x_scale = frame_width / input_width
    y_scale = frame_height / input_height

    for row in predictions:
        if row.shape[0] < 6:
            continue
        objectness = float(row[4])
        class_scores = row[5:]
        class_id = int(np.argmax(class_scores))
        confidence = objectness * float(class_scores[class_id])
        if confidence < confidence_threshold:
            continue

        cx, cy, width, height = [float(value) for value in row[:4]]
        x1 = int(max(0, (cx - width / 2) * x_scale))
        y1 = int(max(0, (cy - height / 2) * y_scale))
        x2 = int(min(frame_width - 1, (cx + width / 2) * x_scale))
        y2 = int(min(frame_height - 1, (cy + height / 2) * y_scale))
        if x2 <= x1 or y2 <= y1:
            continue

        label = class_names[class_id] if class_id < len(class_names) else str(class_id)
        detections.append(Detection(class_id=class_id, label=label, confidence=confidence, box=(x1, y1, x2, y2)))

    return non_max_suppression(detections, nms_iou_threshold)


def non_max_suppression(
    detections: Sequence[Detection], iou_threshold: float
) -> list[Detection]:
    remaining = sorted(detections, key=lambda detection: detection.confidence, reverse=True)
    selected: list[Detection] = []
    while remaining:
        current = remaining.pop(0)
        selected.append(current)
        remaining = [
            detection
            for detection in remaining
            if detection.class_id != current.class_id
            or box_iou(detection.box, current.box) < iou_threshold
        ]
    return selected


def box_iou(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int]
) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    intersection = inter_width * inter_height
    first_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    second_area = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = first_area + second_area - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def encode_jpeg(frame: object, quality: int = 80) -> bytes:
    try:
        import cv2
    except ImportError as exc:
        raise DetectorError("OpenCV is required for JPEG encoding") from exc

    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise DetectorError("Failed to encode frame as JPEG")
    return bytes(buffer)


def _flatten_predictions(outputs: Sequence[np.ndarray]) -> np.ndarray:
    if not outputs:
        return np.empty((0, 0), dtype=np.float32)

    arrays = [np.asarray(output) for output in outputs]
    candidates: list[np.ndarray] = []
    for array in arrays:
        squeezed = np.squeeze(array)
        if squeezed.ndim == 1 and squeezed.shape[0] >= 6:
            candidates.append(squeezed.reshape(1, -1))
        elif squeezed.ndim == 2:
            candidates.append(squeezed)
        elif squeezed.ndim == 3:
            candidates.append(squeezed.reshape(-1, squeezed.shape[-1]))

    if not candidates:
        return np.empty((0, 0), dtype=np.float32)

    feature_count = max(candidate.shape[-1] for candidate in candidates)
    compatible = [candidate for candidate in candidates if candidate.shape[-1] == feature_count]
    return np.concatenate(compatible, axis=0).astype(np.float32)


def _load_rknn(model_path: Path) -> object:
    if not model_path.exists():
        raise DetectorError(f"RKNN model not found: {model_path}")
    try:
        from rknnlite.api import RKNNLite
    except ImportError as exc:
        raise DetectorError("rknn-toolkit-lite2 is required on the RockPi for NPU inference") from exc

    rknn = RKNNLite()
    ret = rknn.load_rknn(str(model_path))
    if ret != 0:
        raise DetectorError(f"Failed to load RKNN model: {model_path}")
    ret = rknn.init_runtime()
    if ret != 0:
        raise DetectorError("Failed to initialize RKNN runtime")
    return rknn


def _frame_shape(frame: object) -> tuple[int, int]:
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) < 2:
        raise DetectorError("Frame must have an OpenCV-style shape")
    return int(shape[0]), int(shape[1])
