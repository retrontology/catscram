from __future__ import annotations

import numpy as np

from catscram.config import COCO_CLASS_NAMES
from catscram.detector import box_iou, decode_yolo_output, summarize_cat_detections
from catscram.state import Detection


def test_summarize_cat_detections_finds_highest_cat_confidence():
    detections = [
        Detection(class_id=15, label="cat", confidence=0.55, box=(0, 0, 10, 10)),
        Detection(class_id=0, label="person", confidence=0.99, box=(5, 5, 15, 15)),
        Detection(class_id=15, label="cat", confidence=0.75, box=(20, 20, 40, 40)),
    ]

    summary = summarize_cat_detections(detections, cat_class_id=15)

    assert summary.cat_present is True
    assert summary.cat_confidence == 0.75


def test_decode_yolo_output_filters_and_labels_cat():
    row = np.zeros((1, 85), dtype=np.float32)
    row[0, :4] = [320, 320, 100, 120]
    row[0, 4] = 0.9
    row[0, 5 + 15] = 0.8

    detections = decode_yolo_output(
        [row],
        class_names=COCO_CLASS_NAMES,
        confidence_threshold=0.5,
        nms_iou_threshold=0.45,
        frame_shape=(480, 640),
        model_input_size=(640, 640),
    )

    assert len(detections) == 1
    assert detections[0].label == "cat"
    assert round(detections[0].confidence, 3) == 0.72
    assert detections[0].box == (270, 195, 370, 285)


def test_box_iou_handles_overlap():
    assert round(box_iou((0, 0, 10, 10), (5, 5, 15, 15)), 3) == 0.143
