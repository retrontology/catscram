from __future__ import annotations

from catscram.state import Detection, SharedState


def test_shared_state_serializes_detection_and_jpeg():
    state = SharedState()
    jpeg = b"fake-jpeg"
    state.update_detection(
        frame_count=3,
        detections=[Detection(class_id=15, label="cat", confidence=0.8, box=(1, 2, 3, 4))],
        cat_present=True,
        cat_confidence=0.8,
        consecutive_cat_frames=2,
        jpeg=jpeg,
    )

    snapshot = state.snapshot().to_dict()

    assert snapshot["frame_count"] == 3
    assert snapshot["cat_present"] is True
    assert snapshot["detections"][0]["label"] == "cat"
    assert state.latest_jpeg() == jpeg
