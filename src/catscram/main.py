from __future__ import annotations

import argparse
import logging
from pathlib import Path
from threading import Thread
from time import sleep

from catscram.camera import CameraError, create_camera
from catscram.config import AppConfig, load_config
from catscram.detector import DetectorError, create_detector, encode_jpeg
from catscram.gpio import GPIOError, GPIOOutput
from catscram.noisemaker import Noisemaker
from catscram.state import SharedState
from catscram.web import create_app


LOGGER = logging.getLogger("catscram")


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    config = load_config(args.config)
    if args.dry_run:
        config = _with_dry_run(config)
    if args.web_disabled:
        config = _with_web_disabled(config)

    state = SharedState()
    web_thread = start_web_server(config, state)
    if web_thread is not None:
        LOGGER.info("Web monitor listening on http://%s:%s", config.web.host, config.web.port)

    try:
        run_detection_loop(config, state)
    except KeyboardInterrupt:
        LOGGER.info("Shutting down")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RockPi 5C NPU cat detector")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.example.toml"),
        help="Path to TOML config file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not toggle GPIO even if gpio.enabled is true",
    )
    parser.add_argument(
        "--web-disabled",
        action="store_true",
        help="Disable the web monitor regardless of config",
    )
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["debug", "info", "warning", "error"],
    )
    return parser.parse_args()


def run_detection_loop(config: AppConfig, state: SharedState) -> None:
    camera = create_camera(config.camera)
    detector = create_detector(config.model, config.detection)
    gpio = GPIOOutput(config.gpio)
    noisemaker = Noisemaker(gpio, config.gpio, config.detection, state)
    frame_count = 0

    try:
        while True:
            frame = camera.read()
            frame_count += 1
            summary = detector.detect(frame)
            trigger = noisemaker.observe(summary.cat_present)
            annotated = detector.annotate(frame, summary.detections)
            jpeg = encode_jpeg(annotated)

            if config.detection.save_debug_frames:
                _save_debug_frame(config.detection.debug_frame_dir, frame_count, annotated)

            state.update_detection(
                frame_count=frame_count,
                detections=summary.detections,
                cat_present=summary.cat_present,
                cat_confidence=summary.cat_confidence,
                consecutive_cat_frames=trigger.consecutive_cat_frames,
                jpeg=jpeg,
            )
            sleep(config.detection.loop_sleep_seconds)
    except (CameraError, DetectorError, GPIOError) as exc:
        state.set_error(str(exc))
        LOGGER.exception("Runtime error")
        raise
    finally:
        noisemaker.close()
        detector.close()
        camera.close()


def start_web_server(config: AppConfig, state: SharedState) -> Thread | None:
    if not config.web.enabled:
        return None

    def run() -> None:
        import uvicorn

        app = create_app(state, config.web)
        uvicorn.run(app, host=config.web.host, port=config.web.port, log_level="warning")

    thread = Thread(target=run, name="catscram-web", daemon=True)
    thread.start()
    return thread


def _save_debug_frame(directory: Path, frame_count: int, frame: object) -> None:
    import cv2

    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / f"frame-{frame_count:08d}.jpg"), frame)


def _with_dry_run(config: AppConfig) -> AppConfig:
    from dataclasses import replace

    return replace(config, gpio=replace(config.gpio, dry_run=True))


def _with_web_disabled(config: AppConfig) -> AppConfig:
    from dataclasses import replace

    return replace(config, web=replace(config.web, enabled=False))


if __name__ == "__main__":
    main()
