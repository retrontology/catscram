# CatScram

CatScram is a Python application for a RockPi 5C that watches a kitchen camera,
runs cat detection on the RK3588 NPU, shows the current state on a LAN web page,
and pulses a GPIO pin to trigger a noisemaker when a cat is detected.

## Architecture

```mermaid
flowchart LR
    Camera["USB or CSI camera"] --> Loop["Capture loop"]
    Loop --> Detector["RKNNLite detector"]
    Detector --> State["Shared state"]
    Detector --> Noisemaker["Noisemaker policy"]
    Noisemaker --> GPIO["libgpiod output"]
    State --> Web["FastAPI monitor"]
```

## RockPi Setup

Install system packages on the RockPi:

```bash
sudo apt update
sudo apt install python3-opencv python3-libgpiod gpiod
```

Install the Rockchip RKNN runtime for your OS image. On the board, inference uses
`rknn-toolkit-lite2` and imports `rknnlite.api.RKNNLite`.

Convert a YOLO-family model on a separate machine with `rknn-toolkit2`, targeting
`rk3588`, then copy the `.rknn` file to the RockPi. A COCO-trained model works as
a first pass because COCO includes class id `15` for `cat`.

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e .
```

If you want to run tests during development:

```bash
pip install -e ".[dev]"
pytest
```

## Configure

Copy the example config and edit it for your camera, RKNN model path, and GPIO
line:

```bash
cp config.example.toml config.toml
```

For a USB camera, start with:

```toml
[camera]
source = "usb"
device = 0
```

For a CSI camera, provide a GStreamer pipeline that matches your OS image and
camera module:

```toml
[camera]
source = "csi"
gst_pipeline = "v4l2src device=/dev/video0 ! video/x-raw,width=1280,height=720,framerate=15/1 ! videoconvert ! appsink"
```

## GPIO Safety

The GPIO pin should control a transistor, MOSFET, relay module, or other driver.
Do not power the noisemaker directly from the RockPi GPIO pin.

Use `gpioinfo` to find the chip and line, then test the chosen line with
`gpioset` before enabling CatScram. Keep `dry_run = true` until the noisemaker
driver is wired and tested.

## Run

```bash
catscram --config config.toml
```

For development without toggling hardware:

```bash
catscram --config config.toml --dry-run
```

The web monitor defaults to `http://<rockpi-hostname>:8080/` and exposes:

- `/` for the dashboard.
- `/api/state` for JSON status.
- `/snapshot.jpg` for the latest annotated frame.
- `/stream.mjpg` for an optional MJPEG stream.

Keep the web server on your private LAN unless you add authentication or place it
behind a secured reverse proxy.

## systemd

The example unit in `systemd/catscram.service` assumes the app lives in
`/opt/catscram`, runs from `/opt/catscram/.venv`, and reads
`/etc/catscram/config.toml`. Adjust those paths and the service user for your
deployment before enabling it.
