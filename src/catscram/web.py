from __future__ import annotations

import asyncio

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response, StreamingResponse

from catscram.config import WebConfig
from catscram.state import SharedState


def create_app(state: SharedState, config: WebConfig) -> FastAPI:
    app = FastAPI(title="CatScram Monitor")

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        return DASHBOARD_HTML

    @app.get("/api/state")
    async def api_state() -> dict[str, object]:
        return state.snapshot().to_dict()

    @app.get("/snapshot.jpg")
    async def snapshot_jpeg() -> Response:
        jpeg = state.latest_jpeg()
        if jpeg is None:
            raise HTTPException(status_code=404, detail="No frame available yet")
        return Response(content=jpeg, media_type="image/jpeg")

    @app.get("/stream.mjpg")
    async def stream_mjpg() -> StreamingResponse:
        return StreamingResponse(
            _mjpeg_frames(state, config.mjpeg_fps),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app


async def _mjpeg_frames(state: SharedState, fps: float):
    delay = 1.0 / max(fps, 0.1)
    last_frame: bytes | None = None
    while True:
        jpeg = state.latest_jpeg()
        if jpeg is not None and jpeg != last_frame:
            last_frame = jpeg
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                + jpeg
                + b"\r\n"
            )
        await asyncio.sleep(delay)


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CatScram Monitor</title>
  <style>
    :root {
      color-scheme: dark light;
      font-family: system-ui, sans-serif;
      background: #111827;
      color: #f9fafb;
    }
    body {
      margin: 0;
      padding: 1rem;
    }
    main {
      display: grid;
      gap: 1rem;
      grid-template-columns: minmax(0, 2fr) minmax(18rem, 1fr);
      max-width: 1200px;
      margin: 0 auto;
    }
    img {
      width: 100%;
      border-radius: 0.75rem;
      background: #030712;
    }
    section {
      background: #1f2937;
      border-radius: 0.75rem;
      padding: 1rem;
    }
    .status {
      display: inline-block;
      border-radius: 999px;
      padding: 0.25rem 0.75rem;
      font-weight: 700;
    }
    .cat { background: #7f1d1d; }
    .clear { background: #14532d; }
    dl { display: grid; grid-template-columns: 10rem 1fr; gap: 0.5rem; }
    dt { color: #9ca3af; }
    dd { margin: 0; overflow-wrap: anywhere; }
    @media (max-width: 850px) {
      main { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <section>
      <h1>CatScram Monitor</h1>
      <img id="snapshot" alt="Latest camera frame">
    </section>
    <section>
      <h2>State</h2>
      <p><span id="catBadge" class="status clear">Loading</span></p>
      <dl id="state"></dl>
    </section>
  </main>
  <script>
    const snapshot = document.getElementById("snapshot");
    const stateList = document.getElementById("state");
    const catBadge = document.getElementById("catBadge");

    function setRow(label, value) {
      const dt = document.createElement("dt");
      const dd = document.createElement("dd");
      dt.textContent = label;
      dd.textContent = value ?? "n/a";
      stateList.append(dt, dd);
    }

    async function refresh() {
      const response = await fetch("/api/state", { cache: "no-store" });
      const state = await response.json();
      stateList.replaceChildren();
      catBadge.textContent = state.cat_present ? "Cat detected" : "Clear";
      catBadge.className = "status " + (state.cat_present ? "cat" : "clear");
      setRow("Health", state.health);
      setRow("Cat confidence", Number(state.cat_confidence).toFixed(3));
      setRow("Consecutive frames", state.consecutive_cat_frames);
      setRow("Frame count", state.frame_count);
      setRow("Detections", state.detection_count);
      setRow("GPIO active", state.gpio_active);
      setRow("Last cat", state.last_cat_seen_at);
      setRow("Last trigger", state.last_triggered_at);
      setRow("Cooldown until", state.cooldown_until);
      setRow("Error", state.error);
      snapshot.src = "/snapshot.jpg?t=" + Date.now();
    }

    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""
