"""Flask MJPEG preview server.

Each camera gets an endpoint /stream/<cam_name>.
An index page at / shows all cameras in a simple HTML grid.

Single-browser use (multiple concurrent connections will increase CPU load
from JPEG encoding).
"""

import threading
from typing import TYPE_CHECKING

import cv2
from flask import Flask, Response

if TYPE_CHECKING:
    from camrec.recorder.capture import CaptureThread


def make_app(captures: "list[CaptureThread]") -> Flask:
    cam_map = {cap.name: cap for cap in captures}
    app = Flask(__name__)

    @app.route("/stream/<cam_name>")
    def stream(cam_name: str):
        if cam_name not in cam_map:
            return f"Unknown camera: {cam_name}", 404
        return Response(
            _generate(cam_map[cam_name]),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/")
    def index():
        imgs = "".join(
            f'<div style="display:inline-block;margin:4px">'
            f'<p style="text-align:center;color:white;font-family:monospace">{name}</p>'
            f'<img src="/stream/{name}" style="border:2px solid #444">'
            f'</div>'
            for name in cam_map
        )
        return (
            f'<!DOCTYPE html><html><head><title>camrec preview</title></head>'
            f'<body style="background:#111">{imgs}</body></html>'
        )

    return app


def _generate(capture: "CaptureThread"):
    import time
    while True:
        frame = capture.get_latest()
        if frame is None:
            time.sleep(0.033)
            continue
        ok, buf = cv2.imencode(".jpg", frame.data,
                               [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buf.tobytes()
            + b"\r\n"
        )


def start_server(captures: "list[CaptureThread]", port: int) -> threading.Thread:
    """Start Flask MJPEG server in a daemon thread. Returns thread."""
    app = make_app(captures)

    def _run():
        import logging
        log = logging.getLogger("werkzeug")
        log.setLevel(logging.ERROR)
        app.run(host="0.0.0.0", port=port, threaded=True)

    t = threading.Thread(target=_run, name="flask-mjpeg", daemon=True)
    t.start()
    print(f"[preview] MJPEG server started on http://0.0.0.0:{port}")
    return t
