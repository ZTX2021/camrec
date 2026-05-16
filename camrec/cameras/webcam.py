"""UVC webcam backend (e.g. eMeet C960). Capture via OpenCV, controls via v4l2-ctl."""

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from camrec import clocks
from camrec.cameras.base import CameraBase

# v4l2-ctl property names for known control keys in config.
# Any key not in this map is passed through as-is.
_V4L2_CONTROL_MAP = {
    "brightness": "brightness",
    "contrast": "contrast",
    "saturation": "saturation",
    "exposure_absolute": "exposure_absolute",
    "white_balance_auto": "white_balance_temperature_auto",
    "white_balance_temperature": "white_balance_temperature",
    "gain": "gain",
    "sharpness": "sharpness",
    "backlight_compensation": "backlight_compensation",
}

# cv2.VideoCapture property for fourcc
_FOURCC_MJPG = cv2.VideoWriter_fourcc(*"MJPG")


class UVCWebcam(CameraBase):
    """UVC webcam accessed by stable /dev/v4l/by-id/ path.

    Controls (brightness, contrast, exposure_absolute, etc.) are applied via
    v4l2-ctl after the device is opened, because cv2.CAP_PROP_* is unreliable
    for many webcam models.
    """

    def __init__(self, name: str, usb_path: str, width: int, height: int,
                 fps: int, rotate: int = 0, white_balance_auto: bool = True,
                 **controls):
        super().__init__(name, width, height, fps, rotate)
        self._usb_path = usb_path
        self._extra_controls = {"white_balance_temperature_auto": int(white_balance_auto)}
        for k, v in controls.items():
            if k in _V4L2_CONTROL_MAP:
                self._extra_controls[_V4L2_CONTROL_MAP[k]] = v
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> None:
        path = self._usb_path
        # Resolve symlink to actual /dev/videoN
        if "/by-id/" in path or "/by-path/" in path:
            path = str(Path(path).resolve())

        # V4L2 backend requires an integer device index, not a string path.
        import re
        m = re.search(r"/dev/video(\d+)$", path)
        if not m:
            raise RuntimeError(f"Cannot parse device index from path: {path}")
        device_idx = int(m.group(1))

        cap = cv2.VideoCapture(device_idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open webcam at {self._usb_path} (resolved: /dev/video{device_idx})")

        cap.set(cv2.CAP_PROP_FOURCC, _FOURCC_MJPG)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._apply_v4l2_controls(path)

    def _apply_v4l2_controls(self, device_path: str) -> None:
        if not self._extra_controls:
            return
        ctrl_str = ",".join(f"{k}={v}" for k, v in self._extra_controls.items())
        result = subprocess.run(
            ["v4l2-ctl", f"--device={device_path}", f"--set-ctrl={ctrl_str}"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            # Non-fatal: log and continue. Some controls may be unsupported.
            print(f"[{self.name}] v4l2-ctl warning: {result.stderr.strip()}")

    def _read_raw(self) -> tuple[np.ndarray, float]:
        while True:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            return frame, clocks.now()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
