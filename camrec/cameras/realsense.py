"""Intel RealSense D435 camera backend (color only, no depth)."""

import numpy as np
import pyrealsense2 as rs

from camrec import clocks
from camrec.cameras.base import CameraBase


class RealsenseCamera(CameraBase):
    """Captures color frames from a RealSense camera identified by serial number.

    Uses poll_for_frames (non-blocking) so the capture thread stays responsive
    to stop signals without needing a separate timeout mechanism.
    """

    def __init__(self, name: str, serial: str, width: int, height: int,
                 fps: int, rotate: int = 0, exposure: int | str = "auto",
                 white_balance: int | str = "auto", **_):
        super().__init__(name, width, height, fps, rotate)
        self._serial = serial
        self._exposure = exposure
        self._white_balance = white_balance
        self._pipeline: rs.pipeline | None = None

    def open(self) -> None:
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(self._serial)
        config.enable_stream(
            rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps
        )
        profile = pipeline.start(config)

        sensor = profile.get_device().first_color_sensor()
        if self._exposure == "auto":
            sensor.set_option(rs.option.enable_auto_exposure, 1)
        else:
            sensor.set_option(rs.option.enable_auto_exposure, 0)
            sensor.set_option(rs.option.exposure, float(self._exposure))

        if self._white_balance == "auto":
            sensor.set_option(rs.option.enable_auto_white_balance, 1)
        else:
            sensor.set_option(rs.option.enable_auto_white_balance, 0)
            sensor.set_option(rs.option.white_balance, float(self._white_balance))

        self._pipeline = pipeline

    def _read_raw(self) -> tuple[np.ndarray, float]:
        while True:
            frames = self._pipeline.poll_for_frames()
            if not frames:
                import time; time.sleep(0.001)
                continue
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            t = clocks.now()
            bgr = np.asanyarray(color_frame.get_data())
            return bgr, t

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None
