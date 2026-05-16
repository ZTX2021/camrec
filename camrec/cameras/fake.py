"""Synthetic camera for unit tests and dry-runs. No hardware required."""

import time

import numpy as np

from camrec import clocks
from camrec.cameras.base import CameraBase


class FakeCamera(CameraBase):
    """Generates a moving gradient frame at a fixed fps.

    The gradient shifts by 1 pixel per frame so you can visually verify
    frames are advancing and timing is correct.
    """

    def __init__(self, name: str, width: int, height: int, fps: int,
                 color: tuple[int, int, int] = (0, 120, 255), rotate: int = 0):
        super().__init__(name, width, height, fps, rotate)
        self._color = np.array(color, dtype=np.uint8)  # BGR
        self._frame_idx = 0
        self._open = False

    def open(self) -> None:
        self._frame_idx = 0
        self._open = True

    def _read_raw(self) -> tuple[np.ndarray, float]:
        period = 1.0 / self.fps
        time.sleep(period)

        # Moving gradient: base hue channel shifts with frame index
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        shift = self._frame_idx % self.width
        xs = (np.arange(self.width) + shift) % self.width
        gradient = (xs / self.width * 255).astype(np.uint8)
        frame[:, :, 0] = self._color[0]
        frame[:, :, 1] = gradient[np.newaxis, :]
        frame[:, :, 2] = self._color[2]

        self._frame_idx += 1
        return frame, clocks.now()

    def close(self) -> None:
        self._open = False
