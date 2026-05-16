from abc import ABC, abstractmethod

import numpy as np


class CameraBase(ABC):
    """Abstract base for all camera backends.

    All cameras share a single capture path: open() → read() in a loop → close().
    read() returns (bgr_HxWx3_uint8, t_monotonic_seconds).
    """

    def __init__(self, name: str, width: int, height: int, fps: int, rotate: int = 0):
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        assert rotate in (0, 90, 180, 270), f"rotate must be 0/90/180/270, got {rotate}"
        self._rotate = rotate

    @abstractmethod
    def open(self) -> None:
        """Initialize hardware and start streaming."""

    @abstractmethod
    def _read_raw(self) -> tuple[np.ndarray, float]:
        """Return (bgr_HxWx3, t_monotonic). Called by read()."""

    def read(self) -> tuple[np.ndarray, float]:
        """Return (bgr_HxWx3, t_monotonic), with rotation applied."""
        bgr, t = self._read_raw()
        if self._rotate == 90:
            bgr = np.rot90(bgr, k=1)
        elif self._rotate == 180:
            bgr = np.rot90(bgr, k=2)
        elif self._rotate == 270:
            bgr = np.rot90(bgr, k=3)
        return bgr, t

    @abstractmethod
    def close(self) -> None:
        """Stop streaming and release hardware resources."""
