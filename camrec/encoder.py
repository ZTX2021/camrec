"""Mp4Writer abstraction over imageio[ffmpeg].

Swap imageio for ffmpeg-python by replacing this file only.
"""

from pathlib import Path

import imageio
import numpy as np


class Mp4Writer:
    """Write H.264 mp4 frame by frame.

    Frames are expected as (H, W, 3) BGR uint8; they are converted to RGB
    before passing to imageio (imageio expects RGB).
    """

    def __init__(self, path: str | Path, fps: int, width: int, height: int):
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fps = fps
        self._writer = imageio.get_writer(
            str(self._path),
            fps=fps,
            format="FFMPEG",
            codec="libx264",
            macro_block_size=1,                  # allow arbitrary (H, W), not just multiples of 16
            output_params=["-movflags", "+faststart", "-crf", "18"],
        )

    def append(self, bgr: np.ndarray) -> None:
        rgb = bgr[:, :, ::-1]                    # BGR → RGB
        self._writer.append_data(rgb)

    def close(self) -> None:
        self._writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
