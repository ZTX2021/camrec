"""Generate black frames for the inter-episode gap in continuous mode."""

import numpy as np

from camrec.types import Frame


def make_black_frames(
    height: int,
    width: int,
    gap_sec: float,
    output_fps: int,
    t_after: float,
) -> list[Frame]:
    """Return a list of black frames with synthetic timestamps.

    Timestamps start at t_after + 1/output_fps and increment uniformly,
    so they fit between the preceding episode's last frame and the next
    episode's first frame without causing alignment issues.
    """
    n = max(1, round(gap_sec * output_fps))
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    dt = 1.0 / output_fps
    return [Frame(blank.copy(), t_after + (i + 1) * dt) for i in range(n)]
