"""Plan snapshot: side camera latest frame + viser screenshot, side-by-side JPEG."""

from pathlib import Path

import cv2
import numpy as np

from camrec.recorder.writer import _draw_overlay


def _center_crop_to_ratio(bgr: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center-crop bgr to target_w/target_h aspect ratio, then resize."""
    src_h, src_w = bgr.shape[:2]
    target_ratio = target_w / target_h
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        new_w = int(src_h * target_ratio)
        x0 = (src_w - new_w) // 2
        bgr = bgr[:, x0:x0 + new_w]
    else:
        new_h = int(src_w / target_ratio)
        y0 = (src_h - new_h) // 2
        bgr = bgr[y0:y0 + new_h, :]
    return cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)


def assemble_snapshot(
    viser_jpg: bytes,
    side_bgr: np.ndarray,
    target_w: int,
    target_h: int,
    task: str,
    episode_idx: int,
    out_path: Path,
) -> None:
    """Combine side_bgr | viser screenshot and save to out_path.

    viser_jpg is JPEG-encoded RGB from client.get_render().
    side_bgr is BGR uint8 from the side-view CaptureThread.
    viser image is center-cropped to target_w×target_h ratio then resized.
    Both halves get the standard task/episode overlay.
    """
    viser_bgr = cv2.imdecode(np.frombuffer(viser_jpg, np.uint8), cv2.IMREAD_COLOR)
    viser_bgr = _center_crop_to_ratio(viser_bgr, target_w, target_h)
    _draw_overlay(viser_bgr, task, episode_idx)

    side = side_bgr.copy()
    _draw_overlay(side, task, episode_idx)

    composite = np.hstack([side, viser_bgr])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), composite, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[snapshot] → {out_path}")
