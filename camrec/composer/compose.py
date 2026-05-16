"""Read per-camera mp4 + sidecar files and produce hstack composite mp4."""

from __future__ import annotations

from pathlib import Path

import imageio
import numpy as np

from camrec.composer.align import compose_slots
from camrec.composer.black_frame import make_black_frames
from camrec.encoder import Mp4Writer
from camrec.types import Frame


def _load_stream(mp4_path: Path, ts_path: Path) -> list[Frame]:
    """Read mp4 + timestamps sidecar, return list[Frame] sorted by t."""
    with open(ts_path) as f:
        timestamps = [float(line.strip()) for line in f if line.strip()]

    frames = []
    reader = imageio.get_reader(str(mp4_path), format="FFMPEG")
    for i, rgb_frame in enumerate(reader):
        if i >= len(timestamps):
            break
        bgr = rgb_frame[:, :, ::-1].copy()     # RGB → BGR
        frames.append(Frame(bgr, timestamps[i]))
    reader.close()
    return frames


def _hstack_frames(slot_frames: dict[str, np.ndarray], cam_order: list[str]) -> np.ndarray:
    return np.hstack([slot_frames[name] for name in cam_order])


def compose_episode(
    cam_dirs: dict[str, Path],
    episode_idx: int,
    out_path: Path,
    output_fps: int,
) -> None:
    """Produce hstack composite for one episode."""
    streams: dict[str, list[Frame]] = {}
    for cam_name, cam_dir in cam_dirs.items():
        mp4 = cam_dir / f"record_{episode_idx:03d}.mp4"
        ts = cam_dir / f"record_{episode_idx:03d}.timestamps.txt"
        if not mp4.exists() or not ts.exists():
            print(f"[compose] missing {mp4} or {ts}, skipping composite")
            return
        streams[cam_name] = _load_stream(mp4, ts)

    cam_order = list(cam_dirs.keys())
    first_frames = {name: streams[name][0].data for name in cam_order}
    composite_h = first_frames[cam_order[0]].shape[0]
    composite_w = sum(f.shape[1] for f in first_frames.values())

    writer = Mp4Writer(out_path, fps=output_fps,
                       width=composite_w, height=composite_h)
    try:
        for _, slot_frames in compose_slots(streams, output_fps):
            writer.append(_hstack_frames(slot_frames, cam_order))
    except ValueError as e:
        print(f"[compose] alignment error for episode {episode_idx}: {e}")
    finally:
        writer.close()

    print(f"[compose] wrote {out_path}")


def compose_continuous(
    cam_dirs: dict[str, Path],
    episode_indices: list[int],
    out_path: Path,
    output_fps: int,
    inter_episode_gap_sec: float,
) -> None:
    """Stitch all episodes into one mp4 with black-frame gaps between them."""
    if not episode_indices:
        return

    cam_order = list(cam_dirs.keys())

    # Load all episodes
    all_episode_streams: list[dict[str, list[Frame]]] = []
    for idx in episode_indices:
        streams: dict[str, list[Frame]] = {}
        for cam_name, cam_dir in cam_dirs.items():
            mp4 = cam_dir / f"record_{idx:03d}.mp4"
            ts = cam_dir / f"record_{idx:03d}.timestamps.txt"
            if not mp4.exists() or not ts.exists():
                print(f"[compose] missing {mp4}, skipping in continuous composite")
                break
            streams[cam_name] = _load_stream(mp4, ts)
        else:
            all_episode_streams.append(streams)

    if not all_episode_streams:
        return

    first_frame = all_episode_streams[0][cam_order[0]][0].data
    composite_h = first_frame.shape[0]
    composite_w = sum(
        all_episode_streams[0][name][0].data.shape[1] for name in cam_order
    )

    writer = Mp4Writer(out_path, fps=output_fps,
                       width=composite_w, height=composite_h)
    try:
        for ep_idx, streams in enumerate(all_episode_streams):
            try:
                for _, slot_frames in compose_slots(streams, output_fps):
                    writer.append(_hstack_frames(slot_frames, cam_order))
            except ValueError as e:
                print(f"[compose] episode {episode_indices[ep_idx]} alignment error: {e}")

            # Insert black gap between episodes (not after the last one)
            if ep_idx < len(all_episode_streams) - 1:
                t_last = max(s[-1].t for s in streams.values())
                blacks = make_black_frames(
                    composite_h, composite_w,
                    inter_episode_gap_sec, output_fps, t_last
                )
                for _ in blacks:
                    writer.append(np.zeros((composite_h, composite_w, 3), dtype=np.uint8))
    finally:
        writer.close()

    print(f"[compose] continuous composite → {out_path}")
