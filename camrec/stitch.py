"""Offline stitch: merge per-episode record_NNN.mp4 files into one continuous video.

Usage:
    python -m camrec.stitch <task_dir> [--gap 0.3] [--fps 15] [--out record_stitched.mp4]
                                        [--episodes 1,3,5] [--snapshot-sec 3.0]

Reads record_NNN.mp4 files produced by separate-mode recording, inserts black
frames between episodes (same as continuous mode), and writes a single output mp4.

If snapshots/snapshot_NNN.jpg exists for an episode, it is prepended as a
snapshot_sec-long still clip before the recording.

Output defaults to <task_dir>/record_stitched.mp4.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import imageio
import numpy as np

from camrec.encoder import Mp4Writer


def _find_episode_files(task_dir: Path, episode_filter: list[int] | None) -> list[tuple[int, Path]]:
    pattern = re.compile(r"^record_(\d+)\.mp4$")
    entries = []
    for p in task_dir.iterdir():
        m = pattern.match(p.name)
        if m:
            entries.append((int(m.group(1)), p))
    entries.sort(key=lambda x: x[0])
    if episode_filter is not None:
        entries = [(idx, p) for idx, p in entries if idx in episode_filter]
    return entries


def _probe_size(path: Path) -> tuple[int, int]:
    """Return (width, height) from first frame of mp4."""
    reader = imageio.get_reader(str(path), format="FFMPEG")
    frame = reader.get_data(0)
    reader.close()
    h, w = frame.shape[:2]
    return w, h


def stitch(
    task_dir: Path,
    gap_sec: float = 0.3,
    output_fps: int = 15,
    snapshot_sec: float = 3.0,
    out_path: Path | None = None,
    episode_filter: list[int] | None = None,
) -> Path:
    task_dir = Path(task_dir)
    if out_path is None:
        out_path = task_dir / "record_stitched.mp4"

    entries = _find_episode_files(task_dir, episode_filter)
    if not entries:
        raise RuntimeError(f"No record_NNN.mp4 files found in {task_dir}")

    files = [p for _, p in entries]
    print(f"[stitch] {len(files)} episode(s): {[p.name for p in files]}")
    print(f"[stitch] gap={gap_sec}s  fps={output_fps}  snapshot={snapshot_sec}s  → {out_path}")

    w, h = _probe_size(files[0])
    n_gap_frames = int(gap_sec * output_fps)
    n_snap_frames = int(snapshot_sec * output_fps)
    black_frame = np.zeros((h, w, 3), dtype=np.uint8)

    with Mp4Writer(out_path, fps=output_fps, width=w, height=h) as writer:
        for ep_i, (idx, path) in enumerate(entries):
            # Prepend snapshot still if available
            snap_path = task_dir / "snapshots" / f"snapshot_{idx:03d}.jpg"
            if snap_path.exists():
                snap_bgr = cv2.imread(str(snap_path))
                if snap_bgr.shape[1] != w or snap_bgr.shape[0] != h:
                    snap_bgr = cv2.resize(snap_bgr, (w, h), interpolation=cv2.INTER_AREA)
                for _ in range(n_snap_frames):
                    writer.append(snap_bgr)
                print(f"[stitch]   snapshot_{idx:03d}.jpg: {n_snap_frames} frames ({snapshot_sec:.1f}s)")

            reader = imageio.get_reader(str(path), format="FFMPEG")
            n_written = 0
            for rgb in reader:
                bgr = rgb[:, :, ::-1]
                writer.append(bgr)
                n_written += 1
            reader.close()
            print(f"[stitch]   {path.name}: {n_written} frames written")

            if ep_i < len(entries) - 1:
                for _ in range(n_gap_frames):
                    writer.append(black_frame)

    print(f"[stitch] done → {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stitch per-episode record_NNN.mp4 files into one video."
    )
    parser.add_argument("task_dir", type=Path, help="Task directory containing record_NNN.mp4 files")
    parser.add_argument("--gap", type=float, default=0.3, metavar="SEC",
                        help="Black-frame gap between episodes in seconds (default: 0.3)")
    parser.add_argument("--fps", type=int, default=15,
                        help="Output FPS (default: 15)")
    parser.add_argument("--snapshot-sec", type=float, default=3.0, metavar="SEC",
                        help="Duration of snapshot still clip per episode (default: 3.0)")
    parser.add_argument("--out", type=Path, default=None, metavar="PATH",
                        help="Output path (default: <task_dir>/record_stitched.mp4)")
    parser.add_argument("--episodes", type=str, default=None, metavar="1,2,5",
                        help="Comma-separated episode indices to include (default: all)")
    args = parser.parse_args()

    episode_filter = None
    if args.episodes is not None:
        episode_filter = [int(x) for x in args.episodes.split(",")]

    stitch(args.task_dir, gap_sec=args.gap, output_fps=args.fps,
           snapshot_sec=args.snapshot_sec,
           out_path=args.out, episode_filter=episode_filter)


if __name__ == "__main__":
    main()
