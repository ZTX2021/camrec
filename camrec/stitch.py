"""Offline stitch: merge per-episode records and snapshots into one continuous video.

Usage:
    python -m camrec.stitch <task_dir> [--gap 0.3] [--fps 15] [--out record_stitched.mp4]
                                        [--episodes 1,3,5] [--snapshot-sec 3.0]

Scans both record_NNN.mp4 and snapshots/snapshot_NNN.jpg, merges the full union of
episode indices in chronological order:
  - snapshot-only episode → 3s still clip
  - record-only episode   → video
  - both present          → ERROR (aborts)

Output defaults to <task_dir>/record_stitched.mp4.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import imageio
import numpy as np

from camrec.encoder import Mp4Writer

_RED = "\033[91m"
_RST = "\033[0m"


def _collect_episodes(
    task_dir: Path,
    episode_filter: list[int] | None,
) -> list[tuple[int, Path | None, Path | None]]:
    """Return sorted list of (idx, record_path_or_None, snapshot_path_or_None).

    Aborts if any episode has both a record and a snapshot.
    """
    rec_pattern = re.compile(r"^record_(\d+)\.mp4$")
    records: dict[int, Path] = {}
    for p in task_dir.iterdir():
        m = rec_pattern.match(p.name)
        if m:
            records[int(m.group(1))] = p

    snapshots: dict[int, Path] = {}
    snap_dir = task_dir / "snapshots"
    if snap_dir.is_dir():
        snap_pattern = re.compile(r"^snapshot_(\d+)\.jpg$")
        for p in snap_dir.iterdir():
            m = snap_pattern.match(p.name)
            if m:
                snapshots[int(m.group(1))] = p

    # Collision check
    both = sorted(set(records) & set(snapshots))
    if both:
        for idx in both:
            print(f"{_RED}[stitch] ERROR: episode {idx:03d} has both "
                  f"record_{idx:03d}.mp4 and snapshot_{idx:03d}.jpg{_RST}")
        sys.exit(1)

    all_indices = sorted(set(records) | set(snapshots))
    if episode_filter is not None:
        all_indices = [i for i in all_indices if i in episode_filter]

    return [(idx, records.get(idx), snapshots.get(idx)) for idx in all_indices]


def _probe_size(path: Path) -> tuple[int, int]:
    """Return (width, height) from first frame of mp4."""
    reader = imageio.get_reader(str(path), format="FFMPEG")
    frame = reader.get_data(0)
    reader.close()
    h, w = frame.shape[:2]
    return w, h


def _probe_size_from_jpeg(path: Path) -> tuple[int, int]:
    bgr = cv2.imread(str(path))
    h, w = bgr.shape[:2]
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

    episodes = _collect_episodes(task_dir, episode_filter)
    if not episodes:
        raise RuntimeError(f"No record_NNN.mp4 or snapshot_NNN.jpg found in {task_dir}")

    n_rec  = sum(1 for _, r, _ in episodes if r is not None)
    n_snap = sum(1 for _, _, s in episodes if s is not None)
    print(f"[stitch] {len(episodes)} episode(s): {n_rec} video(s), {n_snap} snapshot(s)")
    print(f"[stitch] gap={gap_sec}s  fps={output_fps}  snapshot={snapshot_sec}s  → {out_path}")

    # Determine output frame size from first available asset
    first_rec  = next((r for _, r, _ in episodes if r  is not None), None)
    first_snap = next((s for _, _, s in episodes if s is not None), None)
    if first_rec is not None:
        w, h = _probe_size(first_rec)
    else:
        w, h = _probe_size_from_jpeg(first_snap)

    n_gap_frames  = int(gap_sec * output_fps)
    n_snap_frames = int(snapshot_sec * output_fps)
    black_frame   = np.zeros((h, w, 3), dtype=np.uint8)

    with Mp4Writer(out_path, fps=output_fps, width=w, height=h) as writer:
        for ep_i, (idx, rec_path, snap_path) in enumerate(episodes):

            if snap_path is not None:
                snap_bgr = cv2.imread(str(snap_path))
                if snap_bgr.shape[1] != w or snap_bgr.shape[0] != h:
                    snap_bgr = cv2.resize(snap_bgr, (w, h), interpolation=cv2.INTER_AREA)
                for _ in range(n_snap_frames):
                    writer.append(snap_bgr)
                print(f"[stitch]   snapshot_{idx:03d}.jpg: {n_snap_frames} frames ({snapshot_sec:.1f}s)")

            else:
                reader = imageio.get_reader(str(rec_path), format="FFMPEG")
                n_written = 0
                for rgb in reader:
                    writer.append(rgb[:, :, ::-1])
                    n_written += 1
                reader.close()
                print(f"[stitch]   record_{idx:03d}.mp4: {n_written} frames")

            if ep_i < len(episodes) - 1:
                for _ in range(n_gap_frames):
                    writer.append(black_frame)

    print(f"[stitch] done → {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stitch per-episode records and snapshots into one video."
    )
    parser.add_argument("task_dir", type=Path, help="Task directory")
    parser.add_argument("--gap", type=float, default=0.3, metavar="SEC",
                        help="Black-frame gap between episodes (default: 0.3)")
    parser.add_argument("--fps", type=int, default=15,
                        help="Output FPS (default: 15)")
    parser.add_argument("--snapshot-sec", type=float, default=3.0, metavar="SEC",
                        help="Duration of snapshot still clip (default: 3.0)")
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
