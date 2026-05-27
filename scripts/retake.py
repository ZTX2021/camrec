"""Re-record a single episode in an existing task directory.

Finds the unique <task>_YYYYMMDD-HHMMSS directory under --storage, starts a
camrec session pointing at it with _next_idx pinned to --episode, then behaves
exactly like a normal camrec.run session (IPC + MJPEG preview).

The deploy script's ep_counter syncs automatically: recorder.next_idx() returns
--episode, so the deploy script will record the correct episode number.

Usage:
    cd /home/grail/Desktop/tianxing/camrec
    python scripts/retake.py \\
        --config configs/bimanual_cam.yaml \\
        --storage /home/grail/recordings/Dex1B \\
        --task pear \\
        --episode 3
"""

import argparse
import re
import signal
import sys
import time
from pathlib import Path


def _find_task_dir(storage: Path, task: str) -> Path:
    pattern = re.compile(rf"^{re.escape(task)}_\d{{8}}-\d{{6}}$")
    matches = [d for d in storage.iterdir() if d.is_dir() and pattern.match(d.name)]
    if len(matches) == 0:
        print(f"[retake] ERROR: no directory matching '{task}_YYYYMMDD-HHMMSS' found in {storage}")
        sys.exit(1)
    if len(matches) > 1:
        names = sorted(m.name for m in matches)
        print(f"[retake] ERROR: multiple matching directories found — specify which to keep manually:")
        for n in names:
            print(f"  {n}")
        sys.exit(1)
    return matches[0]


def main() -> None:
    p = argparse.ArgumentParser(description="Retake a single episode in an existing task directory.")
    p.add_argument("--config",   required=True, help="Path to camera config yaml (same as original run)")
    p.add_argument("--storage",  required=True, help="Root recordings directory")
    p.add_argument("--task",     required=True, help="Task name")
    p.add_argument("--episode",  type=int, required=True, help="Episode index to overwrite")
    p.add_argument("--preview-fps",     type=float, default=5.0)
    p.add_argument("--preview-width",   type=int,   default=640)
    p.add_argument("--preview-quality", type=int,   default=70)
    args = p.parse_args()

    storage  = Path(args.storage)
    task_dir = _find_task_dir(storage, args.task)
    print(f"[retake] Task dir : {task_dir}")
    print(f"[retake] Overwrite: episode {args.episode:03d}")

    from camrec import config as cfg_mod
    from camrec.cameras.registry import build as build_camera
    from camrec.recorder.capture import CaptureThread
    from camrec.recorder.writer import WriterThread
    from camrec.recorder.session import Session
    from camrec.preview.flask_mjpeg import start_server
    from camrec.ipc.server import IPCServer

    cfg = cfg_mod.load(args.config)

    captures: list[CaptureThread] = []
    for cam_cfg in cfg["cameras"]:
        cam = build_camera(cam_cfg)
        cap = CaptureThread(cam)
        captures.append(cap)

    print("[retake] Opening cameras...")
    for cap in captures:
        cap.start()
        print(f"  ✓ {cap.name}")

    preview_port = cfg.get("preview", {}).get("port", 8090)
    start_server(captures, preview_port,
                 fps=args.preview_fps,
                 width=args.preview_width,
                 quality=args.preview_quality)

    writers: list[WriterThread] = []
    for cap in captures:
        w = WriterThread(cap.camera)
        writers.append(w)
        w.start()

    session = Session(
        captures=captures,
        writers=writers,
        task=args.task,
        storage_root=storage,
        record_mode=cfg.get("record_mode", "separate"),
        output_fps=cfg["output_fps"],
        inter_episode_gap_sec=cfg.get("inter_episode_gap_sec", 0.3),
        task_dir_override=task_dir,
        start_idx=args.episode,
    )

    ipc_port = cfg.get("ipc", {}).get("port", 9001)
    ipc = IPCServer(session, ipc_port)
    ipc.start()

    print(f"[retake] IPC on port {ipc_port}. Preview at http://localhost:{preview_port}/")
    print(f"[retake] Deploy script ep_counter will auto-sync to {args.episode}.")
    print(f"[retake] Ctrl-C or SHUTDOWN command to exit.")

    def _shutdown(sig=None, frame=None):
        print("\n[retake] Shutting down...")
        session.shutdown()
        for w in writers:
            w.shutdown()
        for cap in captures:
            cap.stop()
        ipc.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    while not ipc.shutdown_requested.is_set():
        time.sleep(0.2)

    _shutdown()


if __name__ == "__main__":
    main()
