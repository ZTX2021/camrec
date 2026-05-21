"""Main entry point: python -m camrec.run

Modes:
  record   — start all cameras, serve MJPEG preview, listen for IPC commands
  preview  — start all cameras, serve MJPEG preview only (no recording)
"""

import argparse
import signal
import sys
import time
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="camrec multi-camera recorder")
    p.add_argument("--mode", choices=["record", "preview"], default="record")
    p.add_argument("--config", required=True, help="Path to bimanual_cam.yaml")
    p.add_argument("--task", default=None,
                   help="Task name (required in record mode; prompted if absent)")
    p.add_argument("--storage", default=None,
                   help="Root directory for recordings (required in record mode)")
    p.add_argument("--preview-fps", type=float, default=5.0,
                   help="MJPEG preview frame rate (default 5). Lower values reduce SSH bandwidth.")
    p.add_argument("--preview-width", type=int, default=640,
                   help="MJPEG preview width in pixels (default 640). Height scaled proportionally.")
    p.add_argument("--preview-quality", type=int, default=70,
                   help="MJPEG preview JPEG quality 1-95 (default 70).")
    return p


def main() -> None:
    args = _build_parser().parse_args()
    from camrec import config as cfg_mod
    from camrec.cameras.registry import build as build_camera
    from camrec.recorder.capture import CaptureThread
    from camrec.recorder.writer import WriterThread
    from camrec.recorder.session import Session
    from camrec.preview.flask_mjpeg import start_server
    from camrec.ipc.server import IPCServer

    cfg = cfg_mod.load(args.config)

    # ---- Build cameras & start capture threads ----
    captures: list[CaptureThread] = []
    for cam_cfg in cfg["cameras"]:
        cam = build_camera(cam_cfg)
        cap = CaptureThread(cam)
        captures.append(cap)

    print("[camrec] Opening cameras...")
    for cap in captures:
        cap.start()
        print(f"  ✓ {cap.name}")

    # ---- Start Flask MJPEG preview ----
    preview_port = cfg.get("preview", {}).get("port", 8090)
    start_server(captures, preview_port, fps=args.preview_fps,
                 width=args.preview_width, quality=args.preview_quality)

    if args.mode == "preview":
        print(f"[camrec] Preview-only mode. Open http://localhost:{preview_port}/")
        _wait_for_interrupt(captures)
        return

    # ---- record mode ----
    task = args.task
    if not task:
        task = input("[camrec] Enter task name: ").strip()
    if not task:
        print("[camrec] ERROR: task name required")
        sys.exit(1)

    storage = args.storage
    if not storage:
        print("[camrec] ERROR: --storage is required in record mode")
        sys.exit(1)

    # ---- Build writers + session ----
    writers: list[WriterThread] = []
    for cap in captures:
        w = WriterThread(cap.camera)
        writers.append(w)
        w.start()

    session = Session(
        captures=captures,
        writers=writers,
        task=task,
        storage_root=Path(storage),
        record_mode=cfg.get("record_mode", "separate"),
        output_fps=cfg["output_fps"],
        inter_episode_gap_sec=cfg.get("inter_episode_gap_sec", 0.3),
    )

    ipc_port = cfg.get("ipc", {}).get("port", 9001)
    ipc = IPCServer(session, ipc_port)
    ipc.start()

    print(f"[camrec] Ready. task={task!r}, storage={storage}")
    print(f"[camrec] IPC on port {ipc_port}. Preview at http://localhost:{preview_port}/")

    def _shutdown(sig=None, frame=None):
        print("\n[camrec] Shutting down...")
        session.shutdown()
        for w in writers:
            w.shutdown()
        for cap in captures:
            cap.stop()
        ipc.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    # Wait for SHUTDOWN command from client or Ctrl-C
    while not ipc.shutdown_requested.is_set():
        time.sleep(0.2)

    _shutdown()


def _wait_for_interrupt(captures):
    import signal
    stop = [False]
    def _sig(s, f): stop[0] = True
    signal.signal(signal.SIGINT, _sig)
    print("Press Ctrl-C to stop.")
    while not stop[0]:
        time.sleep(0.5)
    for cap in captures:
        cap.stop()


if __name__ == "__main__":
    main()
