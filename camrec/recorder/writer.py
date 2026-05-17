"""Per-camera mp4 writer thread.

Permanent worker consuming EpisodeContext jobs from a FIFO queue. For each
ctx, drains ctx.cam_buffers[self.name] into mp4 + .timestamps.txt sidecar;
on completion (writer.close() + ts_file.close()), sets ctx.cam_done[self.name]
so any composer waiting on this episode may proceed.

Each ctx carries its own buffer and done event — there is no shared mutable
state between writer and any other episode.
"""

import queue
import threading
import time

import cv2
import numpy as np

from camrec.cameras.base import CameraBase
from camrec.encoder import Mp4Writer
from camrec.types import EpisodeContext

_SHUTDOWN = object()   # sentinel posted by shutdown()

# Overlay style: two-line label in top-left, white text with black outline so
# it is legible on bright or dark backgrounds.
_OVERLAY_FONT = cv2.FONT_HERSHEY_SIMPLEX
_OVERLAY_SCALE = 0.8
_OVERLAY_LINE_HEIGHT = 30
_OVERLAY_ORIGIN = (10, 30)


def _draw_overlay(bgr: np.ndarray, task: str, idx: int) -> None:
    """Draw <task>\\n ep<NNN> in top-left. Mutates bgr in place."""
    lines = [task, f"ep{idx:03d}"]
    x, y0 = _OVERLAY_ORIGIN
    for i, text in enumerate(lines):
        org = (x, y0 + i * _OVERLAY_LINE_HEIGHT)
        cv2.putText(bgr, text, org, _OVERLAY_FONT, _OVERLAY_SCALE,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(bgr, text, org, _OVERLAY_FONT, _OVERLAY_SCALE,
                    (255, 255, 255), 1, cv2.LINE_AA)


class WriterThread:
    def __init__(self, camera: CameraBase):
        self._camera = camera
        self._jobs: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None

    @property
    def name(self) -> str:
        return self._camera.name

    def submit(self, ctx: EpisodeContext) -> None:
        self._jobs.put(ctx)

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._run, name=f"writer-{self.name}", daemon=True
        )
        self._thread.start()

    def shutdown(self) -> None:
        self._jobs.put(_SHUTDOWN)
        if self._thread is not None:
            self._thread.join(timeout=30.0)
            self._thread = None

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is _SHUTDOWN:
                break
            ctx: EpisodeContext = job
            try:
                self._write_episode(ctx)
            except Exception as e:
                print(f"[writer-{self.name}] error in episode {ctx.idx:03d}: {e}")
            finally:
                # Always set cam_done so composer waiters don't block forever;
                # if the write failed, composer will subsequently fail to read
                # the mp4 — fail-loud rather than fail-silent.
                ctx.cam_done[self.name].set()

    def _write_episode(self, ctx: EpisodeContext) -> None:
        out_path = ctx.cam_out_paths[self.name]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ts_path = out_path.with_suffix(".timestamps.txt")
        buf = ctx.cam_buffers[self.name]

        writer = Mp4Writer(out_path, fps=self._camera.fps,
                           width=self._camera.width, height=self._camera.height)
        ts_file = open(ts_path, "w")
        try:
            while ctx.recording.is_set() or buf:
                try:
                    frame = buf.popleft()
                except IndexError:
                    if not ctx.recording.is_set():
                        break
                    time.sleep(0.005)
                    continue
                # Copy before annotating — frame.data may also be referenced
                # by capture (latest_frame snapshot) and other consumers.
                bgr = frame.data.copy()
                _draw_overlay(bgr, ctx.task, ctx.idx)
                writer.append(bgr)
                ts_file.write(f"{frame.t:.9f}\n")
        finally:
            writer.close()
            ts_file.close()
