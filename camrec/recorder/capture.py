"""Per-camera capture thread.

Always running. Two outputs from the same read loop:
  _latest_frame  — single slot, always updated, for Flask MJPEG preview
  _active_ctx    — current EpisodeContext or None. While set and
                   ctx.recording is set, frames are appended to
                   ctx.cam_buffers[self.name].

Session controls _active_ctx via set_episode(). The capture loop snapshots
the reference each iteration, so there is no use-after-clear hazard.
"""

import threading

from camrec.cameras.base import CameraBase
from camrec.types import CameraState, EpisodeContext, Frame


class CaptureThread:
    def __init__(self, camera: CameraBase):
        self._camera = camera
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()

        self._latest_lock = threading.Lock()
        self._latest_frame: Frame | None = None

        # Reference assignment / load is atomic under the GIL.
        # The capture loop snapshots this before each use; in-flight races
        # (attach/detach right around the snapshot) only affect one or two
        # boundary frames, which is benign.
        self._active_ctx: EpisodeContext | None = None

        self.state = CameraState.CLOSED

    @property
    def name(self) -> str:
        return self._camera.name

    @property
    def camera(self) -> CameraBase:
        return self._camera

    def get_latest(self) -> Frame | None:
        with self._latest_lock:
            return self._latest_frame

    def set_episode(self, ctx: EpisodeContext | None) -> None:
        """Attach (ctx) or detach (None) the current episode."""
        self._active_ctx = ctx

    def start(self) -> None:
        self._camera.open()
        self.state = CameraState.OPEN
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run, name=f"capture-{self._camera.name}", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._camera.close()
        self.state = CameraState.CLOSED

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                bgr, t = self._camera.read()
            except Exception as e:
                print(f"[{self._camera.name}] read error: {e}")
                self.state = CameraState.DISCONNECTED
                break

            frame = Frame(bgr, t)

            with self._latest_lock:
                self._latest_frame = frame

            ctx = self._active_ctx  # snapshot ref; safe vs. detach race
            if ctx is not None and ctx.recording.is_set():
                ctx.cam_buffers[self._camera.name].append(frame)
