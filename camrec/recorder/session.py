"""Session FSM: IDLE → RECORDING → IDLE.

Owns the monotonic episode-index counter and the EpisodeContext lifecycle.
Composite encoding is dispatched asynchronously via a thread pool; stop()
returns immediately.

Threading model:
  - start(), stop(), shutdown() are all called from the IPC thread; mutual
    exclusion of start/stop is enforced by _state_lock.
  - Each episode has its own EpisodeContext. Once published to capture/writer,
    the ctx is the sole channel through which they communicate; the session
    never mutates ctx after publication, so there is no shared-state race.
"""

import concurrent.futures
import threading
from collections import deque
from datetime import datetime
from pathlib import Path

from camrec.recorder.capture import CaptureThread
from camrec.recorder.writer import WriterThread
from camrec.types import EpisodeContext, SessionState

_PER_EPISODE_BUFFER_MAXLEN = 4096   # ~270s at 15fps; per-episode, not shared


class Session:
    def __init__(
        self,
        captures: list[CaptureThread],
        writers: list[WriterThread],
        task: str,
        storage_root: Path,
        record_mode: str,                  # "separate" | "continuous"
        output_fps: int,
        inter_episode_gap_sec: float = 0.3,
        task_dir_override: Path | None = None,
        start_idx: int = 1,
    ):
        self._captures = captures
        self._writers_by_name = {w.name: w for w in writers}
        self._task = task
        self._record_mode = record_mode
        self._output_fps = output_fps
        self._inter_episode_gap_sec = inter_episode_gap_sec

        if task_dir_override is not None:
            self.task_dir = Path(task_dir_override)
            self.task_dir.mkdir(parents=True, exist_ok=True)
        else:
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.task_dir = Path(storage_root) / f"{task}_{ts}"
            self.task_dir.mkdir(parents=True, exist_ok=True)

        self._state_lock = threading.Lock()
        self._state = SessionState.IDLE
        self._next_idx = start_idx
        self._current_ctx: EpisodeContext | None = None

        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="compose"
        )
        self._pending: list[concurrent.futures.Future] = []
        self._continuous_ctxs: list[EpisodeContext] = []

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def next_idx(self) -> int:
        """Peek at the episode index that the next start() will allocate (does not increment)."""
        return self._next_idx

    # ----- IPC-thread API -------------------------------------------------

    def claim_idx(self) -> int:
        """Claim the current next_idx for a snapshot and advance the counter.

        Called when a snapshot is saved without (yet) starting a recording.
        Keeps camrec's counter in sync with the client's local ep_counter so
        that next_idx() always returns the true next available episode number.
        """
        with self._state_lock:
            idx = self._next_idx
            self._next_idx += 1
        return idx

    def start(self, hint_idx: int | None = None, exact_idx: int | None = None) -> int:
        with self._state_lock:
            if self._state == SessionState.RECORDING:
                raise RuntimeError("Already recording")

            if exact_idx is not None:
                # Pin to the exact episode number. If _next_idx is already past
                # exact_idx (e.g. claim_idx() already ran for this snapshot), keep
                # it; otherwise advance it past exact_idx so the next start() / claim
                # gets a fresh number.
                idx = exact_idx
                if exact_idx >= self._next_idx:
                    self._next_idx = exact_idx + 1
            elif hint_idx is not None and hint_idx > self._next_idx:
                self._next_idx = hint_idx
                idx = self._next_idx
                self._next_idx += 1
            else:
                idx = self._next_idx
                self._next_idx += 1

            ctx = self._build_context(idx)

            # Order matters:
            # 1) Open the gate before any consumer/producer wires it,
            #    so writers will not exit immediately on their first loop check.
            # 2) Attach to captures; capture starts appending to ctx.cam_buffers.
            # 3) Submit to writers; writer pulls ctx and starts draining.
            ctx.recording.set()
            for c in self._captures:
                c.set_episode(ctx)
            for w in self._writers_by_name.values():
                w.submit(ctx)

            self._current_ctx = ctx
            self._state = SessionState.RECORDING

        print(f"[session] START episode {idx:03d} → {self.task_dir}")
        return idx

    def stop(self) -> None:
        with self._state_lock:
            if self._state != SessionState.RECORDING:
                return
            self._state = SessionState.STOPPING

            ctx = self._current_ctx
            assert ctx is not None

            # 1) Close the gate (writer's drain-and-exit guard).
            # 2) Detach captures so a delayed read in capture (snapshot-old-ctx
            #    case) sees None on next iteration.
            ctx.recording.clear()
            for c in self._captures:
                c.set_episode(None)

            if self._record_mode == "separate":
                fut = self._pool.submit(self._compose_episode, ctx)
                self._pending.append(fut)
            else:
                self._continuous_ctxs.append(ctx)

            self._current_ctx = None
            self._state = SessionState.IDLE

        print(f"[session] STOP episode {ctx.idx:03d} (composite queued)")

    def shutdown(self) -> None:
        # State checks outside the lock: only the IPC thread calls shutdown.
        if self._state == SessionState.RECORDING:
            self.stop()

        if self._record_mode == "continuous" and self._continuous_ctxs:
            ctxs_snapshot = list(self._continuous_ctxs)
            fut = self._pool.submit(self._compose_continuous, ctxs_snapshot)
            self._pending.append(fut)

        for fut in self._pending:
            try:
                fut.result(timeout=120)
            except Exception as e:
                print(f"[session] composite error: {e}")
        self._pending.clear()
        self._pool.shutdown(wait=False)
        print("[session] shutdown complete")

    def save_snapshot(self, viser_jpg: bytes, episode_idx: int) -> None:
        """Assemble side_view + viser screenshot and save to snapshots/snapshot_NNN.jpg."""
        from camrec.recorder.snapshot import assemble_snapshot

        side_cap = next((c for c in self._captures if c.name == "side_view"), None)
        top_cap  = next((c for c in self._captures if c.name == "top_view"), None)

        if side_cap is None or top_cap is None:
            print("[session] WARNING: snapshot requires cameras named 'side_view' and 'top_view'")
            return

        frame = side_cap.get_latest()
        if frame is None:
            print("[session] WARNING: no frame available from side_view — snapshot skipped")
            return

        out_path = self.task_dir / "snapshots" / f"snapshot_{episode_idx:03d}.jpg"
        assemble_snapshot(
            viser_jpg=viser_jpg,
            side_bgr=frame.data,
            target_w=top_cap.camera.width,
            target_h=top_cap.camera.height,
            task=self._task,
            episode_idx=episode_idx,
            out_path=out_path,
        )

    # ----- internals ------------------------------------------------------

    def _build_context(self, idx: int) -> EpisodeContext:
        cam_out_paths: dict[str, Path] = {}
        cam_buffers: dict[str, deque] = {}
        cam_done: dict[str, threading.Event] = {}
        for name in self._writers_by_name:
            cam_dir = self.task_dir / f"cam_{name}"
            cam_dir.mkdir(parents=True, exist_ok=True)
            cam_out_paths[name] = cam_dir / f"record_{idx:03d}.mp4"
            cam_buffers[name] = deque(maxlen=_PER_EPISODE_BUFFER_MAXLEN)
            cam_done[name] = threading.Event()
        return EpisodeContext(
            idx=idx,
            task=self._task,
            cam_out_paths=cam_out_paths,
            cam_buffers=cam_buffers,
            cam_done=cam_done,
            recording=threading.Event(),
        )

    def _wait_episode_done(self, ctx: EpisodeContext, timeout: float = 60.0) -> bool:
        for name, evt in ctx.cam_done.items():
            if not evt.wait(timeout=timeout):
                print(f"[session] timeout waiting for writer {name} episode {ctx.idx:03d}")
                return False
        return True

    def _compose_episode(self, ctx: EpisodeContext) -> None:
        from camrec.composer.compose import compose_episode
        if not self._wait_episode_done(ctx):
            return
        out_path = self.task_dir / f"record_{ctx.idx:03d}.mp4"
        cam_dirs = {name: p.parent for name, p in ctx.cam_out_paths.items()}
        compose_episode(cam_dirs, ctx.idx, out_path, self._output_fps)

    def _compose_continuous(self, ctxs: list[EpisodeContext]) -> None:
        from camrec.composer.compose import compose_continuous
        for ctx in ctxs:
            if not self._wait_episode_done(ctx):
                return
        out_path = self.task_dir / "record.mp4"
        cam_dirs = {name: p.parent for name, p in ctxs[0].cam_out_paths.items()}
        episode_indices = [c.idx for c in ctxs]
        compose_continuous(
            cam_dirs, episode_indices, out_path,
            self._output_fps, self._inter_episode_gap_sec,
        )
