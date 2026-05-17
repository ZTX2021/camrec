from __future__ import annotations

import threading
from collections import deque, namedtuple
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

# (data, t): data is (H, W, 3) BGR uint8; t is time.monotonic() seconds
Frame = namedtuple("Frame", ["data", "t"])


class CameraState(Enum):
    CLOSED = auto()
    OPEN = auto()
    DISCONNECTED = auto()


class SessionState(Enum):
    IDLE = auto()
    RECORDING = auto()
    STOPPING = auto()
    POSTPROCESSING = auto()


@dataclass
class EpisodeContext:
    """All cross-thread state for one episode.

    Lifetime equals episode lifetime: created by Session.start(), referenced
    by CaptureThread (appends frames to cam_buffers while recording is set),
    WriterThread (drains cam_buffers, writes mp4 + sidecar, then sets cam_done),
    and the composer task (waits on cam_done, reads files). Never reused.

    The dataclass fields are immutable references; the mutable state lives
    inside the Events and deques they point to.
    """
    idx: int
    task: str
    cam_out_paths: dict[str, Path]
    cam_buffers: dict[str, deque]
    cam_done: dict[str, threading.Event]
    recording: threading.Event
