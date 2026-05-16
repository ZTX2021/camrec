"""Timestamp-based multi-stream frame alignment (first-principles design).

Semantics:
  - Output covers ONLY the time interval where ALL streams have frames
    (trim-to-overlap: t_start = max(first_t), t_end = min(last_t)).
    No black-frame padding at edges.
  - Causality: for each output slot t_k, each stream yields the latest
    frame with t <= t_k (forward-fill). Never uses a "future" frame.
  - n_slots = floor((t_end - t_start) * output_fps) + 1
    (floor, NOT round — round can produce a final slot past t_end).

Difference from xArm_control_hug/rl/video_recorder.py:
  - xArm uses t_start=min / t_end=max (union interval, pads missing with black)
  - xArm uses round+1 which can produce slots past t_end
  - Here: trim semantics + floor+1 + no padding = always all cameras present
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from camrec.types import Frame


def compose_slots(
    streams: dict[str, list[Frame]],
    output_fps: int,
) -> Iterator[tuple[float, dict[str, np.ndarray]]]:
    """Yield (t_slot, {stream_name: bgr_frame}) for each output slot.

    Args:
        streams: dict mapping stream name → list of Frame(data, t), sorted by t.
        output_fps: output video frame rate.

    Yields:
        (t_slot, frames_dict) for k = 0 .. n_slots-1.

    Raises:
        ValueError: if any stream is empty or streams have no temporal overlap.
    """
    if not streams:
        raise ValueError("No streams provided")
    for name, frames in streams.items():
        if not frames:
            raise ValueError(f"Stream '{name}' is empty")

    # Sort each stream by timestamp (defensive; callers should pre-sort)
    sorted_streams = {
        name: sorted(frames, key=lambda f: f.t)
        for name, frames in streams.items()
    }

    # Trim-to-overlap interval
    t_start = max(s[0].t for s in sorted_streams.values())
    t_end = min(s[-1].t for s in sorted_streams.values())

    if t_end < t_start:
        raise ValueError(
            f"Streams have no temporal overlap: "
            f"t_start={t_start:.6f}, t_end={t_end:.6f}"
        )

    # floor + 1 ensures last slot time <= t_end (round can overshoot)
    n_slots = int((t_end - t_start) * output_fps) + 1

    for k in range(n_slots):
        t_slot = t_start + k / output_fps
        slot_frames: dict[str, np.ndarray] = {}

        for name, frames in sorted_streams.items():
            picked = _forward_fill(frames, t_slot)
            # t_start = max(first_t) guarantees every stream has a frame at t_slot=t_start
            assert picked is not None, (
                f"Stream '{name}': no frame at t_slot={t_slot:.6f} "
                f"(first frame t={frames[0].t:.6f})"
            )
            slot_frames[name] = picked

        yield t_slot, slot_frames


def _forward_fill(frames: list[Frame], t: float) -> np.ndarray | None:
    """Return data of the latest frame with timestamp <= t, or None."""
    result = None
    for f in frames:
        if f.t <= t + 1e-9:
            result = f.data
        else:
            break
    return result
