"""Golden tests for composer/align.py.

Numerical walkthrough (matches plan §5, Q9):
  head: 30 fps, first frame at t=0.0
  side: 30 fps, first frame at t=0.150 (150ms startup skew)
  Both record until t≈10s.
  output_fps=15

Expected:
  t_start = max(0.0, 0.150) = 0.150
  t_end   = min(last_head_t, last_side_t)
  n_slots = floor((t_end - t_start) * 15) + 1
  slot 0  picks head[4] (t=4/30=0.1333 ≤ 0.150) and side[0] (t=0.150)
  slot 147 checks last valid assignment
"""

import math

import numpy as np
import pytest

from camrec.composer.align import _forward_fill, compose_slots
from camrec.types import Frame


def _make_stream(n_frames: int, fps: float, t_start: float) -> list[Frame]:
    return [
        Frame(data=np.zeros((4, 4, 3), dtype=np.uint8), t=t_start + i / fps)
        for i in range(n_frames)
    ]


def _tagged_stream(n_frames: int, fps: float, t_start: float, tag: int) -> list[Frame]:
    """Like _make_stream but data[0,0,0] == frame_index for identity checks."""
    frames = []
    for i in range(n_frames):
        d = np.zeros((4, 4, 3), dtype=np.uint8)
        d[0, 0, 0] = i % 256
        frames.append(Frame(data=d, t=t_start + i / fps))
    return frames


class TestForwardFill:
    def test_exact_match(self):
        frames = _make_stream(5, fps=30, t_start=0.0)
        result = _forward_fill(frames, t=frames[2].t)
        assert result is frames[2].data

    def test_between_frames(self):
        frames = _make_stream(5, fps=30, t_start=0.0)
        # midpoint between frame 1 and frame 2
        t = (frames[1].t + frames[2].t) / 2
        result = _forward_fill(frames, t=t)
        assert result is frames[1].data

    def test_before_first_frame(self):
        frames = _make_stream(5, fps=30, t_start=1.0)
        result = _forward_fill(frames, t=0.5)
        assert result is None

    def test_after_last_frame(self):
        frames = _make_stream(5, fps=30, t_start=0.0)
        result = _forward_fill(frames, t=999.0)
        assert result is frames[-1].data


class TestComposeSlots:
    def test_golden_walkthrough(self):
        """Numerical walkthrough matching plan §5 Q9."""
        fps_cam = 30
        output_fps = 15
        n_frames = 300       # ~10s
        head = _tagged_stream(n_frames, fps=fps_cam, t_start=0.0, tag=0)
        side = _tagged_stream(n_frames, fps=fps_cam, t_start=0.150, tag=1)

        streams = {"head": head, "side": side}
        slots = list(compose_slots(streams, output_fps))

        t_start = max(head[0].t, side[0].t)   # 0.150
        t_end   = min(head[-1].t, side[-1].t) # head[-1].t = 299/30 = 9.9667

        expected_n_slots = int((t_end - t_start) * output_fps) + 1
        assert len(slots) == expected_n_slots

        # Slot 0: t_slot = 0.150
        t0, f0 = slots[0]
        assert abs(t0 - t_start) < 1e-9

        # head: latest frame with t <= 0.150 → frame index 4 (t=4/30=0.1333)
        assert f0["head"][0, 0, 0] == 4
        # side: latest frame with t <= 0.150 → frame index 0 (t=0.150, exact)
        assert f0["side"][0, 0, 0] == 0

        # Last slot: t_slot = t_start + (n_slots-1)/output_fps
        t_last, f_last = slots[-1]
        assert t_last <= t_end + 1e-9

        # All slots have correct keys
        for t_slot, sf in slots:
            assert set(sf.keys()) == {"head", "side"}

    def test_no_overlap_raises(self):
        head = _make_stream(10, fps=30, t_start=0.0)
        side = _make_stream(10, fps=30, t_start=100.0)
        with pytest.raises(ValueError, match="no temporal overlap"):
            list(compose_slots({"head": head, "side": side}, output_fps=15))

    def test_empty_stream_raises(self):
        head = _make_stream(10, fps=30, t_start=0.0)
        with pytest.raises(ValueError, match="empty"):
            list(compose_slots({"head": head, "side": []}, output_fps=15))

    def test_single_frame_each(self):
        # Exactly one overlapping frame each
        head = [Frame(np.zeros((4,4,3), dtype=np.uint8), t=1.0)]
        side = [Frame(np.zeros((4,4,3), dtype=np.uint8), t=1.0)]
        slots = list(compose_slots({"head": head, "side": side}, output_fps=15))
        assert len(slots) == 1

    def test_output_fps_determines_n_slots(self):
        head = _make_stream(30, fps=30, t_start=0.0)
        side = _make_stream(30, fps=30, t_start=0.0)
        slots_15 = list(compose_slots({"head": head, "side": side}, output_fps=15))
        slots_30 = list(compose_slots({"head": head, "side": side}, output_fps=30))
        # ~1s of overlap; 15fps → ~15 slots, 30fps → ~29 or 30 slots
        assert 13 <= len(slots_15) <= 17
        assert 27 <= len(slots_30) <= 32

    def test_no_black_frames_at_edges(self):
        """With trim semantics, all returned frames must be non-None (no black-frame injection)."""
        head = _tagged_stream(30, fps=30, t_start=0.0, tag=0)
        side = _tagged_stream(30, fps=30, t_start=0.1, tag=1)
        for _, slot_frames in compose_slots({"head": head, "side": side}, output_fps=15):
            assert slot_frames["head"] is not None
            assert slot_frames["side"] is not None


class TestConfig:
    """Smoke test that config loader finds the camera model files."""
    def test_load_valid_config(self, tmp_path):
        from camrec.config import load
        import yaml

        # Write minimal model configs
        cam_dir = tmp_path / "cameras"
        cam_dir.mkdir()
        (cam_dir / "fake_model.yaml").write_text(yaml.dump({
            "type": "fake", "class_path": "camrec.cameras.fake.FakeCamera"
        }))

        cfg = {
            "output_fps": 15,
            "record_mode": "separate",
            "inter_episode_gap_sec": 0.3,
            "preview": {"port": 8090},
            "ipc": {"port": 9001},
            "cameras": [
                {"name": "a", "model": "fake_model", "width": 64, "height": 64, "fps": 10},
                {"name": "b", "model": "fake_model", "width": 64, "height": 64, "fps": 10},
            ],
        }
        cfg_path = tmp_path / "test.yaml"
        cfg_path.write_text(yaml.dump(cfg))

        import camrec.config as cfg_mod
        import unittest.mock as mock
        with mock.patch.object(cfg_mod, "_CAMERA_CONFIGS_DIR", cam_dir):
            result = load(cfg_path)
        assert result["output_fps"] == 15
        assert len(result["cameras"]) == 2

    def test_mismatched_heights_raises(self, tmp_path):
        from camrec import config as cfg_mod
        import yaml, unittest.mock as mock

        cam_dir = tmp_path / "cameras"
        cam_dir.mkdir()
        (cam_dir / "fake_model.yaml").write_text(yaml.dump({
            "type": "fake", "class_path": "camrec.cameras.fake.FakeCamera"
        }))
        cfg = {
            "output_fps": 15, "record_mode": "separate",
            "inter_episode_gap_sec": 0.3,
            "preview": {"port": 8090}, "ipc": {"port": 9001},
            "cameras": [
                {"name": "a", "model": "fake_model", "width": 64, "height": 64, "fps": 10},
                {"name": "b", "model": "fake_model", "width": 64, "height": 48, "fps": 10},
            ],
        }
        cfg_path = tmp_path / "test.yaml"
        cfg_path.write_text(yaml.dump(cfg))
        with mock.patch.object(cfg_mod, "_CAMERA_CONFIGS_DIR", cam_dir):
            with pytest.raises(ValueError, match="height"):
                cfg_mod.load(cfg_path)
