"""Two-level YAML config loader.

Loads bimanual_cam.yaml (instance level), merges per-camera model configs
(model level) from configs/cameras/<model>.yaml, and validates the result.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_CONFIGS_DIR = Path(__file__).parent.parent / "configs"
_CAMERA_CONFIGS_DIR = _CONFIGS_DIR / "cameras"

_REQUIRED_CAMERA_FIELDS = {"name", "model", "width", "height", "fps"}
_REQUIRED_TOP_FIELDS = {"output_fps", "record_mode", "cameras", "ipc", "preview"}
_VALID_RECORD_MODES = {"separate", "continuous"}


def load(config_path: str | Path) -> dict:
    """Load and validate a camrec config file.

    Returns a merged config dict where each camera entry contains both
    its instance-level overrides and the model-level defaults.
    Raises ValueError with the offending field name on any validation failure.
    """
    config_path = Path(config_path)
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    _validate_top(cfg)

    resolved_cameras = []
    camera_heights = set()
    for cam in cfg["cameras"]:
        _validate_camera_instance(cam)
        model_cfg = _load_model_config(cam["model"])
        merged = {**model_cfg, **cam}   # instance overrides model
        camera_heights.add(merged["height"])
        resolved_cameras.append(merged)

    if len(camera_heights) > 1:
        raise ValueError(
            f"All cameras must have the same height for hstack, got: {sorted(camera_heights)}. "
            "Set matching 'height' values in bimanual_cam.yaml."
        )

    cfg["cameras"] = resolved_cameras
    return cfg


def _load_model_config(model_name: str) -> dict:
    path = _CAMERA_CONFIGS_DIR / f"{model_name}.yaml"
    if not path.exists():
        raise ValueError(f"No model config found for '{model_name}' at {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def _validate_top(cfg: dict) -> None:
    for field in _REQUIRED_TOP_FIELDS:
        if field not in cfg:
            raise ValueError(f"Missing required top-level config field: '{field}'")

    mode = cfg.get("record_mode")
    if mode not in _VALID_RECORD_MODES:
        raise ValueError(
            f"Invalid record_mode '{mode}'. Must be one of: {_VALID_RECORD_MODES}"
        )

    if not isinstance(cfg.get("cameras"), list) or len(cfg["cameras"]) == 0:
        raise ValueError("'cameras' must be a non-empty list")

    names = [c.get("name") for c in cfg["cameras"]]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate camera names: {names}")


def _validate_camera_instance(cam: dict) -> None:
    for field in _REQUIRED_CAMERA_FIELDS:
        if field not in cam:
            raise ValueError(
                f"Camera entry missing required field '{field}': {cam.get('name', '<unnamed>')}"
            )
