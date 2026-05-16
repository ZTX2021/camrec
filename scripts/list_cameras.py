#!/usr/bin/env python3
"""Enumerate connected cameras and print config-ready identifiers.

Usage:
    python scripts/list_cameras.py

Output:
    RealSense devices (serial numbers)
    UVC webcams (/dev/v4l/by-id/ paths)
"""

import os
import subprocess
from pathlib import Path


def list_realsense():
    print("=== Intel RealSense ===")
    try:
        import pyrealsense2 as rs
        ctx = rs.context()
        devices = ctx.devices
        if len(devices) == 0:
            print("  (none found)")
        for dev in devices:
            name   = dev.get_info(rs.camera_info.name)
            serial = dev.get_info(rs.camera_info.serial_number)
            fw     = dev.get_info(rs.camera_info.firmware_version)
            print(f"  {name}")
            print(f"    serial: {serial!r}   ← use this in bimanual_cam.yaml")
            print(f"    firmware: {fw}")
    except ImportError:
        print("  pyrealsense2 not installed")
    except Exception as e:
        print(f"  error: {e}")
    print()


def list_webcams():
    print("=== UVC Webcams (/dev/v4l/by-id/) ===")
    by_id = Path("/dev/v4l/by-id")
    if not by_id.exists():
        print("  /dev/v4l/by-id not found (v4l2 not available?)")
        return

    entries = sorted(by_id.iterdir())
    # Filter to -video-index0 (main stream, not metadata)
    main_entries = [e for e in entries if "index0" in e.name]
    if not main_entries:
        print("  (none found)")

    for entry in main_entries:
        resolved = entry.resolve()
        # Get device name via v4l2-ctl
        name = _v4l2_name(str(resolved))
        print(f"  {name}")
        print(f"    usb_path: {str(entry)!r}   ← use this in bimanual_cam.yaml")
        print(f"    resolves to: {resolved}")
        # Supported formats
        _print_formats(str(resolved))
    print()


def _v4l2_name(device: str) -> str:
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", f"--device={device}", "--info"],
            stderr=subprocess.DEVNULL, text=True
        )
        for line in out.splitlines():
            if "Card type" in line:
                return line.split(":", 1)[-1].strip()
    except Exception:
        pass
    return device


def _print_formats(device: str) -> None:
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", f"--device={device}", "--list-formats-ext"],
            stderr=subprocess.DEVNULL, text=True
        )
        # Print condensed: resolutions + fps
        lines = [l for l in out.splitlines() if
                 "Size:" in l or "Interval:" in l or "Pixel" in l]
        for l in lines[:20]:
            print(f"      {l.strip()}")
    except Exception:
        pass


if __name__ == "__main__":
    list_realsense()
    list_webcams()
