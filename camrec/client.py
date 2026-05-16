"""RecorderClient — thin ZMQ REQ client for the camrec IPC server.

Only depends on pyzmq. Zero imports from the rest of camrec so this file
can be vendored into other projects (e.g. CAP's controller.py) without
pulling in pyrealsense2, imageio, flask, etc.

Usage (CAP side):
    export CAMREC_IPC_HOST=localhost CAMREC_IPC_PORT=9001
    from camrec.client import RecorderClient
    recorder = RecorderClient.from_env()
    recorder.start(task="pick", hint_idx=run_n + 1)
    recorder.stop()
    recorder.shutdown()
"""
from __future__ import annotations

import os
import pickle

import zmq


class RecorderClient:
    _SEND_TIMEOUT_MS = 1000
    _RECV_TIMEOUT_MS = 5000

    def __init__(self, host: str, port: int):
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REQ)
        self._sock.setsockopt(zmq.SNDTIMEO, self._SEND_TIMEOUT_MS)
        self._sock.setsockopt(zmq.RCVTIMEO, self._RECV_TIMEOUT_MS)
        self._sock.connect(f"tcp://{host}:{port}")

    @classmethod
    def from_env(cls) -> "RecorderClient | _NoOpClient":
        port_str = os.environ.get("CAMREC_IPC_PORT", "")
        if not port_str:
            return _NoOpClient()
        host = os.environ.get("CAMREC_IPC_HOST", "localhost")
        return cls(host, int(port_str))

    def start(self, task: str = "", hint_idx: int | None = None) -> int:
        resp = self._send("START", {"hint_idx": hint_idx, "task": task})
        return resp.get("episode_idx", -1)

    def stop(self) -> None:
        self._send("STOP")

    def shutdown(self) -> None:
        try:
            self._send("SHUTDOWN")
        except Exception:
            pass

    def status(self) -> str:
        resp = self._send("STATUS")
        return resp.get("state", "UNKNOWN")

    def _send(self, cmd: str, params: dict | None = None) -> dict:
        req = {"cmd": cmd, "params": params or {}}
        try:
            self._sock.send(pickle.dumps(req))
            raw = self._sock.recv()
        except zmq.ZMQError as e:
            print(f"[camrec_client] ZMQ error on {cmd}: {e}")
            return {}
        resp = pickle.loads(raw)
        if not resp.get("ok"):
            print(f"[camrec_client] server error on {cmd}: {resp.get('error')}")
        return resp.get("result") or {}


class _NoOpClient:
    """Returned by from_env() when CAMREC_IPC_PORT is unset. All calls are no-ops."""

    def start(self, task: str = "", hint_idx: int | None = None) -> int:
        return -1

    def stop(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def status(self) -> str:
        return "DISABLED"
