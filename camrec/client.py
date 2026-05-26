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
        self._host = host
        self._port = port
        self._ctx = zmq.Context()
        self._sock = self._open_socket()

    def _open_socket(self) -> "zmq.Socket":
        sock = self._ctx.socket(zmq.REQ)
        sock.setsockopt(zmq.SNDTIMEO, self._SEND_TIMEOUT_MS)
        sock.setsockopt(zmq.RCVTIMEO, self._RECV_TIMEOUT_MS)
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{self._host}:{self._port}")
        return sock

    def _reset_socket(self) -> None:
        """Recreate the REQ socket. Needed when a recv timeout leaves it in EFSM
        state (no further send accepted) or the server was restarted."""
        try:
            self._sock.close(linger=0)
        except Exception:
            pass
        self._sock = self._open_socket()

    @classmethod
    def from_env(cls) -> "RecorderClient | _NoOpClient":
        port_str = os.environ.get("CAMREC_IPC_PORT", "")
        if not port_str:
            return _NoOpClient()
        host = os.environ.get("CAMREC_IPC_HOST", "localhost")
        return cls(host, int(port_str))

    def start(self, task: str = "", hint_idx: int | None = None, exact_idx: int | None = None) -> int:
        resp = self._send("START", {"hint_idx": hint_idx, "task": task, "exact_idx": exact_idx})
        return resp.get("episode_idx", -1)

    def claim_idx(self) -> int:
        """Advance camrec's episode counter by one (for snapshots without a recording)."""
        resp = self._send("CLAIM_IDX")
        return resp.get("episode_idx", -1)

    def stop(self) -> None:
        self._send("STOP")

    def shutdown(self) -> None:
        try:
            self._send("SHUTDOWN")
        except Exception:
            pass

    def next_idx(self) -> int:
        """Return the episode index the next start() will allocate (does not increment counter)."""
        resp = self._send("NEXT_IDX")
        return resp.get("episode_idx", -1)

    def snapshot(self, viser_jpg: bytes, episode_idx: int) -> None:
        """Send viser screenshot bytes + episode_idx; camrec assembles and saves the snapshot."""
        self._send("SNAPSHOT", {"episode_idx": episode_idx, "viser_jpg": viser_jpg})

    def status(self) -> str:
        resp = self._send("STATUS")
        return resp.get("state", "UNKNOWN")

    def _send(self, cmd: str, params: dict | None = None) -> dict:
        """Send a request, retrying once with a fresh socket if the first attempt
        fails. Survives the common case where the server was restarted between
        calls (REQ socket left in EFSM state by a prior recv timeout, or stale
        connection state from before the restart)."""
        req = {"cmd": cmd, "params": params or {}}
        last_err: Exception | None = None
        for attempt in (1, 2):
            try:
                self._sock.send(pickle.dumps(req))
                raw = self._sock.recv()
                resp = pickle.loads(raw)
                if not resp.get("ok"):
                    print(f"[camrec_client] server error on {cmd}: {resp.get('error')}")
                return resp.get("result") or {}
            except zmq.ZMQError as e:
                last_err = e
                print(f"[camrec_client] ZMQ error on {cmd} (attempt {attempt}/2): {e}")
                self._reset_socket()
        print(f"[camrec_client] {cmd} failed after retry: {last_err}")
        return {}


class _NoOpClient:
    """Returned by from_env() when CAMREC_IPC_PORT is unset. All calls are no-ops."""

    def start(self, task: str = "", hint_idx: int | None = None, exact_idx: int | None = None) -> int:
        return -1

    def claim_idx(self) -> int:
        return -1

    def stop(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def next_idx(self) -> int:
        print("[camrec_client] WARNING: next_idx() called but CAMREC_IPC_PORT is not set — snapshot will not be saved")
        return -1

    def snapshot(self, viser_jpg: bytes, episode_idx: int) -> None:
        pass

    def status(self) -> str:
        return "DISABLED"
