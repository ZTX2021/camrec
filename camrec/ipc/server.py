"""ZMQ REP server exposing 4 commands to RecorderClient.

Wire format (pickle):
  Request:  {"cmd": "START"|"STOP"|"STATUS"|"SHUTDOWN", "params": {...}}
  Response: {"ok": True, "result": ...} or {"ok": False, "error": "<msg>"}
"""

import pickle
import threading

import zmq

from camrec.recorder.session import Session


class IPCServer:
    def __init__(self, session: Session, port: int):
        self._session = session
        self._port = port
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.REP)
        self._sock.bind(f"tcp://*:{port}")
        self._thread: threading.Thread | None = None
        self._stop_evt = threading.Event()
        # Signals main process to initiate shutdown
        self.shutdown_requested = threading.Event()

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="ipc-rep", daemon=True)
        self._thread.start()
        print(f"[ipc] REP server listening on tcp://*:{self._port}")

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._sock.close()
        self._ctx.term()

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            try:
                if not self._sock.poll(timeout=200):    # ms
                    continue
                raw = self._sock.recv()
            except zmq.ZMQError:
                break

            try:
                req = pickle.loads(raw)
                result = self._dispatch(req)
                self._sock.send(pickle.dumps({"ok": True, "result": result}))
            except Exception as e:
                self._sock.send(pickle.dumps({"ok": False, "error": str(e)}))

    def _dispatch(self, req: dict):
        cmd = req.get("cmd")
        params = req.get("params", {})

        if cmd == "START":
            hint  = params.get("hint_idx")
            exact = params.get("exact_idx")
            idx = self._session.start(hint_idx=hint, exact_idx=exact)
            return {"episode_idx": idx}

        elif cmd == "CLAIM_IDX":
            idx = self._session.claim_idx()
            return {"episode_idx": idx}

        elif cmd == "STOP":
            self._session.stop()
            return {}

        elif cmd == "STATUS":
            return {"state": self._session.state.name}

        elif cmd == "SHUTDOWN":
            self.shutdown_requested.set()
            return {}

        elif cmd == "NEXT_IDX":
            return {"episode_idx": self._session.next_idx}

        elif cmd == "SNAPSHOT":
            episode_idx = params.get("episode_idx")
            viser_jpg   = params.get("viser_jpg", b"")
            self._session.save_snapshot(viser_jpg, episode_idx)
            return {}

        else:
            raise ValueError(f"Unknown command: {cmd!r}")
