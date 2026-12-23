"""Who is speaking according to the meeting app, sent by the browser extension while recording.

The extension posts a snapshot to this listener whenever the set of speakers changes, and
every few seconds in between. Each one becomes a line in `speaking.jsonl`, and a `meeting-app` event that
tells the window whether the call and its people are seen.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT = 47811  # also in extension/background.js
EXTENSION_ORIGIN = (
    "chrome-extension://nkfmdimpbfobhoijhmkeedlmnobdnipm"  # follows from "key" in manifest.json
)
MAX_BODY = 64 * 1024


def _names(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(n, str) for n in value):
        raise ValueError("expected a list of names")
    return value


def parse_snapshot(body: bytes, epoch: float) -> tuple[dict, dict]:
    """A `speaking.jsonl` row and the `meeting-app` event; `epoch` is the wall-clock time of 0 on the
    meeting timeline."""
    raw = json.loads(body)
    source, speaking = str(raw["source"]), _names(raw["speaking"])
    row = {"t": round(raw["at"] / 1000 - epoch, 3), "source": source, "speaking": speaking}
    event = {"event": "meeting-app", "app": str(raw["app"]), "source": source, "call": bool(raw["call"])}
    return row, {**event, "people": _names(raw["people"]), "speaking": speaking}


@contextmanager
def listen(path: Path, epoch: float, emit: Callable[[dict], None], port: int = PORT) -> Iterator[None]:
    """Append the extension's snapshots to `path` until the block ends."""
    lock = threading.Lock()
    named = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        timeout = 5

        def do_POST(self) -> None:
            if self.headers.get("Origin") != EXTENSION_ORIGIN:
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if length > MAX_BODY:
                    raise ValueError("snapshot too large")
                row, event = parse_snapshot(self.rfile.read(length), epoch)
            except (ValueError, KeyError, TypeError):
                self.send_error(400)
                return
            with lock:
                with path.open("a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                emit(event)
                if row["speaking"] and not named.is_set():
                    named.set()
                    emit({"event": "speaker-names", "app": event["app"]})
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_args) -> None:
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    except OSError as exc:  # speaker names must never stop the recording
        emit(
            {
                "event": "warning",
                "kind": "speaker-names-off",
                "message": f"No speaker names, port {port} is not available: {exc.strerror}",
            }
        )
        yield
        return
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield
    finally:
        server.shutdown()
        server.server_close()
