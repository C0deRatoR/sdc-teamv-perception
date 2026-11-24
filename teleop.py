"""Browser control panel for driving and testing the car over the HC-05.

Run it with the system Python, because uv's Python is built without Bluetooth sockets:
    /usr/bin/python3 teleop.py
then open http://127.0.0.1:8765

The browser must keep refreshing the command while a control is held. If it stops (button released,
tab closed, laptop asleep), the server falls back to X, and if the link itself drops, the car's
own 500 ms failsafe stops it.
"""

import argparse
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HC05_MAC = "00:25:05:31:5C:21"
COMMANDS = "GSXLRBCV"  # C cruise control (P04), V vehicle following (P13)
LIGHT_MODES = "AOF"  # headlights: auto (LDR), on, off
RESEND_S = 0.1   # the car expects a command about every 100 ms
HOLD_S = 0.4     # a command the browser hasn't refreshed within this long turns into X
RETRY_S = 2.0
PAGE = Path(__file__).with_name("teleop.html")


class Link:
    """Keeps one RFCOMM connection to the HC-05 and resends the current command every 100 ms."""

    def __init__(self, mac: str) -> None:
        self.mac = mac
        self._lock = threading.Lock()
        self._command = "X"
        self._updated = 0.0
        self._horn = float("-inf")
        self.lights = "A"
        self.enabled = True
        self.state = "connecting"
        self.error = ""

    def set(self, command: str) -> None:
        with self._lock:
            self._command, self._updated = command, time.monotonic()

    def honk(self) -> None:
        with self._lock:
            self._horn = time.monotonic()

    def current(self) -> str:
        with self._lock:
            fresh = time.monotonic() - self._updated < HOLD_S
            return self._command if fresh else "X"

    def horn_on(self) -> bool:
        with self._lock:
            return time.monotonic() - self._horn < HOLD_S

    def payload(self) -> bytes:
        """Drive command, headlight mode, then H while the horn is held."""
        return (self.current() + self.lights + ("H" if self.horn_on() else "")).encode()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        while True:
            if not self.enabled:
                self.state = "disconnected"
                time.sleep(0.2)
                continue
            self.state = "connecting"
            sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
            sock.settimeout(10)
            try:
                sock.connect((self.mac, 1))
                self.state, self.error = "connected", ""
                # No X on the way out: dropping the link mid-drive is how the failsafe test works.
                while self.enabled:
                    sock.send(self.payload())
                    time.sleep(RESEND_S)
            except OSError as e:
                self.error = e.strerror or str(e)
                time.sleep(RETRY_S)
            finally:
                sock.close()


def make_handler(link: Link) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/status":
                body = {"state": link.state, "error": link.error, "command": link.current(),
                        "lights": link.lights, "horn": link.horn_on()}
                self._reply(200, json.dumps(body).encode(), "application/json")
            else:
                self._reply(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            length = min(int(self.headers.get("Content-Length") or 0), 16)
            body = self.rfile.read(length).decode(errors="replace").strip()
            if self.path == "/cmd" and len(body) == 1 and body in COMMANDS:
                link.set(body)
            elif self.path == "/horn":
                link.honk()
            elif self.path == "/lights" and len(body) == 1 and body in LIGHT_MODES:
                link.lights = body
            elif self.path == "/link" and body in ("on", "off"):
                link.enabled = body == "on"
                link.state = "connecting" if link.enabled else "disconnected"  # don't wait out a connect timeout
            else:
                self._reply(400, b"bad request", "text/plain")
                return
            self._reply(204, b"", "text/plain")

        def _reply(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass  # the page posts every 150 ms; per-request logs would bury real errors

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mac", default=HC05_MAC, help="HC-05 Bluetooth address")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not hasattr(socket, "AF_BLUETOOTH"):
        raise SystemExit("This Python has no Bluetooth sockets. Run it with /usr/bin/python3 teleop.py")

    link = Link(args.mac)
    link.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(link))
    print(f"Car control panel: http://127.0.0.1:{args.port}  (Ctrl+C to quit)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
