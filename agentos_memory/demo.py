"""Read-only loopback demo and a self-contained HTML replay."""
from __future__ import annotations

from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

from . import scenes

UI = Path(__file__).parent / "ui"


def page(*, offline=False):
    payload = dict(scenes.metadata(), replays=dict(scenes.cases()) if offline else None)
    source = (UI / "index.html").read_text(encoding="utf-8")
    for filename in ("main.css", "main.js"):
        source = source.replace("<!-- " + filename + " -->", (UI / filename).read_text("utf-8"))
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return source.replace("<!-- data -->", data.replace("<", "\\u003c")).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, document, **kwargs):
        self.document = document
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):
        pass  # No query text, user data, or URL history on disk.

    def _valid_origin(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return self.headers.get("Host") == host and self.headers.get("Origin", "http://" + host) == "http://" + host

    def send_bytes(self, data, kind="text/plain", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._valid_origin():
            return self.send_bytes(b"Loopback only", code=403)
        if self.path == "/":
            return self.send_bytes(self.document, "text/html")
        self.send_bytes(b"", code=404)

    def do_POST(self):
        if not self._valid_origin():
            return self.send_bytes(b"Loopback only", code=403)
        if self.path != "/replay" or self.headers.get_content_type() != "application/json":
            return self.send_bytes(b"Expected JSON at /replay", code=400)
        try:
            size = int(self.headers["Content-Length"])
            if not 0 < size <= 8192:
                raise ValueError("Invalid size")
            query = scenes.make(json.loads(self.rfile.read(size)))
            result = scenes.replay(query)
        except (TypeError, ValueError, KeyError):
            return self.send_bytes(b"Invalid demo input", code=400)
        self.send_bytes(json.dumps(result, ensure_ascii=False, allow_nan=False).encode(), "application/json")


def server(port):
    return ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, document=page()))


def run(port=8765, *, launch=False):
    import webbrowser
    with server(port) as http:
        url = f"http://127.0.0.1:{http.server_port}/"
        print(url, flush=True)
        if launch:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
