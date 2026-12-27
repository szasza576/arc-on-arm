"""A tiny web server for the page of a use case: the page itself, its status and its buttons. No authentication."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class WebServer:
    """GET / is the page, GET /api/status is status(), POST /api/<name> is actions[name](body)."""

    def __init__(self, port: int, page: str, status, actions: dict):
        self.port, self.page, self.status, self.actions = port, page, status, actions
        self.server = None

    def start(self) -> None:
        web = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    self._send(200, web.page.encode(), "text/html; charset=utf-8")
                elif self.path == "/api/status":
                    self._json(200, web.status())
                else:
                    self._json(404, {"error": "not found"})

            def do_POST(self):
                action = web.actions.get(self.path.removeprefix("/api/")) if self.path.startswith("/api/") else None
                if action is None:
                    self._json(404, {"error": "not found"})
                    return
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("the body has to be a JSON object")
                    self._json(200, action(body))
                except ValueError as error:  # invalid JSON is a ValueError too
                    self._json(400, {"error": str(error)})
                except RuntimeError as error:
                    self._json(409, {"error": str(error)})

            def _json(self, code, data):
                self._send(code, json.dumps(data).encode(), "application/json")

            def _send(self, code, body, content_type):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass  # the page asks for the status every second

        self.server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self.port = self.server.server_port  # the real one if it was 0
        threading.Thread(target=self.server.serve_forever, name="web", daemon=True).start()

    def close(self) -> None:
        if self.server:
            self.server.shutdown()
            self.server.server_close()
            self.server = None
