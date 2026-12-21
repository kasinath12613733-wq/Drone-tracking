"""Tiny dependency-free web server: live 3D + top-down view and JSON API."""
from __future__ import annotations
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_STATIC = os.path.join(os.path.dirname(__file__), "static")


def start_server(state, host: str = "0.0.0.0", port: int = 8080):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/api/state"):
                body, ctype = json.dumps(state.snapshot()).encode(), "application/json"
            elif self.path in ("/", "/index.html"):
                with open(os.path.join(_STATIC, "viewer.html"), "rb") as f:
                    body, ctype = f.read(), "text/html; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    print(f"[drone3d] live viewer: http://localhost:{port}   (JSON: /api/state)")
    return srv
