#!/usr/bin/env python3
"""Lightweight Gigabit-LAN dataset receiver for W2 Brain -> local PC (.18) /home/user/datasets."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from urllib.parse import unquote, urlparse

BASE_DIR = Path("/home/user/datasets").resolve()


class DatasetReceiverHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"ok": True, "root": str(BASE_DIR)})
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_PUT(self):
        parsed = urlparse(self.path)
        parts = [unquote(p) for p in parsed.path.strip("/").split("/") if p]
        if len(parts) != 3 or parts[0] != "datasets":
            self._send_json(400, {"ok": False, "error": "expected /datasets/<session>/<filename>"})
            return
        _, session, filename = parts
        if any(x in ("..", "") or "/" in x or "\\" in x for x in (session, filename)):
            self._send_json(400, {"ok": False, "error": "invalid path component"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "invalid Content-Length"})
            return

        dest_dir = (BASE_DIR / session).resolve()
        if dest_dir.parent != BASE_DIR:
            self._send_json(400, {"ok": False, "error": "path escape rejected"})
            return
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename
        tmp_path = dest_dir / f".{filename}.uploading"

        written = 0
        try:
            with open(tmp_path, "wb") as f:
                remaining = length
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 1024 * 1024))
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
                    remaining -= len(chunk)
            if written != length:
                tmp_path.unlink(missing_ok=True)
                self._send_json(400, {"ok": False, "error": f"short read {written}/{length}"})
                return
            os.replace(tmp_path, dest_path)
            print(f"[receiver] Saved {dest_path} ({written} bytes)", flush=True)
            self._send_json(200, {"ok": True, "path": str(dest_path), "bytes": written})
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            self._send_json(500, {"ok": False, "error": str(exc)})

    def log_message(self, fmt, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="192.168.2.100")
    parser.add_argument("--port", type=int, default=8093)
    args = parser.parse_args()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), DatasetReceiverHandler)
    print(f"[receiver] Listening on http://{args.host}:{args.port} -> {BASE_DIR}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
