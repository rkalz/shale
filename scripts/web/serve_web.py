#!/usr/bin/env python3
"""Serve Shale's Web UI over both HTTP (:8137) and HTTPS (:8443) for LAN & iPhone/iPad WebGPU.

Browsers only expose `navigator.gpu` (WebGPU) inside a Secure Context (`https://` or `http://localhost`).
Opening `http://<LAN-IP>:8137` on an iPhone or another LAN device hides WebGPU; opening
`https://<LAN-IP>:8443/src/ui/web/index.html` provides a Secure Context so WebGPU works on iOS Safari & mobile Chrome.

Supports RFC 7233 `Range: bytes=start-end` (`206 Partial Content`) so large 1.7B–3.2B+ `.sil` models (>2 GiB)
stream layer-by-layer into WebGPU / WASM without allocating a multi-GB ArrayBuffer in JS.
"""
from __future__ import annotations

import argparse
import functools
import http.server
import os
import re
import socket
import ssl
import subprocess
import sys
import threading

MIME_OVERRIDES = {
    ".wasm": "application/wasm",
    ".wgsl": "text/plain; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".sil": "application/octet-stream",
    ".silbpe": "application/octet-stream",
}

RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def ensure_self_signed_cert(cert_dir: str, lan_ip: str) -> tuple[str, str]:
    os.makedirs(cert_dir, exist_ok=True)
    cert_path = os.path.join(cert_dir, "shale_lan_cert.pem")
    key_path = os.path.join(cert_dir, "shale_lan_key.pem")
    ip_tag_path = os.path.join(cert_dir, "lan_ip.txt")
    prev_ip = open(ip_tag_path, "r", encoding="utf-8").read().strip() if os.path.isfile(ip_tag_path) else ""
    if os.path.isfile(cert_path) and os.path.isfile(key_path) and prev_ip == lan_ip:
        return cert_path, key_path

    san = f"DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
    cmd = [
        "openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-keyout", key_path, "-out", cert_path, "-days", "365",
        "-subj", f"/CN={lan_ip}/O=Shale Local WebGPU",
        "-addext", f"subjectAltName={san}",
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(ip_tag_path, "w", encoding="utf-8") as f:
        f.write(lan_ip)
    return cert_path, key_path


class QuietThreadingHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ssl.SSLEOFError, ssl.SSLError)):
            return
        super().handle_error(request, client_address)


class ShaleRequestHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, **MIME_OVERRIDES}

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        path_only = self.path.split("?", 1)[0]
        if path_only.endswith((".html", ".js", ".wgsl", ".wasm")) or path_only.endswith("/manifest.json"):
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path.split("?", 1)[0] == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return
        range_hdr = self.headers.get("Range")
        if range_hdr:
            m = RANGE_RE.match(range_hdr.strip())
            local_path = self.translate_path(self.path)
            if m and os.path.isfile(local_path):
                size = os.path.getsize(local_path)
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else (size - 1)
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                end = min(end, size - 1)
                length = end - start + 1
                try:
                    self.send_response(206)
                    self.send_header("Content-Type", self.guess_type(local_path))
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    with open(local_path, "rb") as f:
                        f.seek(start)
                        rem = length
                        while rem > 0:
                            buf = f.read(min(262144, rem))
                            if not buf:
                                break
                            self.wfile.write(buf)
                            rem -= len(buf)
                except (BrokenPipeError, ConnectionResetError, ssl.SSLEOFError):
                    pass
                return
        try:
            super().do_GET()
        except (BrokenPipeError, ConnectionResetError, ssl.SSLEOFError):
            pass

    def log_message(self, fmt: str, *args) -> None:
        try:
            sys.stderr.write(f"[web] {self.address_string()} - {fmt % args}\n")
            sys.stderr.flush()
        except BrokenPipeError:
            pass


def main() -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    ap = argparse.ArgumentParser(description="Serve Shale Web UI over HTTP + HTTPS (LAN / iPhone WebGPU ready)")
    ap.add_argument("--http-port", type=int, default=8137, help="HTTP port (default: 8137, 0 to disable)")
    ap.add_argument("--https-port", type=int, default=8443, help="HTTPS port for LAN/mobile WebGPU (default: 8443, 0 to disable)")
    ap.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    ap.add_argument("--dir", default=root, help="Repository root directory")
    args = ap.parse_args()

    lan_ip = detect_lan_ip()
    handler = functools.partial(ShaleRequestHandler, directory=os.path.abspath(args.dir))
    servers: list[QuietThreadingHTTPServer] = []

    if args.http_port > 0:
        http_srv = QuietThreadingHTTPServer((args.host, args.http_port), handler)
        servers.append(http_srv)
        print(f"  Desktop HTTP  : http://localhost:{args.http_port}/src/ui/web/index.html", flush=True)

    if args.https_port > 0:
        try:
            cert_dir = os.path.join(os.path.abspath(args.dir), "build", "web", "tls")
            cert_path, key_path = ensure_self_signed_cert(cert_dir, lan_ip)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
            https_srv = QuietThreadingHTTPServer((args.host, args.https_port), handler)
            https_srv.socket = ctx.wrap_socket(https_srv.socket, server_side=True)
            servers.append(https_srv)
            print(f"  Desktop HTTPS : https://localhost:{args.https_port}/src/ui/web/index.html", flush=True)
            print(f"  iPhone / LAN  : https://{lan_ip}:{args.https_port}/src/ui/web/index.html  (WebGPU Secure Context)", flush=True)
            print("                  (On first iPhone Safari visit: tap 'Show Details' -> 'visit this website')", flush=True)
        except Exception as exc:
            print(f"  [WARN] Could not start HTTPS server ({exc}); serving HTTP only.", file=sys.stderr, flush=True)

    if not servers:
        print("No HTTP or HTTPS port enabled.", file=sys.stderr)
        return 1

    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
