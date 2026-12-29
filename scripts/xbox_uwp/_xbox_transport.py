"""WDP HTTPS and LAN HTTP transport helpers for xbox_deploy.py."""

import base64
import http.client
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request


def make_ssl_ctx() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def wdp_headers(user: str, password: str) -> dict:
    if not user and not password:
        return {}
    tok = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def wdp_get_csrf(ip: str, port: int, user: str, password: str) -> str:
    url = f"https://{ip}:{port}/api/os/info"
    req = urllib.request.Request(url, headers=wdp_headers(user, password), method="GET")
    with urllib.request.urlopen(req, context=make_ssl_ctx(), timeout=30) as resp:
        for hdr in resp.headers.get_all("Set-Cookie", []):
            for part in hdr.split(";"):
                part = part.strip()
                if part.startswith("CSRF-Token="):
                    return part.split("=", 1)[1]
    return ""


def wdp_request(ip: str, port: int, method: str, path: str, user: str, password: str,
                data: bytes = None, ctype: str = None):
    url = f"https://{ip}:{port}{path}"
    hdrs = wdp_headers(user, password)
    if method.upper() in ("POST", "PUT", "DELETE"):
        csrf = wdp_get_csrf(ip, port, user, password)
        if csrf:
            hdrs["X-CSRF-Token"] = csrf
            hdrs["Cookie"] = f"CSRF-Token={csrf}"
    if ctype:
        hdrs["Content-Type"] = ctype
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, context=make_ssl_ctx(), timeout=60) as resp:
        return resp.status, resp.read()


def lan_request_ex(ip: str, port: int, method: str, path: str, body: bytes = None, timeout: int = 60):
    conn = http.client.HTTPConnection(ip, port, timeout=timeout)
    conn.request(method, path, body=body)
    resp = conn.getresponse()
    data = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}: {data.decode('utf-8', 'replace')}")
    return data, hdrs


def lan_request(ip: str, port: int, method: str, path: str, body: bytes = None, timeout: int = 60) -> bytes:
    data, _ = lan_request_ex(ip, port, method, path, body=body, timeout=timeout)
    return data


def stream_upload_file(ip: str, port: int, path: str, timeout: int = 300):
    fname = os.path.basename(path)
    sz = os.path.getsize(path)
    t0 = time.monotonic()
    conn = http.client.HTTPConnection(ip, port, timeout=timeout)
    try:
        conn.putrequest("POST", f"/upload?name={urllib.parse.quote(fname)}")
        conn.putheader("Content-Length", str(sz))
        conn.putheader("Content-Type", "application/octet-stream")
        conn.endheaders()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                conn.send(chunk)
        resp = conn.getresponse()
        data = resp.read()
        if resp.status >= 400:
            raise RuntimeError(f"HTTP {resp.status}: {data.decode('utf-8', 'replace')}")
        el = max(time.monotonic() - t0, 1e-6)
        return fname, sz, el, data.decode("utf-8", "replace")
    finally:
        conn.close()


def stream_logs(ip: str, port: int, follow: bool = True, stop_when_idle: bool = False) -> int:
    seq = None
    consec_err = 0
    try:
        while True:
            try:
                q = "/logs" if seq is None else f"/logs?since={seq}"
                data, hdrs = lan_request_ex(ip, port, "GET", q, timeout=5)
                consec_err = 0
                txt = data.decode("utf-8", "replace")
                if txt:
                    sys.stdout.write(txt)
                    if not txt.endswith("\n"):
                        sys.stdout.write("\n")
                    sys.stdout.flush()
                nxt = hdrs.get("x-log-next")
                if nxt is not None:
                    nval = int(nxt)
                    seq = 0 if (seq is not None and nval < seq) else nval
                elif seq is None:
                    seq = 0
                if not follow:
                    return 0
                if stop_when_idle:
                    st = json.loads(lan_request(ip, port, "GET", "/status", timeout=5).decode("utf-8"))
                    if not st.get("busy"):
                        data2, _ = lan_request_ex(ip, port, "GET", f"/logs?since={seq}", timeout=5)
                        txt2 = data2.decode("utf-8", "replace")
                        if txt2:
                            sys.stdout.write(txt2)
                            if not txt2.endswith("\n"):
                                sys.stdout.write("\n")
                            sys.stdout.flush()
                        return 0
            except Exception as exc:
                if not follow:
                    raise
                consec_err += 1
                sys.stderr.write(f"[STREAM] waiting for Xbox ({exc})...\n")
                sys.stderr.flush()
                if stop_when_idle and consec_err >= 6:
                    sys.stderr.write("[STREAM] Lost connection to Xbox after 6 retries; aborting.\n")
                    sys.stderr.flush()
                    return 1
            time.sleep(0.25)
    except KeyboardInterrupt:
        return 0


def fnv1a_64_file(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"
