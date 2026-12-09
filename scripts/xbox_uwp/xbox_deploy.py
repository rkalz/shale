#!/usr/bin/env python3
"""Mac CLI to deploy Shale MSIX to Xbox Device Portal and control Shale's LAN server."""

import argparse
import base64
import http.client
import json
import os
import ssl
import sys
import time
import urllib.error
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


def wdp_request(ip: str, port: int, method: str, path: str, user: str, password: str, data: bytes = None, ctype: str = None):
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


def cmd_deploy(args) -> int:
    msix = os.path.abspath(args.msix)
    if not os.path.exists(msix):
        print(f"[ERROR] MSIX not found: {msix}", file=sys.stderr)
        return 1
    fname = os.path.basename(msix)
    with open(msix, "rb") as f:
        payload = f.read()

    # Stop any running instance (without uninstalling) so in-place upgrades preserve LocalState
    try:
        _, praw = wdp_request(args.ip, args.wdp_port, "GET", "/api/app/packagemanager/packages", args.user, args.password)
        pkgs = json.loads(praw.decode("utf-8", "replace")).get("InstalledPackages", [])
        for p in pkgs:
            pfn = p.get("PackageFullName", "")
            if "Rkalz.ShaleXbox" in pfn:
                b64_pfn = base64.b64encode(pfn.encode("utf-8")).decode("ascii")
                try:
                    wdp_request(args.ip, args.wdp_port, "DELETE", f"/api/taskmanager/app?package={urllib.parse.quote(b64_pfn)}", args.user, args.password)
                    print(f"[WDP] Stopped running {pfn} for in-place upgrade.")
                    time.sleep(1.5)
                except Exception:
                    pass
                break
    except Exception:
        pass

    boundary = "----ShaleMsixBoundary7f9a"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{fname}"; filename="{fname}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + payload + f"\r\n--{boundary}--\r\n".encode("utf-8")

    q = urllib.parse.quote(fname)
    print(f"[WDP] Uploading {fname} ({len(payload)} bytes) to https://{args.ip}:{args.wdp_port} ...")
    st, _ = wdp_request(
        args.ip, args.wdp_port, "POST",
        f"/api/app/packagemanager/package?package={q}",
        args.user, args.password, data=body,
        ctype=f"multipart/form-data; boundary={boundary}",
    )
    print(f"[WDP] Upload status: HTTP {st}. Polling install state...")
    saw_empty_after_wait = False
    for poll_idx in range(60):
        time.sleep(1.5)
        try:
            st_code, raw = wdp_request(args.ip, args.wdp_port, "GET", "/api/app/packagemanager/state", args.user, args.password)
            if st_code == 204 or not raw.strip():
                if poll_idx >= 1 or saw_empty_after_wait:
                    _, praw = wdp_request(args.ip, args.wdp_port, "GET", "/api/app/packagemanager/packages", args.user, args.password)
                    pkgs = json.loads(praw.decode("utf-8", "replace")).get("InstalledPackages", [])
                    if any("ShaleXbox" in p.get("PackageFamilyName", "") for p in pkgs):
                        print("[WDP] Install complete.")
                        return 0
                saw_empty_after_wait = True
                continue
            info = json.loads(raw.decode("utf-8", "replace"))
            if not info.get("IsInstalling", False):
                code = info.get("Code", 0)
                print(f"[WDP] Install finished: {info}")
                return 0 if code == 0 else 1
        except urllib.error.HTTPError as e:
            if e.code == 204:
                continue
            print(f"[WDP] Poll error: {e}", file=sys.stderr)
    return 0


def cmd_launch(args) -> int:
    _, raw = wdp_request(args.ip, args.wdp_port, "GET", "/api/app/packagemanager/packages", args.user, args.password)
    pkgs = json.loads(raw.decode("utf-8", "replace")).get("InstalledPackages", [])
    target = None
    for p in pkgs:
        if "ShaleXbox" in p.get("PackageFamilyName", "") or "ShaleXbox" in p.get("PackageRelativeId", ""):
            target = p.get("PackageRelativeId")
            break
    if not target:
        print("[WDP] Rkalz.ShaleXbox not found in InstalledPackages.", file=sys.stderr)
        return 1
    appid = base64.b64encode(target.encode("utf-8")).decode("ascii")
    try:
        wdp_request(args.ip, args.wdp_port, "POST", f"/api/taskmanager/app?appid={urllib.parse.quote(appid)}", args.user, args.password)
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "replace")
        print(f"[WDP] Launch failed (HTTP {e.code}): {err_body}", file=sys.stderr)
        return 1
    print(f"[WDP] Launched {target}")
    if getattr(args, "view", None):
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                lan_request(args.ip, args.port, "GET", "/status")
                res = lan_request(args.ip, args.port, "POST", "/view", body=json.dumps({"view": args.view}).encode("utf-8"))
                print(f"[LAN] Set launch view -> {res.decode('utf-8', 'replace')}")
                break
            except Exception:
                time.sleep(0.5)
        else:
            print(f"[WARN] Could not reach LAN server to set view={args.view}", file=sys.stderr)
    return 0


def cmd_force_game_mode(args) -> int:
    body = json.dumps({"Value": "true"}).encode("utf-8")
    st, resp = wdp_request(
        args.ip, args.wdp_port, "PUT",
        "/ext/settings/DefaultUWPContentTypeToGame",
        args.user, args.password, data=body, ctype="application/json",
    )
    print(f"[WDP] DefaultUWPContentTypeToGame -> HTTP {st}: {resp.decode('utf-8', 'replace')}")
    return 0


def cmd_reboot(args) -> int:
    st, resp = wdp_request(args.ip, args.wdp_port, "POST", "/api/control/restart", args.user, args.password)
    print(f"[WDP] Reboot triggered -> HTTP {st}: {resp.decode('utf-8', 'replace')}")
    return 0


def lan_request(ip: str, port: int, method: str, path: str, body: bytes = None) -> bytes:
    conn = http.client.HTTPConnection(ip, port, timeout=60)
    conn.request(method, path, body=body)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    if resp.status >= 400:
        raise RuntimeError(f"HTTP {resp.status}: {data.decode('utf-8', 'replace')}")
    return data


def cmd_upload(args) -> int:
    path = os.path.abspath(args.file)
    fname = os.path.basename(path)
    with open(path, "rb") as f:
        data = f.read()
    print(f"[LAN] Uploading {fname} ({len(data)} bytes) to http://{args.ip}:{args.port} ...")
    res = lan_request(args.ip, args.port, "POST", f"/upload?name={urllib.parse.quote(fname)}", body=data)
    print(res.decode("utf-8", "replace"))
    return 0


def cmd_run(args, cmd_name: str) -> int:
    payload = {"cmd": cmd_name}
    for attr in ("model", "bpe", "corpus", "prompt", "backend", "threads", "tokens"):
        val = getattr(args, attr, None)
        if val is not None:
            payload[attr] = val
    res = lan_request(args.ip, args.port, "POST", "/run", body=json.dumps(payload).encode("utf-8"))
    print(res.decode("utf-8", "replace"))
    if getattr(args, "follow", False):
        time.sleep(0.5)
        while True:
            st = json.loads(lan_request(args.ip, args.port, "GET", "/status").decode("utf-8"))
            if not st.get("busy"):
                break
            time.sleep(1.0)
        print(lan_request(args.ip, args.port, "GET", "/logs").decode("utf-8", "replace"))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Shale Xbox One S deploy & LAN control CLI")
    sub = ap.add_subparsers(dest="subcmd", required=True)

    def add_wdp_args(p):
        p.add_argument("--ip", required=True, help="Xbox One S IP address")
        p.add_argument("--wdp-port", type=int, default=11443)
        p.add_argument("--user", default="", help="Device Portal username")
        p.add_argument("--password", default="", help="Device Portal password")

    def add_lan_args(p):
        p.add_argument("--ip", required=True, help="Xbox One S IP address")
        p.add_argument("--port", type=int, default=8080)

    p_dep = sub.add_parser("deploy", help="Upload and install MSIX via Device Portal")
    add_wdp_args(p_dep)
    p_dep.add_argument("--msix", default="build/xbox/shale_xbox.msix")

    p_lch = sub.add_parser("launch", help="Launch Shale on Xbox via Device Portal")
    add_wdp_args(p_lch)
    p_lch.add_argument("--port", type=int, default=8080, help="Shale LAN HTTP port")
    p_lch.add_argument("--view", default=None, help="Initial UI view (e.g. performance, dashboard, chat, train, logs)")

    p_vw = sub.add_parser("view", help="Switch active TV UI view via Shale LAN /view")
    add_lan_args(p_vw)
    p_vw.add_argument("view_name", help="View name (dashboard, performance, perf-cpu, perf-gpu, chat, train, logs)")

    p_fgm = sub.add_parser("force-game-mode", help="Set DefaultUWPContentTypeToGame=true on Xbox")
    add_wdp_args(p_fgm)

    p_reb = sub.add_parser("reboot", help="Reboot Xbox via Device Portal")
    add_wdp_args(p_reb)

    p_st = sub.add_parser("status", help="Query Shale LAN /status")
    add_lan_args(p_st)

    p_lg = sub.add_parser("logs", help="Fetch Shale LAN /logs")
    add_lan_args(p_lg)

    p_md = sub.add_parser("models", help="List models/bpes on Xbox")
    add_lan_args(p_md)

    p_up = sub.add_parser("upload", help="Upload .sil / .silbpe / .txt to Xbox LocalFolder")
    add_lan_args(p_up)
    p_up.add_argument("file")

    for cname in ("self-test", "bench-shapes", "bench", "verify", "generate", "stop"):
        pc = sub.add_parser(cname, help=f"Trigger '{cname}' on Xbox")
        add_lan_args(pc)
        pc.add_argument("--model", default=None)
        pc.add_argument("--bpe", default=None)
        pc.add_argument("--corpus", default=None)
        pc.add_argument("--prompt", default=None)
        pc.add_argument("--backend", default=None)
        pc.add_argument("--threads", type=int, default=None)
        pc.add_argument("--tokens", type=int, default=None)
        pc.add_argument("--follow", action="store_true")

    args = ap.parse_args()
    if args.subcmd == "deploy":
        return cmd_deploy(args)
    if args.subcmd == "launch":
        return cmd_launch(args)
    if args.subcmd == "view":
        print(lan_request(args.ip, args.port, "POST", "/view", body=json.dumps({"view": args.view_name}).encode("utf-8")).decode("utf-8", "replace"))
        return 0
    if args.subcmd == "force-game-mode":
        return cmd_force_game_mode(args)
    if args.subcmd == "reboot":
        return cmd_reboot(args)
    if args.subcmd == "status":
        print(lan_request(args.ip, args.port, "GET", "/status").decode("utf-8", "replace"))
        return 0
    if args.subcmd == "logs":
        print(lan_request(args.ip, args.port, "GET", "/logs").decode("utf-8", "replace"))
        return 0
    if args.subcmd == "models":
        print(lan_request(args.ip, args.port, "GET", "/models").decode("utf-8", "replace"))
        return 0
    if args.subcmd == "upload":
        return cmd_upload(args)
    return cmd_run(args, args.subcmd)


if __name__ == "__main__":
    raise SystemExit(main())
