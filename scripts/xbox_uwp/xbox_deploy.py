#!/usr/bin/env python3
"""Mac CLI to deploy Shale MSIX to Xbox Device Portal and control Shale's LAN server."""

import argparse
import base64
import concurrent.futures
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
    for attempt in range(5):
        try:
            wdp_request(args.ip, args.wdp_port, "POST", f"/api/taskmanager/app?appid={urllib.parse.quote(appid)}", args.user, args.password)
            break
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            if e.code == 400 and ("-2147021830" in err_body or "-2147009280" in err_body) and attempt < 4:
                time.sleep(2.0)
                continue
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
                    if seq is not None and nval < seq:
                        seq = 0
                    else:
                        seq = nval
                elif seq is None:
                    seq = 0
                if not follow:
                    return 0
                if stop_when_idle:
                    st = json.loads(lan_request(ip, port, "GET", "/status", timeout=5).decode("utf-8"))
                    if not st.get("busy"):
                        # Drain any final lines emitted right as job finished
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


def cmd_upload(args) -> int:
    paths = [os.path.abspath(p) for p in args.files]
    for p in paths:
        if not os.path.isfile(p):
            print(f"[ERROR] File not found: {p}", file=sys.stderr)
            return 1
    workers = max(1, min(args.workers, len(paths)))
    total_bytes = sum(os.path.getsize(p) for p in paths)
    print(f"[LAN] Uploading {len(paths)} file(s) ({total_bytes / (1024 * 1024):.1f} MB total, workers={workers}) to http://{args.ip}:{args.port} ...")
    t0 = time.monotonic()
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(stream_upload_file, args.ip, args.port, p, args.timeout): p for p in paths}
        for fut in concurrent.futures.as_completed(futs):
            p = futs[fut]
            try:
                fname, sz, el, res = fut.result()
                mbs = sz / (1024.0 * 1024.0) / el
                print(f"[LAN] Uploaded {fname} ({sz / (1024.0 * 1024.0):.1f} MB in {el:.2f}s @ {mbs:.1f} MB/s) -> {res}")
            except Exception as exc:
                failures += 1
                print(f"[ERROR] Upload failed for {os.path.basename(p)}: {exc}", file=sys.stderr)
    el_all = max(time.monotonic() - t0, 1e-6)
    print(f"[LAN] Batch finished: {len(paths) - failures}/{len(paths)} ok, {total_bytes / (1024.0 * 1024.0) / el_all:.1f} MB/s aggregate ({el_all:.2f}s)")
    return 1 if failures else 0


def cmd_fetch(args) -> int:
    workers = max(1, min(args.workers, len(args.urls)))
    print(f"[LAN] Fetching {len(args.urls)} URL(s) in parallel (workers={workers}) onto http://{args.ip}:{args.port} ...")
    t0 = time.monotonic()
    failures = 0

    def _one(u: str):
        name = os.path.basename(urllib.parse.urlparse(u).path) or "download.bin"
        t_one = time.monotonic()
        res = lan_request(
            args.ip, args.port, "POST", "/fetch",
            body=json.dumps({"url": u, "name": name}).encode("utf-8"),
            timeout=args.timeout,
        )
        return name, time.monotonic() - t_one, res.decode("utf-8", "replace")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, u): u for u in args.urls}
        for fut in concurrent.futures.as_completed(futs):
            u = futs[fut]
            try:
                name, el, res = fut.result()
                print(f"[LAN] Fetched {name} ({el:.2f}s) -> {res}")
            except Exception as exc:
                failures += 1
                print(f"[ERROR] Fetch failed for {u}: {exc}", file=sys.stderr)
    print(f"[LAN] Fetch batch finished in {time.monotonic() - t0:.2f}s ({len(args.urls) - failures}/{len(args.urls)} ok)")
    return 1 if failures else 0


def fnv1a_64_file(path: str) -> str:
    with open(path, "rb") as f:
        data = f.read()
    h = 14695981039346656037
    for b in data:
        h ^= b
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def cmd_pull_cso(args) -> int:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    infer_hlsl = os.path.join(root, "kernels", "gcn1_infer.hlsl")
    train_hlsl = os.path.join(root, "kernels", "gcn1_train.hlsl")
    hashes = set()
    for hp in (infer_hlsl, train_hlsl):
        if os.path.isfile(hp):
            hashes.add(fnv1a_64_file(hp))

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    files = json.loads(lan_request(args.ip, args.port, "GET", "/cso").decode("utf-8")).get("files", [])
    want = []
    for fn in files:
        if not fn.endswith(".cso"):
            continue
        if args.all or any(fn.endswith(f"_{h}.cso") for h in hashes):
            want.append(fn)

    if not want:
        print(f"[CSO] No matching .cso files found on Xbox (remote={len(files)}, hashes={sorted(hashes)}).")
        return 1

    pulled = 0
    for fn in sorted(want):
        data = lan_request(args.ip, args.port, "GET", f"/cso?name={urllib.parse.quote(fn)}")
        if len(data) < 32 or data[:4] != b"DXBC":
            print(f"[WARN] Skipping invalid DXBC blob: {fn} ({len(data)} bytes)")
            continue
        with open(os.path.join(out_dir, fn), "wb") as f:
            f.write(data)
        pulled += 1

    if not args.all and hashes:
        for existing in os.listdir(out_dir):
            if existing.endswith(".cso") and not any(existing.endswith(f"_{h}.cso") for h in hashes):
                os.remove(os.path.join(out_dir, existing))

    print(f"[CSO] Pulled {pulled} matching DXBC .cso shader(s) -> {out_dir} (hashes={sorted(hashes)})")
    return 0 if pulled > 0 else 1


def cmd_run(args, cmd_name: str) -> int:
    payload = {"cmd": cmd_name}
    for attr in ("model", "bpe", "corpus", "prompt", "backend", "threads", "tokens", "draft", "draft_dev", "k", "verify"):
        val = getattr(args, attr, None)
        if val is not None:
            payload[attr] = val
    res = lan_request(args.ip, args.port, "POST", "/run", body=json.dumps(payload).encode("utf-8"))
    print(res.decode("utf-8", "replace"))
    if getattr(args, "follow", False):
        time.sleep(0.2)
        return stream_logs(args.ip, args.port, follow=True, stop_when_idle=True)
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
    p_lch.add_argument("--view", default="logs", help="Initial UI view (default: logs; e.g. performance, dashboard, chat, train, logs, io)")

    p_vw = sub.add_parser("view", help="Switch active TV UI view via Shale LAN /view")
    add_lan_args(p_vw)
    p_vw.add_argument("view_name", help="View name (dashboard, performance, perf-cpu, perf-gpu, chat, train, logs, io)")

    p_fgm = sub.add_parser("force-game-mode", help="Set DefaultUWPContentTypeToGame=true on Xbox")
    add_wdp_args(p_fgm)

    p_reb = sub.add_parser("reboot", help="Reboot Xbox via Device Portal")
    add_wdp_args(p_reb)

    p_st = sub.add_parser("status", help="Query Shale LAN /status")
    add_lan_args(p_st)

    p_lg = sub.add_parser("logs", help="Fetch or stream Shale LAN /logs")
    add_lan_args(p_lg)
    p_lg.add_argument("-f", "--follow", action="store_true", help="Stream live logs continuously until Ctrl-C")

    p_tl = sub.add_parser("tail", help="Stream live Shale LAN /logs continuously (alias for logs -f)")
    add_lan_args(p_tl)

    p_md = sub.add_parser("models", help="List models/bpes on Xbox")
    add_lan_args(p_md)

    p_up = sub.add_parser("upload", help="Upload one or more files in parallel to Xbox LocalFolder")
    add_lan_args(p_up)
    p_up.add_argument("--workers", type=int, default=4, help="Max concurrent uploads (default: 4)")
    p_up.add_argument("--timeout", type=int, default=300, help="Per-file socket timeout in seconds (default: 300)")
    p_up.add_argument("files", nargs="+")

    p_ft = sub.add_parser("fetch", help="Fetch one or more HTTP URLs in parallel onto Xbox LocalFolder")
    add_lan_args(p_ft)
    p_ft.add_argument("--workers", type=int, default=4, help="Max concurrent fetches (default: 4)")
    p_ft.add_argument("--timeout", type=int, default=300, help="Per-file socket timeout in seconds (default: 300)")
    p_ft.add_argument("urls", nargs="+")

    p_cso = sub.add_parser("pull-cso", help="Pull Xbox-compiled DXBC .cso cache into build/xbox/cso for macOS MSIX bundling")
    add_lan_args(p_cso)
    p_cso.add_argument("--out", default="build/xbox/cso", help="Output directory (default: build/xbox/cso)")
    p_cso.add_argument("--all", action="store_true", help="Pull all .cso files regardless of HLSL hash")

    for cname in ("self-test", "bench-shapes", "bench", "verify", "eval", "eval-useful", "generate", "spec", "stop"):
        pc = sub.add_parser(cname, help=f"Trigger '{cname}' on Xbox")
        add_lan_args(pc)
        pc.add_argument("--model", default=None)
        pc.add_argument("--bpe", default=None)
        pc.add_argument("--corpus", default=None)
        pc.add_argument("--prompt", default=None)
        pc.add_argument("--backend", default=None)
        pc.add_argument("--threads", type=int, default=None)
        pc.add_argument("--tokens", type=int, default=None)
        pc.add_argument("--draft", default=None)
        pc.add_argument("--draft-dev", dest="draft_dev", default=None)
        pc.add_argument("--k", type=int, default=None)
        pc.add_argument("--verify", type=int, default=None)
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
        return stream_logs(args.ip, args.port, follow=args.follow, stop_when_idle=False)
    if args.subcmd == "tail":
        return stream_logs(args.ip, args.port, follow=True, stop_when_idle=False)
    if args.subcmd == "models":
        print(lan_request(args.ip, args.port, "GET", "/models").decode("utf-8", "replace"))
        return 0
    if args.subcmd == "upload":
        return cmd_upload(args)
    if args.subcmd == "fetch":
        return cmd_fetch(args)
    if args.subcmd == "pull-cso":
        return cmd_pull_cso(args)
    return cmd_run(args, args.subcmd)


if __name__ == "__main__":
    raise SystemExit(main())
