#!/usr/bin/env python3
"""Reusable HTTP client for persistent `shale --serve` evaluation runs."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def detect_wsl_gateway() -> str:
    """Return the Windows host IP reachable from WSL2 NAT, or 127.0.0.1."""
    try:
        out = subprocess.check_output(["ip", "route", "show"], text=True, timeout=3)
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0] == "default" and parts[1] == "via":
                return parts[2]
    except Exception:
        pass
    return "127.0.0.1"


def http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 90) -> Dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def wait_for_health(base_url: str, proc: Optional[subprocess.Popen[str]] = None, timeout_sec: float = 60.0) -> None:
    deadline = time.time() + timeout_sec
    last_err: Optional[Exception] = None
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            stderr = ""
            if proc.stderr is not None:
                try:
                    stderr = proc.stderr.read()[:600]
                except Exception:
                    pass
            raise RuntimeError(f"shale --serve exited early (rc={proc.returncode}): {stderr}")
        try:
            data = http_json(f"{base_url}/health", timeout=3)
            if data.get("status") == "ok":
                return
        except Exception as exc:
            last_err = exc
        time.sleep(0.25)
    raise RuntimeError(f"Server did not become healthy at {base_url}: {last_err}")


class ShaleServeClient:
    """Context manager wrapping an external or auto-spawned `shale --serve`."""

    def __init__(
        self,
        *,
        server_url: str = "",
        spawn_server: bool = False,
        shale: str = "",
        model: str = "",
        bpe: str = "",
        rag: str = "",
        rag_embed: str = "",
        rag_k: int = 2,
        backend: str = "avx2_vnni",
        threads: int = 8,
        kv: str = "fp16",
        ctx: int = 0,
        port: int = 8149,
        to_bin_path=None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.spawn_server = spawn_server
        self.shale = shale
        self.model = model
        self.bpe = bpe
        self.rag = rag
        self.rag_embed = rag_embed
        self.rag_k = rag_k
        self.backend = backend
        self.threads = threads
        self.kv = kv
        self.ctx = ctx
        self.port = port
        self.to_bin_path = to_bin_path or (lambda p, _w: p)
        self.proc: Optional[subprocess.Popen[str]] = None
        self.base_url = self.server_url

    def __enter__(self) -> "ShaleServeClient":
        if self.server_url:
            self.base_url = self.server_url
            wait_for_health(self.base_url, timeout_sec=15.0)
            return self
        if not self.spawn_server:
            return self
        if not (self.shale and self.model and self.bpe):
            raise SystemExit("--shale, --model, and --bpe are required with --spawn-server.")

        is_win_exe = self.shale.lower().endswith(".exe")
        bind_host = "0.0.0.0" if is_win_exe else "127.0.0.1"
        conn_host = detect_wsl_gateway() if is_win_exe else "127.0.0.1"
        self.base_url = f"http://{conn_host}:{self.port}"
        repo_cwd = str(Path(__file__).resolve().parents[3]) if is_win_exe else None

        cmd = [
            self.shale, "--serve",
            self.to_bin_path(self.model, is_win_exe),
            self.to_bin_path(self.bpe, is_win_exe),
            "--host", bind_host,
            "--port", str(self.port),
            "--backend", self.backend,
            "--threads", str(self.threads),
            "--kv", self.kv,
        ]
        if self.ctx > 0:
            cmd += ["--ctx", str(self.ctx)]
        if self.rag:
            cmd += ["--rag", self.to_bin_path(self.rag, is_win_exe), "--rag-k", str(self.rag_k)]
            if self.rag_embed:
                cmd += ["--rag-embed", self.to_bin_path(self.rag_embed, is_win_exe)]
        self.proc = subprocess.Popen(cmd, cwd=repo_cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            wait_for_health(self.base_url, proc=self.proc, timeout_sec=60.0)
        except Exception:
            self.close()
            raise
        return self

    def chat_complete_ex(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        min_p: Optional[float] = None,
        no_repeat_ngram: int = 4,
        stop: Optional[List[str]] = None,
        use_rag: bool = False,
        rag_k: Optional[int] = None,
        timeout: int = 180,
    ) -> Tuple[str, str, int]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "no_repeat_ngram": no_repeat_ngram,
            "use_rag": bool(use_rag and self.rag),
            "rag_k": rag_k if rag_k is not None else self.rag_k,
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if min_p is not None:
            payload["min_p"] = min_p
        if stop:
            payload["stop"] = stop
        resp = http_json(f"{self.base_url}/v1/chat/completions", payload=payload, timeout=timeout)
        reply = str(resp["choices"][0]["message"]["content"])
        stats = resp.get("shale_stats") or {}
        rag_ctx = str(stats.get("rag_context", "")).strip()
        n_gen = int((resp.get("usage") or {}).get("completion_tokens", 0))
        return reply, rag_ctx, n_gen

    def chat_complete(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        top_p: Optional[float] = None,
        min_p: Optional[float] = None,
        no_repeat_ngram: int = 4,
        use_rag: bool = False,
        rag_k: Optional[int] = None,
        timeout: int = 120,
    ) -> Tuple[str, str]:
        reply, rag_ctx, _n_gen = self.chat_complete_ex(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            min_p=min_p,
            no_repeat_ngram=no_repeat_ngram,
            use_rag=use_rag,
            rag_k=rag_k,
            timeout=timeout,
        )
        return reply.strip(), rag_ctx

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=5)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def __exit__(self, *_exc: object) -> None:
        self.close()
