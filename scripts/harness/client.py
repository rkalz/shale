"""Pure-stdlib OpenAI-compatible HTTP client for `shale --serve`."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional


class ShaleClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get_json(self, path: str) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post_sse(
        self,
        path: str,
        payload: Dict[str, Any],
        on_delta: Optional[Callable[[int, str], None]] = None,
        is_chat: bool = True,
    ) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            method="POST",
        )
        texts: Dict[int, List[str]] = {}
        reasons: Dict[int, Optional[str]] = {}
        model_id = ""
        req_id = ""
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                evt = json.loads(body)
                if not model_id:
                    model_id = str(evt.get("model", ""))
                if not req_id:
                    req_id = str(evt.get("id", ""))
                for ch in evt.get("choices", []):
                    idx = int(ch.get("index", 0))
                    if is_chat:
                        delta = str((ch.get("delta") or {}).get("content", ""))
                    else:
                        delta = str(ch.get("text", ""))
                    if delta:
                        texts.setdefault(idx, []).append(delta)
                        if on_delta is not None:
                            on_delta(idx, delta)
                    fr = ch.get("finish_reason")
                    if fr is not None:
                        reasons[idx] = str(fr)
        choices = []
        for idx in sorted(set(texts.keys()) | set(reasons.keys())):
            joined = "".join(texts.get(idx, []))
            if is_chat:
                choices.append({
                    "index": idx,
                    "message": {"role": "assistant", "content": joined},
                    "finish_reason": reasons.get(idx) or "stop",
                })
            else:
                choices.append({
                    "index": idx,
                    "text": joined,
                    "finish_reason": reasons.get(idx) or "stop",
                })
        return {
            "id": req_id,
            "object": "chat.completion" if is_chat else "text_completion",
            "model": model_id,
            "choices": choices,
        }

    def health(self) -> Dict[str, Any]:
        return self._get_json("/health")

    def models(self) -> Dict[str, Any]:
        return self._get_json("/v1/models")

    def completions(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        no_repeat_ngram: int = 0,
        n: int = 1,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
        stream: bool = False,
        grammar: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        on_delta: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "no_repeat_ngram": no_repeat_ngram,
            "n": n,
            "stream": stream,
        }
        if stop:
            payload["stop"] = stop
        if seed is not None:
            payload["seed"] = seed
        if grammar:
            payload["grammar"] = grammar
        if response_format is not None:
            payload["response_format"] = response_format
        if stream:
            return self._post_sse("/v1/completions", payload, on_delta=on_delta, is_chat=False)
        return self._post_json("/v1/completions", payload)

    def chat_completions(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.2,
        top_p: float = 0.95,
        min_p: float = 0.05,
        repeat_penalty: float = 1.0,
        no_repeat_ngram: int = 0,
        n: int = 1,
        stop: Optional[List[str]] = None,
        seed: Optional[int] = None,
        stream: bool = False,
        use_rag: bool = False,
        rag_k: int = 1,
        grammar: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        on_delta: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "no_repeat_ngram": no_repeat_ngram,
            "n": n,
            "stream": stream,
            "use_rag": use_rag,
            "rag_k": rag_k,
        }
        if stop:
            payload["stop"] = stop
        if seed is not None:
            payload["seed"] = seed
        if grammar:
            payload["grammar"] = grammar
        if response_format is not None:
            payload["response_format"] = response_format
        if stream:
            return self._post_sse("/v1/chat/completions", payload, on_delta=on_delta, is_chat=True)
        return self._post_json("/v1/chat/completions", payload)
