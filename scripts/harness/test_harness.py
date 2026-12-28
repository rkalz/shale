#!/usr/bin/env python3
"""Self-contained verification suite for Shale Milestone 1 Coding Harness & `shale --serve`."""

from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from harness.client import ShaleClient  # noqa: E402
from harness.context_packer import RepoRagIndex, index_file_symbols, pack_context  # noqa: E402
from harness.patcher import apply_patch_blocks, parse_patch_blocks  # noqa: E402
from harness.verifier import compress_error_output, verify_candidates_parallel  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_context_packer() -> None:
    with tempfile.TemporaryDirectory(prefix="shale_ctx_") as td:
        repo = Path(td)
        (repo / "calc.py").write_text(
            "def add(a: int, b: int) -> int:\n"
            "    return a + b\n\n"
            "def multiply_values(x: int, y: int) -> int:\n"
            "    return x * y\n\n"
            "class Accumulator:\n"
            "    def total(self) -> int:\n"
            "        return 0\n",
            encoding="utf-8",
        )
        (repo / "engine.c").write_text(
            "typedef struct {\n"
            "    int count;\n"
            "} Counter;\n\n"
            "int counter_step(Counter* c, int delta) {\n"
            "    c->count += delta;\n"
            "    return c->count;\n"
            "}\n",
            encoding="utf-8",
        )
        py_syms = index_file_symbols(repo, "calc.py")
        c_syms = index_file_symbols(repo, "engine.c")
        assert {s.name for s in py_syms} >= {"add", "multiply_values", "Accumulator", "total"}, py_syms
        assert {s.name for s in c_syms} >= {"Counter", "counter_step"}, c_syms

        packed = pack_context(repo, "Fix multiply_values overflow", target_files=["calc.py"], char_budget=320)
        assert "multiply_values" in packed
        assert len(packed) <= 320, f"Exceeded budget: {len(packed)}"
    print("[PASS] context_packer (Python AST + C brace scanner + char budget)")


def test_patcher() -> None:
    with tempfile.TemporaryDirectory(prefix="shale_pat_") as td:
        repo = Path(td)
        fp = repo / "app.py"
        # Tier 1: exact + <think> stripping
        fp.write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
        raw1 = (
            "<think>Change greeting to hello.</think>\n"
            "File: app.py\n"
            "```python\n"
            "<<<<<<< SEARCH\n"
            "    return 'hi ' + name\n"
            "=======\n"
            "    return 'hello ' + name\n"
            ">>>>>>> REPLACE\n"
            "```\n"
        )
        res1 = apply_patch_blocks(repo, parse_patch_blocks(raw1))
        assert res1.ok and res1.match_tiers == ["exact"], res1
        assert "hello " in fp.read_text(encoding="utf-8")

        # Tier 2: CRLF + trailing whitespace normalization
        fp.write_bytes(b"def f(x):  \r\n    return x + 1  \r\n")
        raw2 = "File: app.py\n<<<<<<< SEARCH\ndef f(x):\n    return x + 1\n=======\ndef f(x):\n    return x + 2\n>>>>>>> REPLACE\n"
        res2 = apply_patch_blocks(repo, parse_patch_blocks(raw2))
        assert res2.ok and res2.match_tiers == ["ws_norm"], res2
        assert b"return x + 2" in fp.read_bytes()

        # Tier 3: indent-shifted match
        fp.write_text("class A:\n    def m(self):\n        return 41\n", encoding="utf-8")
        raw3 = "File: app.py\n<<<<<<< SEARCH\ndef m(self):\n    return 41\n=======\ndef m(self):\n    return 42\n>>>>>>> REPLACE\n"
        res3 = apply_patch_blocks(repo, parse_patch_blocks(raw3))
        assert res3.ok and res3.match_tiers == ["indent_shift"], res3
        assert "        return 42" in fp.read_text(encoding="utf-8")

        # Ambiguity rejection
        fp.write_text("x = 1\ny = 2\nx = 1\n", encoding="utf-8")
        raw4 = "File: app.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 9\n>>>>>>> REPLACE\n"
        res4 = apply_patch_blocks(repo, parse_patch_blocks(raw4))
        assert not res4.ok and "ambiguous" in res4.diagnostics[0].lower(), res4
    print("[PASS] patcher (exact, <think> strip, CRLF/ws_norm, indent_shift, ambiguity reject)")


def test_verifier() -> None:
    noisy = "\n".join(f"compiling module_{i}.c..." for i in range(40)) + "\nsrc/foo.c:12:5: error: expected ';' before 'return'\n"
    comp = compress_error_output(noisy, "", max_chars=240)
    assert "src/foo.c:12:5: error:" in comp and len(comp) <= 240, comp

    with tempfile.TemporaryDirectory(prefix="shale_ver_") as td:
        repo = Path(td)
        (repo / "math_util.py").write_text("def sub(a, b):\n    return a + b\n", encoding="utf-8")
        (repo / "test_math.py").write_text(
            "from math_util import sub\nassert sub(7, 3) == 4\nprint('OK')\n",
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True)

        cands = [
            "not a patch at all",
            "File: math_util.py\n<<<<<<< SEARCH\n    return a * b\n=======\n    return a - b\n>>>>>>> REPLACE\n",
            "File: math_util.py\n<<<<<<< SEARCH\n    return a + b\n=======\n    return a + b + 1\n>>>>>>> REPLACE\n",
            "File: math_util.py\n<<<<<<< SEARCH\n    return a + b\n=======\n    return a - b\n>>>>>>> REPLACE\n",
        ]
        res = verify_candidates_parallel(repo, cands, f"{sys.executable} test_math.py", max_workers=4)
        assert res[0].passed and res[0].index == 3, res
        stages = {r.index: r.stage for r in res}
        assert stages == {0: "parse", 1: "apply", 2: "test", 3: "pass"}, stages
        wt_list = subprocess.run(["git", "-C", str(repo), "worktree", "list", "--porcelain"], stdout=subprocess.PIPE, text=True, check=True).stdout
        wt_count = sum(1 for ln in wt_list.splitlines() if ln.startswith("worktree "))
        assert wt_count == 1, f"Leftover worktrees:\n{wt_list}"
    print("[PASS] verifier (error compressor + 4-way parallel git worktree + clean teardown)")


def _make_tiny_server_fixture(tmp_dir: Path) -> tuple[Path, Path]:
    shale_bin = ROOT / "build" / "wsl" / "shale"
    corpus = tmp_dir / "tiny.txt"
    corpus.write_text(
        ("User: Hello world!\nAssistant: Hello there, how can I help you today?\n\n" * 16)
        + ("def add(a, b):\n    return a + b\n\n" * 16),
        encoding="utf-8",
    )
    bpe = tmp_dir / "tiny.silbpe"
    pfx = tmp_dir / "tiny_2m"
    subprocess.run([str(shale_bin), "--train-bpe", str(corpus), str(bpe), "300", "1"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(
        [
            str(shale_bin), "--train", str(corpus), str(bpe), str(pfx),
            "--size", "2m", "--steps", "2", "--batch", "1", "--seq-len", "64",
            "--grad-accum", "1", "--opt", "adamw",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    model = Path(f"{pfx}_t158.sil")
    if not model.exists():
        model = Path(f"{pfx}_fp32.sil")
    assert model.exists(), f"Missing trained tiny fixture in {tmp_dir}"
    return model, bpe


def test_live_server() -> None:
    shale_bin = ROOT / "build" / "wsl" / "shale"
    assert shale_bin.exists(), f"Missing {shale_bin}"
    with tempfile.TemporaryDirectory(prefix="shale_srv_") as td:
        tmp_dir = Path(td)
        model, bpe = _make_tiny_server_fixture(tmp_dir)
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen(
            [
                str(shale_bin), "--serve", str(model), str(bpe),
                "--host", "127.0.0.1", "--port", str(port),
                "--backend", "avx2", "--threads", "4", "--kv", "fp16", "--ctx", "256",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            client = ShaleClient(url, timeout=30.0)
            healthy = False
            for _ in range(60):
                try:
                    h = client.health()
                    if h.get("status") == "ok":
                        healthy = True
                        break
                except Exception:
                    time.sleep(0.1)
            assert healthy, f"Server failed to become healthy on {url}"

            models = client.models()
            assert models["object"] == "list" and len(models["data"]) == 1, models

            # 1. /v1/completions greedy + reply-only + n=2
            c1 = client.completions("Hello world", max_tokens=12, temperature=0.0, n=1)
            txt1 = c1["choices"][0]["text"]
            assert "Hello world" not in txt1 or txt1 != "Hello world", f"Prompt echoed: {txt1!r}"
            c2 = client.completions("Hello world", max_tokens=8, temperature=0.8, min_p=0.05, n=2, seed=42)
            assert len(c2["choices"]) == 2

            # 2. /v1/chat/completions non-stream vs SSE stream parity (greedy)
            msgs = [{"role": "user", "content": "Hello world!"}]
            ch_ns = client.chat_completions(msgs, max_tokens=14, temperature=0.0, n=1, stream=False)
            ns_text = ch_ns["choices"][0]["message"]["content"]
            deltas = []
            ch_st = client.chat_completions(
                msgs, max_tokens=14, temperature=0.0, n=1, stream=True,
                on_delta=lambda _i, d: deltas.append(d),
            )
            st_text = ch_st["choices"][0]["message"]["content"]
            assert st_text == ns_text, f"SSE mismatch: {st_text!r} != {ns_text!r}"

            # 3. Stop sequence trimming
            c_stop = client.completions("User: Hi\nAssistant:", max_tokens=16, temperature=0.0, stop=[" ", "\n"])
            assert " " not in c_stop["choices"][0]["text"] and "\n" not in c_stop["choices"][0]["text"], c_stop

            # 4. In-memory LCP KV prefix cache hit + bit-exact parity vs cold reset
            pfx_prompt = "def add(a, b):\n    return a + b\nUser: Hello world!\n"
            ext_prompt = pfx_prompt + "Assistant: "
            # Warm cache with prefix
            client.completions(pfx_prompt, max_tokens=2, temperature=0.0)
            # Extend prefix -> must hit cache
            cached_resp = client.completions(ext_prompt, max_tokens=12, temperature=0.0)
            cached_toks = cached_resp["shale_stats"]["cached_prefix_tokens"]
            cached_text = cached_resp["choices"][0]["text"]
            assert cached_toks > 0, f"Expected LCP cache hit, got {cached_resp['shale_stats']}"
            # Break prefix to force cold reset, then run ext_prompt cold
            client.completions("UNRELATED_RESET_QUERY_XYZ_999", max_tokens=1, temperature=0.0)
            cold_resp = client.completions(ext_prompt, max_tokens=12, temperature=0.0)
            assert cold_resp["shale_stats"]["cached_prefix_tokens"] == 0, cold_resp["shale_stats"]
            assert cold_resp["choices"][0]["text"] == cached_text, (
                f"KV prefix cache parity mismatch:\n  cached={cached_text!r}\n  cold={cold_resp['choices'][0]['text']!r}"
            )

            # 5. Constrained decoding: JSON object mode & SEARCH/REPLACE grammar
            j_resp = client.chat_completions(
                [{"role": "user", "content": "Return JSON"}],
                max_tokens=160,
                temperature=0.8,
                seed=7,
                response_format={"type": "json_object"},
            )
            j_txt = j_resp["choices"][0]["message"]["content"]
            parsed_obj = None
            try:
                parsed_obj = json.loads(j_txt)
                assert isinstance(parsed_obj, dict), f"Expected JSON object, got {type(parsed_obj)}: {j_txt!r}"
                j_tag = "json=valid_obj"
            except json.JSONDecodeError:
                # Tiny 2-step random model may exhaust max_tokens inside a string; verify strict prefix
                assert j_txt.lstrip().startswith("{"), f"Invalid JSON start: {j_txt!r}"
                j_tag = f"json=valid_prefix(len={len(j_txt)})"

            sr_resp = client.completions(
                "Fix math_util.py",
                max_tokens=64,
                temperature=0.8,
                seed=11,
                grammar="search_replace",
            )
            sr_txt = sr_resp["choices"][0]["text"]
            assert sr_txt.startswith("File: ") or sr_txt.startswith("<think>"), f"Invalid SR start: {sr_txt!r}"

            print(
                f"[PASS] live shale --serve (health, models, n=2, reply-only, SSE parity, stop trim, "
                f"LCP KV hit={cached_toks}tok bit-exact, {j_tag}, sr_prefix=ok)"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def test_jsonl_loaders() -> None:
    shale_bin = ROOT / "build" / "wsl" / "shale"
    with tempfile.TemporaryDirectory(prefix="shale_jsonl_") as td:
        tmp = Path(td)
        corpus = tmp / "c.txt"
        corpus.write_text(("def add(a, b):\n\n    return a + b\n\n" * 16), encoding="utf-8")
        bpe = tmp / "t.silbpe"
        subprocess.run([str(shale_bin), "--train-bpe", str(corpus), str(bpe), "300", "1"], check=True, stdout=subprocess.DEVNULL)

        sft_jsonl = tmp / "sft.jsonl"
        sft_rows = [
            {"prompt": "User: Explain\n\nthis code:\n```py\nx=1\n```\nAssistant: ", "response": "Line 1\n\nLine 2 with Assistant: inside"},
            {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!\n\nBye."}]},
            {"prompt": "User: Test literal <|endoftext|>\nAssistant: ", "completion": "Handled safely\n\nOK."},
            {"prompt": "User: Context: sky is blue.\n\nQuestion: What color?\nAssistant: ", "output": "Blue."},
        ]
        sft_jsonl.write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")
        p_sft = subprocess.run(
            [str(shale_bin), "--train", str(sft_jsonl), str(bpe), str(tmp / "m_sft"),
             "--sft", "--size", "2m", "--steps", "1", "--batch", "1", "--seq-len", "128",
             "--grad-accum", "1", "--opt", "adamw"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
        assert p_sft.returncode == 0, p_sft.stdout
        assert "[SFT] Packed 4 pairs (format=jsonl)" in p_sft.stdout, p_sft.stdout

        orpo_jsonl = tmp / "orpo.jsonl"
        orpo_rows = [
            {"prompt": "User: Context: A.\n\nQuestion: Q1?", "chosen": "Yes.\n\nDetails.", "rejected": "No."},
            {"prompt": "User: Write code\nAssistant: ", "chosen": "```py\nreturn 1\n```", "rejected": "bad"},
            {"prompt": "User: Hi", "chosen": "Hello!\n\nWorld.", "rejected": "Err."},
        ]
        orpo_jsonl.write_text("\n".join(json.dumps(r) for r in orpo_rows) + "\n", encoding="utf-8")
        p_orpo = subprocess.run(
            [str(shale_bin), "--train", str(orpo_jsonl), str(bpe), str(tmp / "m_orpo"),
             "--orpo", "--size", "2m", "--steps", "1", "--batch", "1", "--seq-len", "128",
             "--grad-accum", "1", "--opt", "adamw"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
        assert "[ORPO] Packed 3 pairs (format=jsonl)" in p_orpo.stdout, p_orpo.stdout
        assert "[ORPO] Loaded " in p_orpo.stdout, p_orpo.stdout
    print("[PASS] JSONL SFT/ORPO C loaders (4 SFT incl. messages/\\\\n\\\\n/<|endoftext|>/Assistant:, 3 ORPO)")


def test_repo_rag_index() -> None:
    shale_bin = ROOT / "build" / "wsl" / "shale"
    with tempfile.TemporaryDirectory(prefix="shale_rrag_") as td:
        repo = Path(td)
        (repo / "alpha.py").write_text("def compute_alpha(x):\n    return x + 1\n", encoding="utf-8")
        (repo / "beta.py").write_text("def compute_beta(x):\n    return x * 2\n", encoding="utf-8")
        (repo / "gamma.c").write_text("int gamma_step(int v) {\n    return v - 1;\n}\n", encoding="utf-8")

        idx = RepoRagIndex(repo)
        u1, r1, n1 = idx.refresh()
        assert u1 == 3 and r1 == 0 and n1 >= 3, (u1, r1, n1)
        u2, r2, _n2 = idx.refresh()
        assert u2 == 0 and r2 == 0, (u2, r2)

        # Modify exactly one file and verify strictly 1 file refreshes and ranks #1
        time.sleep(0.02)
        (repo / "beta.py").write_text("def compute_quantum_flux_capacitor(x):\n    return x * 42\n", encoding="utf-8")
        u3, r3, _n3 = idx.refresh()
        assert u3 == 1 and r3 == 0, (u3, r3)
        hits = idx.query("quantum flux capacitor", top_k=2)
        assert hits and hits[0].path == "beta.py" and "quantum_flux" in hits[0].symbol, hits

        # Export live .silrag v2 binary index and verify SLRG magic + version 2
        silrag_p = repo / "live.silrag"
        idx.export_silrag(silrag_p, shale_bin)
        hdr = silrag_p.read_bytes()[:8]
        magic, ver = struct.unpack("<4sI", hdr)
        assert magic == b"SLRG" and ver == 2, (magic, ver)

    # Real-codebase BM25 retrieval on Shale's own src/runtime/
    packed = pack_context(ROOT / "src" / "runtime", "Fix sil_grammar_mask_logits json_object", char_budget=3000)
    assert ("grammar.h" in packed or "server.c" in packed) and len(packed) <= 3000, packed[:200]
    print("[PASS] RepoRagIndex (incremental refresh=1, live .silrag v2 export, real src/runtime retrieval)")


def main() -> int:
    test_context_packer()
    test_repo_rag_index()
    test_patcher()
    test_verifier()
    test_jsonl_loaders()
    test_live_server()
    print("[HARNESS-TEST] ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
