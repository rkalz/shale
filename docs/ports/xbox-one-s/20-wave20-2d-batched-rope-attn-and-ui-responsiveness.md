# Wave 20 — UI & HTTP Server Responsiveness Hardening + 2D Batched `rope_kv` & `gqa_attn` Prefill Fusion

> **Target**: Xbox One S (`Durango` / `Edmonton`, Jaguar 6C + GCN 1.1 12 CU, `5120 MB` UWP Game Mode)  
> **Commits**: `5fb665a` (UI/HTTP hangup fix), Wave 20 (`xbox-one`)  
> **Builds**: `1.0.0.59` (UI/HTTP hardening) -> `1.0.0.60` (2D batched `rope_kv` & `gqa_attn` fusion, 47 `.cso` shaders cached)

---

## 1. Root-Cause Fix for UI & HTTP Server Hangups (`5fb665a`)

Under sustained GPU/CPU compute workloads and browser polling, four contention paths were identified and eliminated:

1. **Core 0 HTTP Server Isolation** ([`xbox_main.cpp`](../../../src/ui/xbox_uwp/xbox_main.cpp), [`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c), [`platform.h`](../../../src/core/platform.h)):
   - Added `sil_xbox_pin_server_thread()` pinning `server_proc` and `client_thread_proc` to Core 0 (`g_cpu_set_ids[0]`) at `THREAD_PRIORITY_ABOVE_NORMAL` so compute workers on Cores 1–7 cannot preempt HTTP `/status` or `/perf` handlers.
2. **HTTP Slot & Timeout Hardening** ([`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c)):
   - Raised `XBOX_MAX_HTTP_CLIENTS` from `16` to `32` and `listen` backlog from `16` to `64`.
   - Tightened default socket timeouts from `15000 ms` to `SO_RCVTIMEO=4000 ms` / `SO_SNDTIMEO=8000 ms` (raising `SO_RCVTIMEO=30000 ms` inside `POST /upload`) so idle browser pre-connections cannot hold worker slots.
   - Gated `perfLoop()`'s `pollChat()` call on `perf && perf.job === 'GENERATE'` to halve unnecessary `/status` traffic while idle or benchmarking.
3. **Lock-Free HDD File Rescanning** ([`xbox_runner.c`](../../../src/ui/xbox_uwp/xbox_runner.c)):
   - Refactored `xbox_runner_rescan_files()` to run `scan_dir_into()` on a temporary heap-allocated `XboxRunnerSnapshot` **outside** `g_run_cs`, holding the critical section only for fast directory-string copy and final array/selection swap.
4. **Model-Footprint-Aware Burst Chunking** ([`d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp)):
   - Replaced the hardcoded `16`-token `d3d12_decode_burst` cap with `sil_model_active_bytes(g->m)` scaling (`<=120 MB: 16`, `<=260 MB: 8`, `<=550 MB: 4`, `<=950 MB: 2`, `>950 MB: 1`) to avoid monolithic GPU submissions on `1B–7B` models.

### Live Xbox Stress-Test Results (`192.168.4.39`, `1.0.0.59`)

While running active GPU + CPU benchmarks (`bench`), 10 sequential `/status` + `/perf` probes and `/logs` checks recorded:

| Workload | `/status` Latency | `/perf` Latency | `ui_frame` Progression | `[UI-STALL]` Count |
|---|---:|---:|---|---:|
| **`SmolLM2-360M [Q4_0]` (`bench`)** | `14.4–33.9 ms` | `15.3–23.9 ms` | `1105 -> 1317` (~`+24` frames / `350 ms`, ~60 FPS) | **`0`** |
| **`TinyLlama-1.1B [Q4_0]` (`bench`)** | `13.5–22.2 ms` | `15.3–28.3 ms` | `5123 -> 5358` (~`+26` frames / `400 ms`, ~60 FPS) | **`0`** |

Embedded web UI JavaScript also passed `node --check` (`OK`).

---

## 2. Wave 20 — 2D Batched `rope_kv` & `gqa_attn` Prefill / Batch-Verify Fusion

### Motivation & Implementation
In both `d3d12_prefill_tokens()` and `RecordBatchForward()` (speculative `B=4` verification), each layer previously looped over `s = 0..chunk-1` to dispatch `rope_kv_write_{gcn,i8_gcn}` and `gqa_attn_gcn` as separate 1D dispatches with per-token UAV barriers.

- **[`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl)**:
  - Extended `rope_kv_write_gcn`, `rope_kv_write_i8_gcn`, and `gqa_attn_gcn` to accept a 2D batch index `uint s = gid.y;` with per-token strided offsets (`p10`/`p11` packed strides) and `p9 = start_pos + s` (or `base_pos + s`).
- **[`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp)**:
  - Replaced the per-token dispatch loops in `d3d12_prefill_tokens()` and `RecordBatchForward()` with single `Dispatch(..., chunk, 1)` calls for `rope_kv_write` and `gqa_attn_gcn`, cutting command-list dispatch count and inter-token barrier overhead.
  - Note: Wave 19 (`Q4_0` 4-row/thread + 2-row GLU) was tested on `1.0.0.58`, regressed `Qwen2.5-1.5B [Q4_0]` (`32.01 -> 27.87 GB/s`) due to VGPR spilling, and was reverted.

---

## 3. Wave 20 Hardware Verification (`1.0.0.60`, `192.168.4.39`)

| Check / Benchmark | Result | Notes |
|---|---|---|
| **`verify` — `Shale-25M` (`T158`)** | **`10/10 PASS` (`100% EXACT`)** | `Batch Verify (4-tok)`: `max_logit_err=0.001451`, `argmax=4/4 (100% EXACT)`; `Split-K (pos=128)`: `100% EXACT (125 vs 125)` |
| **`verify` — `SmolLM2-360M` (`Q4_0`)** | **`9/9 PASS` (`100% EXACT`)** | `Batch Verify (4-tok)`: `max_logit_err=0.007325`, `argmax=4/4 (100% EXACT)`; `Split-K (pos=128)`: `100% EXACT (520 vs 520)` |
| **`generate` Prefill — `Shale-25M` (`T158`, `164` prompt tokens)** | **`705.4 tok/s` prefill** | `319.53 tok/s` decode (`32` tokens in `0.100s`), `load=0.487s` |
| **`spec` Async SSD (`2M -> 25M`, `k=4`)** | **`573.52 tok/s`** (`1.53x` vs `374.23 tok/s`) | `accepted=51/51 (100.0%)`, `ssd=12/12`, `greedy=64/64 (100% EXACT)` |
| **Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`** | **`ALL CHECKS PASSED`** | Zero warnings |
