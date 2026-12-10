# Wave 5: DDR3 Bandwidth Saturation (`44.6%`), Hybrid Benchmarks, Live OOM Guard & Perf Telemetry

> **Targets Verified**: Retail **Xbox One S** (`192.168.4.39`, AppContainer UWP Game Mode `5120 MB`, build `1.0.0.17`, `SraKmd` GCN 1.1 `12 CU` + AMD Jaguar `6C`, `68.3 GB/s` DDR3) + Host Portable (`PORTABLE=1 WERROR=1 --self-test`).

---

## 1. Zero-Barrier Coalesced `Q4_0` & Dual `64`/`128`-Row `T158` (`kernels/gcn1_infer.hlsl`)

1. **Zero-Barrier 32-Lane Coalesced `Q4_0` GEMV & GLU (`gemv_q4_0_gcn` / `gemv_q4_0_glu_gcn`)**:
   - Eliminated the `s_qx[2048]` LDS staging buffer and 8-way LDS bank conflicts on GCN 1.1.
   - `gemv_q4_0_gcn` assigns `8` lanes per output row across `32` rows/threadgroup (`4` rows/thread, `4` Q4_0 blocks/lane) reading `x` directly through GCN L1/L2 scalar cache with zero K-loop barriers.
   - `gemv_q4_0_glu_gcn` processes `16` rows/threadgroup (`2` rows/thread, `8` lanes/row) fusing `W1 + W3 + Act`.
   - **Verified Impact (`Q4_0`)**: **`+33%` to `+71%`** decode throughput on `360M–1.1B`, reaching **`30.27–30.49 GB/s` (`44.3%–44.6%` DDR3 BW)** on `Qwen2.5-1.5B Q4_0` (`1.0.0.15` peaked at `30.55 GB/s` / `44.7%`).
2. **Dual `64`/`128`-Row `T158` `T2+T3` Dot-Product LUT (`gemv_t158_gcn` / `gemv_t158_2r_gcn`)**:
   - `DispatchGemvEx` dispatches `64` rows/TG (`gemv_t158_gcn`) for `rows < 2048` to keep all `12` CUs saturated on `135M–0.5B` layers, and `128` rows/TG (`gemv_t158_2r_gcn`, `2` rows/thread sharing `s_tx`/`s_lut2`/`s_lut3`) for `rows >= 2048` (`TinyLlama-1.1B` `70.11 tok/s`, `Qwen2.5-1.5B` `54.51 tok/s`, `Mistral-7B` `14.80 tok/s`).

---

## 2. Combined CPU+GPU Hybrid Inference (`LM-Head Split` & `2-Stream Aggr`)

- **`verify` Parity (`1.0.0.17`)**:
  - `shale_xbox_13m_t158.sil`: `Hybrid CPU+GPU (LM-Head Split)` **100% EXACT** (`max_logit_err=0.000021`, `GCN 1.1 KV-FP32` `0.000000`).
  - `smollm2_135m_q4.sil`: `Hybrid CPU+GPU (LM-Head Split)` **100% EXACT** (`max_logit_err=0.025218`).
- **Engine & Benchmark Fixes (`d3d12_engine.cpp`, `bench.c`)**:
  - Padded `xb_host` in `d3d12_forward_token_hybrid` to `max(d_model, lm_head.padded_cols)` (fixing out-of-bounds read when `d_model % 80 != 0`, e.g. `TinyLlama-1.1B T158` `2048 -> 2080`), tuned `split = 94%`, and added `argmax_gcn` + reusable `up_stage` upload buffer.
  - Switched `HybCpuStreamTask` in `bench.c` (`Hybrid CPU+GPU (2-Stream Aggr)`) from a fixed `cpu_steps` count to an interlocked `stop_flag` so slow CPU quantization (`Q4_0`) never stalls the GPU once GPU decode finishes.
  - Added both `Hybrid CPU+GPU (LM-Head Split)` and `Hybrid CPU+GPU (2-Stream Aggr)` to `bench` and `bench-shapes`.

---

## 3. Full 7-Shape `bench-shapes` Results (`1.0.0.17`, Zero Hardcoded Cutoffs)

| Model | Quant | Jaguar `4T`/`6T` Peak | GCN 1.1 `16-Tok` Burst | Hybrid `2-Stream Aggr` | Peak DDR3 BW (`68.3 GB/s`) |
|---|---|---:|---:|---:|---:|
| **`SmolLM2-135M`** | `T158` | `104.59 tok/s` (`INT8`) | `195.22 tok/s` | **`311.53 tok/s`** | `9.37 GB/s` (`13.7%`) |
| **`SmolLM2-135M`** | `Q4_0` | `44.75 tok/s` (`6T`) | `165.06 tok/s` | **`195.62 tok/s`** | `14.83 GB/s` (`21.7%`) |
| **`SmolLM2-360M`** | `T158` | `54.45 tok/s` (`INT8`) | `133.43 tok/s` | **`176.83 tok/s`** | `12.95 GB/s` (`19.0%`) |
| **`SmolLM2-360M`** | `Q4_0` | `17.86 tok/s` (`6T`) | **`102.36 tok/s`** (`+33.2%`) | **`102.65 tok/s`** | `20.91 GB/s` (`30.6%`) |
| **`Qwen2.5-0.5B`** | `T158` | `42.59 tok/s` (`INT8`) | `117.82 tok/s` | **`148.61 tok/s`** | `15.68 GB/s` (`23.0%`) |
| **`Qwen2.5-0.5B`** | `Q4_0` | `12.89 tok/s` (`6T`) | **`90.61 tok/s`** (`+35.9%`) | **`97.45 tok/s`** | `27.10 GB/s` (`39.7%`) |
| **`TinyLlama-1.1B`** | `T158` | `25.05 tok/s` (`INT8`) | **`70.11 tok/s`** (`+4.6%`) | **`86.13 tok/s`** | `18.17 GB/s` (`26.6%`) |
| **`TinyLlama-1.1B`** | `Q4_0` | `4.92 tok/s` (`6T`) | **`43.25 tok/s`** (`+66.0%`) | `39.64 tok/s` | `25.18 GB/s` (`36.9%`) |
| **`Qwen2.5-1.5B`** | `T158` | `16.38 tok/s` (`INT8`) | **`54.51 tok/s`** | **`61.61 tok/s`** | `19.73 GB/s` (`28.9%`) |
| **`Qwen2.5-1.5B`** | `Q4_0` | `3.99 tok/s` (`6T`) | **`31.95 tok/s`** (`35.10` peak) | `24.99 tok/s` | **`27.75 GB/s` (`40.6%`, `30.49 GB/s` / `44.6%` peak)** |
| **`Llama-3.2-3B`** | `T158` | `9.17 tok/s` (`INT8`) | `SKIP (OOM guard)` | `—` | `5.99 GB/s` (CPU) |
| **`Llama-3.2-3B`** | `Q4_0` | `2.02 tok/s` (`6T`) | `SKIP (OOM guard)` | `—` | `3.64 GB/s` (CPU) |
| **`Mistral-7B`** | `T158` | `0.54 tok/s` (`6T`) | **`14.80 tok/s`** | `4.05 tok/s` | `21.37 GB/s` (`31.3%`) |
| **`Mistral-7B`** | `Q4_0` | `0.86 tok/s` (`6T`) | `SKIP (OOM guard)` | `—` | `3.42 GB/s` (CPU) |

### Real-Model `generate` Verification (`32` Tokens, `backend=d3d12`)

- **`smollm2_360m_q4.sil`** (`smollm2_360m.silbpe`): **`81.04 tok/s`** (`32` tokens in `0.395s` | `prefill=53.5 tok/s`).
- **`tinyllama_1b_q4.sil`** (`tinyllama_1b.silbpe`): **`39.65 tok/s`** (`32` tokens in `0.807s` | `prefill=27.2 tok/s`, up from `26 tok/s` in Wave 4).

---

## 4. Live Runtime UWP OOM Guard & Watchdog (`platform.h`, `xbox_main.cpp`, `silicon_format.c`)

Replaced all hardcoded `bench-shapes` size cutoffs with runtime WinRT `MemoryManager` protection:
- **`sil_xbox_mem_query` / `sil_xbox_mem_can_alloc` (`384 MB` Game Mode reserve)**: Guards `sil_model_create` (upfront footprint check), `sil_os_alloc_aligned` (`>= 1 MB`), `cpu_int8_repack`, `cpu_w2_colmajor`, `d3d12_default_buf`, and `d3d12_upload_buf`, with graceful `NULL` unwinding across `silicon_format.c`, `cpu_avx1.c`, and `d3d12_engine.cpp`.
- **250ms `OOM-WATCHDOG`**: Monitors `AppMemoryUsage` against `AppMemoryUsageLimit - 192 MB`, trips `xbox_runner_request_stop()`, and surfaces TV toast notifications instead of letting Xbox PLM terminate the app.
- **Verified**: `Llama-3.2-3B` (`d3d12_upload_buf` / `d3d12_default_buf`), `Mistral-7B T158` (`cpu_int8_repack` `4131.3 MB`, `cpu_w2_colmajor` `1792.0 MB`), and `Mistral-7B Q4_0` (`d3d12_default_buf` `500.0 MB` at `used=4361.2 / 5120.0 MB`) all tripped cleanly and `bench-shapes` finished with `rc=0`.

---

## 5. `Mem BW` & `Network` Telemetry + 6-Card Performance UI

- Added `xbox_telemetry_add_mem_bytes` (across CPU, D3D12 inference, and D3D12 training) and `xbox_telemetry_add_net_bytes` (LAN HTTP uploads/fetches) with 250ms ring buffers (`mem_bw_gbps` vs `68.3 GB/s` DDR3, `net_mb_s`).
- Expanded `Tab 2 Performance` (`xbox_ui.c`) from 4 to **6 Windows 11 Task Manager cards** (`CPU`, `Memory`, `Mem BW`, `GPU 0`, `Network`, `Shale`) plus dedicated `perf-membw` and `perf-net` sub-views (`POST /view` verified).
