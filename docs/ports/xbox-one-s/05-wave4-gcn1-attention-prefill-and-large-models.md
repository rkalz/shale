# Wave 4 — GCN 1.1 Register-Resident Attention (`7.15x` Training), Batched Prefill, `1.5B–7B` Models, Live Log Streaming & Parallel File I/O

> **Milestone**: Wave 4 (`1.0.0.8` -> `1.0.0.12` on Xbox One S Dev Mode `SraKmd`, `UMA=1:CC`)  
> **Highlight**: On-console `Shale-2M QAT` GPU training jumped **`7.15x`** from `2,327.7` to **`16,653.4 tok/s`** (`17,577.2 tok/s` Hybrid `11G+1C`), `Shale-13M QAT` jumped **`5.03x`** to **`3,378.8 tok/s`**, batched `8`-token GPU prefill + `hd <= 256` attention unlocked `321M–7B` models (`Mistral-7B T158` at `14.17 tok/s`), and the LAN server + TV UI gained live log streaming, a 6th `File I/O` tab with 4-slot concurrent progress bars, multithreaded uploads, cross-tab toasts, and training tokenizer auto-match/validation.

---

## 1. Training Breakthrough: Register-Resident Attention (`7.15x` on `2M`, `5.03x` on `13M`)

### Root Cause Found in Wave 3
Profiling Wave 3 (`2,327 tok/s` GPU-only `2M`, `672 tok/s` `13M`) revealed that **`~85%` of GPU training time** was spent inside `attn_fwd_gcn`, `attn_bwd_dq_gcn`, and `attn_bwd_dkv_gcn` (`kernels/gcn1_train.hlsl`) repeatedly reading/writing `groupshared` / global buffers across `128–640` sequence steps per head element (`~220 ms/microbatch` on `2M`, `~765 ms/microbatch` on `13M`).

### Fixes Implemented
1. **Register-Resident `hd == 32u` Attention (`kernels/gcn1_train.hlsl`)**:
   - Kept the active `float4[8]` (`32` floats) query/output/gradient tile in VGPR registers across the entire causal sequence loop in `attn_fwd_gcn`, `attn_bwd_dq_gcn`, and `attn_bwd_dkv_gcn`.
   - Eliminated redundant `CopyBufferRegion(d_h1, dq)` and batched independent GEMM UAV barriers via `TUavBarrierBatch` (`src/backends/d3d12/d3d12_train.cpp`).
   - Added single-pass `cross_entropy_fwd_bwd_gcn` and double-buffered `64x64` `sgemm_{nn,nt,tn}_gcn` (`s_A[2][16][65]`, `s_B[2][16][65]`).
2. **CPU `13M` SGEMM Blocking & `ci=0` Auto-Rebalance Guard (`src/backends/d3d12/d3d12_train.cpp`)**:
   - Added `NN` `n`-outer + `KB=256` and `NT` `3x3` `NB=48` register blocking for Jaguar AVX1.
   - Because GPU-only microbatch time dropped from `220 ms -> 31 ms` (`2M`) and `765 ms -> 152 ms` (`13M`) — **`10x–17x` faster than 5T Jaguar (`315 ms` `2M`, `2,446 ms` `13M`)** — Hybrid splitting at small `ga` (`ga=6`) stalled on the slower CPU microbatch. The new `ci=0` auto-rebalance guard automatically drops CPU microbatches (`5G+1C -> 6G+0C`) whenever 1 CPU microbatch exceeds all GPU microbatches, while keeping Hybrid active at `ga >= 12` where `11G+1C` beats GPU-only!

### Live Training Results (`1.0.0.8` / `1.0.0.11`)

| Workload (`B=4, S=128`, `SraKmd`) | Wave 3 Peak | **Wave 4 Result** | Speedup / Notes |
|---|---:|---:|---|
| **`train-check` `512x512` `SGEMM`** | `350.17 GFLOP/s` | **`350.17 GFLOP/s`** | `max_err=0.000000` |
| **`2M QAT` GPU-only (`ga=6`)** | `2,327.7 tok/s` | **`16,653.4 tok/s`** | **`7.15x`**, exact loss `8.3048 -> 6.6429` |
| **`2M QAT` Hybrid (`ga=6`, Auto)** | `3,405.6 tok/s` (`4G+2C`) | **`16,567.2 tok/s`** (`6G+0C`) | Auto-rebalanced `5G+1C -> 6G+0C` at step 2 |
| **`2M QAT` GPU-only (`ga=12`)** | — | `16,533.5–16,626.5 tok/s` | Baseline at `ga=12` |
| **`2M QAT` Hybrid (`ga=12`, `11G+1C`)** | — | **`16,977.0–17,577.2 tok/s`** | `gpu=347ms, cpu=328ms`, exact `8.3208 -> 6.9193` |
| **`13M QAT` GPU-only (`ga=6`)** | `672.0 tok/s` | **`3,378.8 tok/s`** | **`5.03x`**, exact loss `8.3374 -> 7.2744` |

---

## 2. Batched `8`-Token GPU Prefill & `hd <= 256` Attention (`kernels/gcn1_infer.hlsl`, `d3d12_engine.cpp`)

- **Fixed `gqa_attn_gcn` for `hd <= 256`**: Expanded `groupshared float s_q[64]` -> `s_q[256]` + `out0..out3`, unlocking `head_dim = 128` architectures (`MiniCPM5-1B`, `Qwen2.5-1.5B`, `Llama-3.2-3B`, `Mistral-7B`).
- **Batched `B <= 8` Prefill (`gemm_{fp32,q4_0,t158}_gcn`)**: Rewrote `d3d12_prefill_tokens` to process up to `8` tokens per submit, skipping `lm_head` and `argmax` on intermediate prompt tokens (`1` `SyncSubmit` per `8` tokens):
  - `Shale-13M` (`T158`, `87` tok): **`853.1 tok/s`** prefill
  - `SmolLM2-135M` (`Q4_0`, `60` tok): **`138.1 tok/s`** prefill (`VERIFY` `max_logit_err=0.000025`, `100% EXACT`)

---

## 3. Large Model Support (`321M–1B` Real Weights & `135M–7B` `bench-shapes`)

### Real Pretrained Models (Fetched from LAN Server -> `LocalState`, `1.0.0.12`)

| Real Model (`Q4_0`) | Footprint / Shape | `verify` GPU `KV-FP32` | `verify` GPU `KV-FP16` | Prefill (`~60–71` tok) | Decode (`32` tok) |
|---|---|---:|---:|---:|---:|
| **`baguettotron_321m_q4.sil`** | `316 MB`, `d=576 L=80 V=65536` | `0.000013` (`EXACT`) | `0.013415` (`EXACT`) | **`53.0 tok/s`** (`63` tok) | **`29.96 tok/s`** |
| **`smollm2_360m_q4.sil`** | `374 MB`, `d=960 L=32 V=49152` | `0.000011` (`EXACT`) | `0.009241` (`EXACT`) | **`62.9 tok/s`** (`60` tok) | **`48.68 tok/s`** |
| **`tinyllama_1b_q4.sil`** | `805 MB`, `d=2048 L=22 V=32000` | `0.000013` (`EXACT`) | `0.008972` (`EXACT`) | **`28.0 tok/s`** (`71` tok) | **`22.46 tok/s`** |

### Full 7-Shape `bench-shapes` Sweep (`1.0.0.12`, `5120 MB` Game Mode)

| Model (`Quant`) | Params / Mem | Jaguar 6T (`AVX1` / `INT8`) | GCN 1.1 (`Compute`) | GCN 1.1 (`16-tok Burst`) | DDR3 BW |
|---|---|---:|---:|---:|---:|
| `SmolLM2-135M` (`T158`) | `134.5M` / `142 MB` | `31.14` / `103.55` (`4T`) | `184.83 tok/s` | **`197.34 tok/s`** | `5.93 GB/s` (`8.7%`) |
| `SmolLM2-135M` (`Q4_0`) | `134.5M` / `186 MB` | `43.23` / — | `147.32 tok/s` | **`154.87 tok/s`** | `11.74 GB/s` (`17.2%`) |
| `SmolLM2-360M` (`T158`) | `361.8M` / `260 MB` | `13.73` / `54.62` (`4T`) | `126.74 tok/s` | **`132.31 tok/s`** | `9.69 GB/s` (`14.2%`) |
| `SmolLM2-360M` (`Q4_0`) | `361.8M` / `384 MB` | `17.59` / — | `74.43 tok/s` | **`76.27 tok/s`** | `15.54 GB/s` (`22.8%`) |
| `Qwen2.5-0.5B` (`T158`) | `494.0M` / `623 MB` | `9.97` / `42.27` (`4T`) | `109.95 tok/s` | **`114.28 tok/s`** | `12.06 GB/s` (`17.7%`) |
| `Qwen2.5-0.5B` (`Q4_0`) | `494.0M` / `787 MB` | `12.79` / — | `64.05 tok/s` | **`66.71 tok/s`** | `18.55 GB/s` (`27.2%`) |
| `TinyLlama-1.1B` (`T158`) | `1034.5M` / `457 MB` | `4.73` / `25.27` (`4T`) | `66.56 tok/s` | **`67.72 tok/s`** | `14.29 GB/s` (`20.9%`) |
| `TinyLlama-1.1B` (`Q4_0`) | `1034.5M` / `811 MB` | `4.89` / — | `25.58 tok/s` | **`25.96 tok/s`** | `15.11 GB/s` (`22.1%`) |
| `Qwen2.5-1.5B` (`T158`) | `1543.7M` / `1203 MB` | `2.74` / `16.27` (`4T`) | `52.39 tok/s` | **`53.19 tok/s`** | `17.04 GB/s` (`24.9%`) |
| `Qwen2.5-1.5B` (`Q4_0`) | `1543.7M` / `1726 MB` | `3.92` / — | `14.84 tok/s` | **`26.84 tok/s`** | `23.32 GB/s` (`34.1%`) |
| `Llama-3.2-3B` (`T158`) | `3212.7M` / `2154 MB` | `1.33` / `9.04` (`4T`) | `28.34 tok/s` | **`28.80 tok/s`** | `18.83 GB/s` (`27.6%`) |
| **`Mistral-7B` (`T158`)** | `7110.7M` / `1909 MB` | `0.57` (`4T`) / `SKIP` (`>5GB`) | `14.02 tok/s` | **`14.17 tok/s`** | `20.45 GB/s` (`29.9%`) |

*(Note: `Mistral-7B` and `Llama-3.2-3B` `Q4_0` + `Mistral-7B` `SSSE3 INT8` repack are skipped on `bench-shapes` to stay within the `5,120 MB` UWP Game Mode limit; optimizing DDR3 bandwidth above `34%` is the primary target of Wave 5.)*

---

## 4. TV UI, LAN Streaming, Parallel File I/O & Training Safety

- **Launch Default -> `logs`**: `xbox_deploy.py launch` defaults to `--view logs`.
- **Live LAN Log Streaming**: `xbox_log.{h,c}` adds monotonic `g_log_seq` and `xbox_log_copy_since(...)`; `GET /logs?since=<seq>` returns `X-Log-Next`; `xbox_deploy.py` supports `logs -f`, `tail`, and `--follow` on all job commands.
- **Multithreaded HTTP Server & Parallel Uploads (`xbox_server.c`, `xbox_deploy.py`)**: Bounded `16`-client `CreateThread` HTTP server with `.part.<tid>` + `sil_atomic_replace_file` prevents `/status` & `/logs` blocking during large transfers and enables `upload --workers 4` / `fetch --workers 4` (verified `3/3 ok, 2.7 MB/s aggregate`).
- **Tab 6 (`File I/O`) & Cross-Tab Toasts (`xbox_runner.{h,c}`, `xbox_ui.c`)**: `4` concurrent active I/O progress bars (`FETCH`, `UPLOAD`, `LOAD`, `SAVE`), transfer history, `LocalState` storage browser, and `XboxToast` popups when events start/finish off-tab.
- **Tab 3 & Tab 4 Polish + Training Tokenizer Guard**: Added `max_tokens`, `chat_temp` sampling, `grad_accum` (`1..12`), Hybrid `split`/`gpu_ms`/`cpu_ms`, `Eval` button, dedicated `sel_train_bpe` auto-matched to `<=8192` vocab (`4096`), and runtime vocab validation in both `run_gpu_train` and `XBOX_JOB_EVAL` (verified rejecting `minicpm5_1b.silbpe` `vocab=130560` cleanly with `rc=1`).
