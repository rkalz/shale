# Xbox One S Wave 2: Fused GLU Kernels, `16-Tok` GPU Decode Burst, Multi-Core Setup & `--view` Launch Parameter

> **Wave 2** fuses FFN `W1 + W3 + Activation` into single-pass `gemv_{t158,q4_0}_glu_gcn` kernels, batches up to `16` decode tokens per D3D12 command list (`d3d12_decode_burst`, eliminating per-token Jaguar CPU/GPU fence gaps), vectorizes `Load4`/`Store4` in `sgemm_{nn,nt,tn}_gcn` (`352.40 GFLOP/s`, peaking at `372.90 GFLOP/s`), parallelizes CPU model setup & proportional 6-core TV telemetry, and adds `--view` / `shale://` / `POST /view` UI routing — pushing `Shale-13M` `generate` to **`727.65 tok/s`** (`4.26x` vs Wave 0), `Stress-110M` to **`413.17 tok/s`**, and `SmolLM2-135M` to **`201.14 tok/s`** (`115.28 tok/s` real `Q4_0` `generate`).

---

## 1. Engineering Changes Implemented

### 1.1 Fused `W1+W3+Act` GLU & `Load4`/`Store4` SGEMM ([`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl), [`kernels/gcn1_train.hlsl`](../../../kernels/gcn1_train.hlsl))
- **Expanded Root Signature (`9` params)**: Added `srv4 : register(t4)` in [`d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp) (`b0`, `t0..t4`, `u0..u2` at root slots `6..8`).
- **`gemv_t158_glu_gcn` & `gemv_q4_0_glu_gcn`**: Compute `W1 * x`, `W3 * x`, and `ReLU^2(gate) * up` (or `SiLU(gate) * up`) in one pass, reading `x` into LDS once and cutting FFN dispatch + barrier count per layer in half.
- **Vectorized `sgemm_{nn,nt,tn}_gcn`**: Added `Load4` for `A` in `sgemm_nn_gcn` and `Store4` aligned writeback across all three SGEMM variants, lifting `512x512` `SGEMM` from `327.56` to **`352.40–372.90 GFLOP/s`** (`0.72–0.76 ms`, `max_err=0.000000`).
- **All `31` Shaders Enforced with `fxc /WX`**: Updated [`build_xbox.ps1`](../../../scripts/xbox_uwp/build_xbox.ps1) `$InferEntries` to compile and zero-warning-validate the new GLU entries.

### 1.2 `16-Tok` GPU Decode Burst (`d3d12_decode_burst`)
- **Root Cause**: Single-token `d3d12_forward_token` records ~280 commands on a 1.75 GHz Jaguar core and waits on a fence every token, leaving GPU utilization bouncing between `66%` and `100%`.
- **Indirect Token + Batched Command List**: `embed_lookup` (`p2 != 0`) reads the previous token ID directly from `srv1.Load(0)` (`rb_burst`), allowing `d3d12_decode_burst` to record up to `16` full transformer forward passes + `argmax_gcn` into a single command list with one fence wait at the end.
- **Wired into Benchmarks & Interactive Generation**: [`bench.c`](../../../src/bench/bench.c) reports `GCN 1.1 D3D12 Burst (16-tok)` in `cmd_bench` and `cmd_bench_shapes`; [`xbox_runner.c`](../../../src/ui/xbox_uwp/xbox_runner.c) uses `8`-token chunks in `run_interactive_generate` for `backend=d3d12`.

### 1.3 Multi-Core CPU Setup, Telemetry & `--view` Launch Parameter
- **Parallelized `cpu_state_create_opts` ([`cpu_avx1.c`](../../../src/backends/cpu/cpu_avx1.c))**: Moved worker-pool creation before `w2_col_t158` and `pack_t158_int8`, and parallelized layer unpacking + `n_layers * 7` / `lm_head` INT8 packing via `cpu_parallel_for`.
- **Parallelized Synthetic Model Creation ([`silicon_format.c`](../../../src/core/silicon_format.c))**: Parallelized `sil_model_create_synthetic_direct` across `6` Jaguar threads (with deterministic per-layer seeds and `SIL_JAGUAR_TIME_BEGIN/END` QPC accounting).
- **Proportional Per-Core TV Telemetry ([`xbox_main.cpp`](../../../src/ui/xbox_uwp/xbox_main.cpp))**: Distributed unaccounted `GetProcessTimes` OS CPU time evenly across active cores (`core_pct > 0.5%`) before spilling, avoiding artificial Core 0 pegging.
- **Continuous In-Flight GPU QPC & UI-Over-Compute Scheduling ([`d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp), [`d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp), [`platform.h`](../../../src/core/platform.h), [`xbox_main.cpp`](../../../src/ui/xbox_uwp/xbox_main.cpp), [`xbox_runner.c`](../../../src/ui/xbox_uwp/xbox_runner.c), [`cpu_avx1.c`](../../../src/backends/cpu/cpu_avx1.c))**: Added `sil_d3d12_gpu_begin()` / `sil_d3d12_gpu_end()` live in-flight GPU QPC tracking so 250 ms UI sampling never aliases with ~224 ms training steps, and prioritized the `CoreWindow` presenter (`THREAD_PRIORITY_ABOVE_NORMAL`) over compute/runner threads (`THREAD_PRIORITY_BELOW_NORMAL` + `Sleep(0)` idle spin yield) so the UI stays smooth at 6-core CPU saturation.
- **`--view` Launch Param & `POST /view` ([`xbox_ui.{h,c}`](../../../src/ui/xbox_uwp/xbox_ui.c), [`xbox_main.cpp`](../../../src/ui/xbox_uwp/xbox_main.cpp), [`AppxManifest.xml`](../../../src/ui/xbox_uwp/AppxManifest.xml), [`xbox_server.c`](../../../src/ui/xbox_uwp/xbox_server.c), [`xbox_deploy.py`](../../../scripts/xbox_uwp/xbox_deploy.py))**: Supports `dashboard`, `performance`, `perf-cpu`, `perf-mem`, `perf-gpu`, `perf-shale`, `chat`, `train`, and `logs` via CLI launch args, `shale://<view>` protocol activation, `POST /view`, and `xbox_deploy.py launch --view performance`.

### 1.4 Measured Wave-2 Dead-Ends (Reverted Before Finalizing)
- **`128-row/TG` dual-row `gemv_t158_gcn`**: Halving the threadgroup count starved half of the 12 GCN CUs on `d=320..768` projections (`Stress-110M T158` dropped `362.33 -> 280.07 tok/s`); reverting to `64-row/TG` restored and beat Wave 1 (**`359.76`** single-tok / **`413.17 tok/s`** Burst).
- **`s_qx_sum[64]` unsigned-nibble `Q4_0`**: Adding a `lid < b_tile` serial 32-element reduction + extra `GroupMemoryBarrierWithGroupSync()` per tile cost more than subtracting `8` inline (`Stress-110M Q4_0` dropped `304.60 -> 288.05 tok/s`); reverting to inline `(int)(nibble) - 8` with 1 barrier/tile lifted `Stress-110M Q4_0` to **`302.60`** single-tok / **`346.54 tok/s`** Burst.

---

## 2. Verification Gate (`192.168.4.39` Live Xbox One S)

- **`--train-check` (`SraKmd`)**: **`GCN 1.1 SGEMM 512x512 | 352.40 GFLOP/s (0.76 ms) | max_err=0.000000`** *(peaked at `372.90 GFLOP/s` / `0.72 ms`)*.
- **`--verify` (`shale_13m_organic_sft_best_t158.sil`)**: `Scalar` (`max_logit_err=0.000005`), `GCN 1.1 D3D12 KV-FP32` (`max_logit_err=0.000002`), and `GCN 1.1 D3D12 KV-FP16` (`max_logit_err=0.002678`) all **`100% EXACT`**.
- **`--verify` (`smollm2_135m_q4.sil`)**: `Scalar` (`max_logit_err=0.000025`), `GCN 1.1 D3D12 KV-FP32` (`max_logit_err=0.000025`), and `GCN 1.1 D3D12 KV-FP16` (`max_logit_err=0.025157`) all **`100% EXACT`**.
- **On-Console `2M QAT` GPU Training (`organic_valid.txt`, `B=4, S=128, d=160, L=4`, `30` steps)**: Exact loss curve (`8.3283 -> 7.0112 -> 6.6182 -> 6.6983`) at **`2,265.2–2,275.0 tok/s`**.

---

## 3. Observed Wave-1 -> Wave-2 Hardware Benchmarks

### 3.1 Real Models & `Stress-110M` (`--bench` & `--generate`)

| Workload / Model | Wave 1 (`GCN 1.1`) | **Wave 2 Single-Tok** | **Wave 2 `Burst`** | Wave 0 -> Wave 2 |
|---|---:|---:|---:|---:|
| `Shale-13M` (`T158`) `bench` | `493.60 tok/s` | `488.48 tok/s` | **`597.13 tok/s`** (`1.67 ms`) | **`3.71x`** |
| `Shale-13M` (`T158`) `generate` (`d3d12_burst`) | — | — | **`727.65 tok/s`** (`15` tok / `21 ms`) | **`4.26x`** |
| `Stress-110M` (`T158`) `bench` | `362.33 tok/s` | `359.76 tok/s` | **`413.17 tok/s`** (`5.86 GB/s`) | **`9.53x`** |
| `Stress-110M` (`Q4_0`) `bench` | `304.60 tok/s` | `302.60 tok/s` | **`346.54 tok/s`** (`13.87 GB/s`) | **`3.02x`** |
| `SmolLM2-135M` (`Q4_0`) `bench` | `118.43 tok/s` | `121.12 tok/s` | **`127.70 tok/s`** (`9.68 GB/s`) | — |
| `SmolLM2-135M` (`Q4_0`) `generate` (`64` tok) | `106.12 tok/s` | — | **`115.28 tok/s`** (`0.555s`) | **`2.47x`** |

*(Jaguar `6T SSSE3 INT8` on `Shale-13M` `bench`: **`715.18 tok/s`**, `1.40 ms/tok`.)*

### 3.2 Industry Small-LLM Shapes (`--bench-shapes`, `GCN 1.1 D3D12`)

| Shape & Quant | Wave 1 `tok/s` | **Wave 2 Single-Tok** | **Wave 2 `Burst (16-tok)`** | Bandwidth (`DDR3 %`) |
|---|---:|---:|---:|---:|
| **SmolLM2-135M** (`T158`) | `186.99` | `190.12` | **`201.14`** (`4.97 ms`) | `6.05 GB/s` (`8.9%`) |
| **SmolLM2-135M** (`Q4_0`) | `145.40` | `148.87` | **`157.89`** (`6.33 ms`) | `11.97 GB/s` (`17.5%`) |
| **SmolLM2-360M** (`T158`) | `127.72` | `127.36` | **`132.49`** (`7.55 ms`) | `9.71 GB/s` (`14.2%`) |
| **SmolLM2-360M** (`Q4_0`) | `73.45` | `74.40` | **`76.86`** (`13.01 ms`) | `15.66 GB/s` (`22.9%`) |
| **Qwen2.5-0.5B** (`T158`) | `109.34` | `110.25` | **`115.19`** (`8.68 ms`) | `12.15 GB/s` (`17.8%`) |
| **Qwen2.5-0.5B** (`Q4_0`) | `63.01` | `64.92` | **`66.68`** (`15.00 ms`) | **`18.54 GB/s` (`27.1%`)** |
| **TinyLlama-1.1B** (`T158`) | `66.98` | **`67.04`** | `66.97` (`14.92 ms`) | `14.15 GB/s` (`20.7%`) |
| **TinyLlama-1.1B** (`Q4_0`) | `26.40` | `25.82` | **`26.06`** (`38.37 ms`) | `15.17 GB/s` (`22.2%`) |

```mermaid
xychart-beta
    title "Xbox One S Wave 0 -> Wave 1 -> Wave 2 GCN 1.1 Peak Progression (tok/s)"
    x-axis ["13M T158", "13M Gen", "110M T158", "110M Q4", "135M T158", "135M Q4", "360M T158", "0.5B T158"]
    y-axis "Tokens / Sec" 0 --> 750
    bar [161, 171, 43, 115, 21, 55, 9, 6]
    bar [494, 171, 362, 305, 187, 145, 128, 109]
    bar [597, 728, 413, 347, 201, 158, 132, 115]
```
*Grouped bars show Wave 0 bring-up, Wave 1 GEMV/barrier optimizations, and Wave 2 fused GLU + `16-tok` GPU decode burst on `SraKmd` (`tok/s`).*
