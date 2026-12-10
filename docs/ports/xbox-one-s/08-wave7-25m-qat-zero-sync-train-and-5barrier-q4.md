# Wave 7: `Shale-25M` On-Console QAT, Zero-Sync `dw_beta` Training, `float4` 5-Barrier `Q4_0`, & CI Polish

> **Date**: December 9, 2026  
> **Device**: Xbox One S (`SraKmd` GCN 1.1 `12 CUs`, Jaguar `6C` Game Mode, `5120 MB`, `68.3 GB/s` DDR3)  
> **Build Version**: `1.0.0.29` (cross-compiled from macOS ARM64 with `clang-cl` + `lld-link` + `makemsix`)

---

## 1. Summary of Wave 7 Changes

1. **Zero-Sync `dw_beta`, Parallel STE/AdamW & Batched Barriers (`src/backends/d3d12/d3d12_train.cpp`)**:
   - Eliminated all `7 * n_layers` linear `.dw` `DispatchZero` calls when `ga_gpu > 0` by passing `dw_beta = (ga == 0) ? 0.0f : 1.0f` directly to the `.dw` SGEMMs.
   - Removed per-matrix `TUavBarrier` inside `quant_w` (STE quantization) and inside `DispatchAdamW`, keeping `SyncSubmit(c)` + a single `TUavBarrier(c, nullptr)` before `CopyBufferRegion` readback when `need_rb` is active.
   - Batched solo UAV barriers (`q`/`k` RoPE, `d_h1`/`d_h3` GLU backward, `dq`/`dk`/`dv` attention backward, `dq`/`dk` RoPE backward) via `TUavBarrierBatch`, and dispatched `rms_dx` + `rms_dw` concurrently before `TUavBarrierBatch(2)`.
   - Lowered `DispatchSgemmEx` `128x128` (`8x8`) SGEMM threshold from `tiles128 >= 24` to `tiles128 >= 12`, and added a `step == 1` Hybrid auto-split guard (`c_mb > g_mb * grad_accum`).
2. **`Shale-25M` On-Console QAT Preset & Configurable `batch` (`src/ui/xbox_uwp/xbox_runner.h`, `src/ui/xbox_uwp/xbox_runner.c`, `src/ui/xbox_uwp/xbox_server.c`)**:
   - Added `Shale-25M` (`d=448, L=12, nh=14, nkv=2, hd=32, d_ff=1280, max_seq_len=256, lr=6e-4`) to `run_gpu_train` and `xbox_runner_cycle_train_size()` (`2M -> 13M -> 25M`).
   - Added `"batch"` JSON field (`train_batch`, default `4`, range `1..16`) to `/run {"cmd":"train", ...}`.
3. **5-Barrier Vectorized `float4` `Q4_0` Reduction (`kernels/gcn1_infer.hlsl`)**:
   - Replaced the 24-barrier 4-row sequential reduction loop in `gemv_q4_0_gcn` and the 12-barrier 2-row sequential reduction loop in `gemv_q4_0_glu_gcn` with a single `groupshared float4 s_q4_red4[256]` 5-barrier tree.
4. **Warning-Free macOS ARM64 CI (`.github/workflows/ci.yml`, `scripts/github-actions-ci.yml`)**:
   - Added `--disable-symlinks` to `xwin splat` in `macos-arm64-xbox-cross` to eliminate the APFS case-insensitive warning.

---

## 2. Verified On-Console Measurements (`1.0.0.29`)

### A. Wave 7 QAT Training Benchmarks (`tokenizer_organic.silbpe`, `vocab=4096`, `S=128`)

| Run | Mode / Batch / Accum | Steps | Throughput | Loss (`step 1 -> final`) | Peak GPU / CPU | Peak RAM | Min UI FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Shale-2M` QAT** | GPU-only (`B=4, ga=4`) | `20` | **`15,407.9 tok/s`** | `8.3098 -> 6.5878` | `97.5%` / `12.5%` | `151.6 MB` | `61 fps` |
| **`Shale-2M` QAT** | GPU-only (`B=8, ga=4`) | `20` | `14,210.3 tok/s` | `-> 6.7687` | `97.8%` / `9.4%` | `190.8 MB` | `61 fps` |
| **`Shale-13M` QAT** | GPU-only (`B=4, ga=4`) | `30` | **`3,096.1 tok/s`** | `-> 6.3411` | `99.8%` / `13.5%` | `526.7 MB` | `48 fps` |
| **`Shale-13M` QAT** | GPU-only (`B=8, ga=4`) | `20` | `2,894.7 tok/s` | `-> 6.6099` | `100.0%` / `20.8%` | `671.3 MB` | `45 fps` |
| **`Shale-13M` QAT Hybrid** | `15G+1C` (`B=4, ga=16`) | `15` | **`3,094.2 tok/s`** (`3,142.4` peak) | `8.3276 -> 6.7531` | `99.8%` / `88.5%` | `904.7 MB` | `47 fps` |
| **`Shale-25M` QAT** | GPU-only (`B=4, ga=4`) | `50` | **`1,504.5 tok/s`** (`1,526.6` peak) | `8.3571 -> 5.8647` (`min@20`) / `6.2681` | `100.0%` / `20.8%` | `959.9 MB` | `27 fps` |

*Note on `13M Hybrid`: `15G+1C` (`gpu=2509–2537 ms`, `cpu=2571–2648 ms`) achieved near-1:1 overlap at `3,094.2 tok/s` (**2.01x** faster than Wave 6 `7G+1C` at `1,538.6 tok/s`).*

### B. `Shale-25M` Exported `shale_xbox_25m_t158.sil` Verification & Generation
- **`--verify` (all 8 backends `[PASS]` at `62 FPS` UI)**: `Jaguar AVX1 (6T 2-Cluster)`, `Portable C99 Scalar` (`max_logit_err=0.000002`), `CPU SSSE3 pshufb INT8` (`0.011753`), `CPU AVX1 KV-FP16` (`0.000012`), `CPU AVX1 KV-INT8` (`0.000584`), **`GCN 1.1 D3D12 (KV-FP32)`** (`0.000001`), **`GCN 1.1 D3D12 (KV-FP16)`** (`0.000082`), and **`Hybrid CPU+GPU (LM-Head Split)`** (`0.000082`) — all **`100% EXACT`**.
- **`--generate` (`d3d12`, `tokens=32`)**: **`311.51 tok/s`** decode (`0.103s`), **`385.3 tok/s`** prefill (`10 tok`), `rc=0`.

### C. 5-Barrier `float4` `Q4_0` Parity & `bench-shapes` Highlights
- **`shale_xbox_13m_q4.sil` `--verify` (all 7 backends `[PASS]` in `1.63s` at `63 FPS` UI)**: `GCN 1.1 D3D12 (KV-FP32)` `max_logit_err=0.000001`, `GCN 1.1 D3D12 (KV-FP16)` `0.001142` (`100% EXACT`).
- **`SmolLM2-360M Q4_0`**: **`108.73 tok/s`** (`Burst`) / **`115.49 tok/s`** (`2-Stream Aggr`, `23.53 GB/s` / `34.5%` DDR3 BW), up from `103.69 tok/s` in Wave 5.
- **`Qwen2.5-0.5B Q4_0`**: `96.86 tok/s` (`Burst`, `26.93 GB/s` / `39.4%` DDR3 BW).
- **`TinyLlama-1.1B`**: `76.72 tok/s` (`T158 2-Stream Aggr`), `44.39 tok/s` (`Q4_0 Burst`, `25.84 GB/s` / `37.8%` DDR3 BW).
- **`Mistral-7B T158`**: `14.43 tok/s` (`Burst`, `20.83 GB/s` / `30.5%` DDR3 BW); `OOM-GUARD` cleanly protected `Llama-3.2-3B` and `Mistral-7B Q4_0`.
