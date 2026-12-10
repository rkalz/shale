# Wave 18: Chunked 32 MB Upload Staging, FP16 `token_emb` & Unlocking `Llama-3.2-3B` on GCN 1.1

> **MSIX Version**: `1.0.0.57`  
> **Hardware**: Retail Xbox One S (`192.168.4.39`, AMD Jaguar `6C @ 1.75 GHz` + GCN 1.1 `12 CUs`, `68.3 GB/s` DDR3, `5120 MB` Game Mode)  
> **Goal**: Eliminate full-buffer upload staging spikes (`1503 MB` on `Llama-3.2-3B`), halve `token_emb` VRAM via FP16 storage, and add a CPU-row fallback for oversized embedding tables so `3B` models run on GCN 1.1 instead of hitting `[OOM-GUARD]`.

---

## 1. Root Cause & Architecture

Previously, `UploadToBuf` allocated a temporary `UPLOAD` heap staging buffer equal to the full size of the target tensor (e.g. `1503.0 MB` for `Llama-3.2-3B` `token_emb`, `V=128,256, d=3072`), and `UploadWqkvMatrix` allocated temporary `malloc()` buffers to concatenate `wq`/`wk`/`wv` before uploading. Combined with the host `SilModel` and `DEFAULT`-heap GPU buffers inside Game Mode's `5120 MB` (`384 MB` reserve = `4736 MB` usable) budget, `Llama-3.2-3B [T158]` was blocked by `[OOM-GUARD] Refused 1503.0 MB (d3d12_upload_buf)`.

Wave 18 replaces this with three changes in [`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp) and [`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl):

1. **Chunked `32 MB` Upload Staging (`UploadToBufRegion`)**:
   - `EnsureUploadStage` caps the reusable `UPLOAD` staging buffer at `32 MB` (with `4 MB`/`1 MB` fallbacks under tight memory).
   - `UploadToBufRegion` streams arbitrarily large buffers in `<= 32 MB` `CopyBufferRegion` chunks.
   - `UploadWqkvMatrix` streams `wq`, `wk`, and `wv` directly into the concatenated `DEFAULT`-heap buffer with zero temporary `malloc()` copies.
2. **FP16 `token_emb` (`UploadToBufFp16` + `embed_lookup` `p4`)**:
   - `embed_lookup` checks `p4 != 0u` to read FP16 embeddings via `read_f16()`.
   - When `kv_type != SIL_KV_FP32`, `UploadToBufFp16` converts `m->token_emb` to IEEE FP16 in `32 MB` chunks directly inside `up_stage_ptr` (halving `Llama-3.2-3B` `token_emb` from `1503 MB` to `751.5 MB`).
3. **Layer-First Upload + CPU-Row Fallback (`emb_row_up`)**:
   - `d3d12_state_create` uploads `rms_final`, `rope_cos`, `rope_sin`, `lm_head`, and all `n_layers` **first**, then attempts `token_emb`.
   - If `token_emb` still exceeds the remaining UMA budget, it sets `token_emb_cpu_fallback = 1` and allocates a tiny `8 * d_model * 4` byte `UPLOAD` buffer (`emb_row_up`), copying only the active token row(s) per forward/prefill/batch call (`d3d12_decode_burst` falls back to `d3d12_forward_token`).

---

## 2. Verified Live Xbox One S Results (`1.0.0.57`)

### `Llama-3.2-3B [T158-TMAC]` (`d=3072, L=28, H=24/8, ff=8192, V=128256`)

| Engine | Wave 17 | **Wave 18** | Speedup vs CPU |
|---|---:|---:|---|
| `Jaguar AVX1 (6T)` | `1.40 tok/s` | `1.38 tok/s` | `1.0x` |
| `Jaguar SSSE3 INT8 (4T)` | `8.94 tok/s` | `8.75 tok/s` | `6.3x` |
| **`GCN 1.1 D3D12 Compute (12 CU)`** | `SKIP (OOM)` | **`27.90 tok/s`** (`35.84 ms/tok`, `18.24 GB/s`) | **`20.2x` vs AVX1 / `3.19x` vs INT8** |
| **`GCN 1.1 D3D12 Burst (16-tok)`** | `SKIP (OOM)` | **`29.07 tok/s`** (`34.40 ms/tok`, `19.01 GB/s`, `27.8%` BW) | **`21.1x` vs AVX1 / `3.32x` vs INT8** |
| **`Hybrid CPU+GPU (LM-Head Split)`** | `—` | **`17.13 tok/s`** (`58.38 ms/tok`) | **`12.4x` vs AVX1** |

- `Qwen2.5-1.5B [Q4_0]` `Burst`: **`36.85 tok/s`** (**`32.01 GB/s`**, `46.9%` DDR3 BW).
- `Mistral-7B [T158-TMAC]` `Burst`: **`14.64 tok/s`** (`21.15 GB/s`, `31.0%` DDR3 BW).
- `Llama-3.2-3B [Q4_0]` (`total_mem=3255 MB`) and `Mistral-7B [Q4_0]` (`total_mem=4347 MB`) remain cleanly guarded by `[OOM-GUARD]` at `~4735 MB` because host `SilModel` + full GPU `DEFAULT` weight copies exceed `4736 MB`.
- **Parity (`verify`)**: `100% EXACT` across all engines on `Shale-25M` (`KV-FP32` `0.000002`, `KV-FP16` `0.001412`, `4/4` batch, `Split-K` `125 vs 125`, `KV-INT8` `0.008654`) and `SmolLM2-360M` (`KV-FP32` `0.000021`, `KV-FP16` `0.008900`, `4/4` batch, `Split-K` `520 vs 520`, `KV-INT8` `0.212914`).
