# Wave 26 — Training Microarchitecture, Residual Fusion & Decode GPU Profiler

**Status:** Complete & Verified on Live Xbox One S (`192.168.4.39`, build `1.0.0.69`, `0` compiler warnings, `make PORTABLE=1 WERROR=1` + `--self-test` PASS)

---

## 1. Summary of Changes

1. **Zero-Copy Residual Fusion in Training SGEMM (`D_res`)**:
   - Extended `sgemm_nt_gcn` and `sgemm_nt_128_gcn` in [`kernels/gcn1_train.hlsl`](../../../kernels/gcn1_train.hlsl) with `p4 == 1u` separate residual read from `srv2` (`t2`), computing $C = \alpha A B^T + \beta D_{\text{res}}$ in one pass.
   - Eliminated all **24 `CopyBufferRegion` + UAV barriers** per forward pass (`eval_val` and training forward) in [`src/backends/d3d12/d3d12_train.cpp`](../../../src/backends/d3d12/d3d12_train.cpp) (`DispatchSgemmEx(..., D_res)`).
   - Added `GCN 1.1 SGEMM NT+D_res 512x448` parity check to `d3d12_train_sanity_check` (`max_err = 0.000002`, PASS).

2. **RMSNorm & Elementwise `float4` Vectorization**:
   - Converted `rmsnorm_fwd_gcn` and `rmsnorm_bwd_dx_gcn` to 64-thread wave-sized threadgroups with register-cached single-pass `float4` `Load4`/`Store4` (`n4 <= 128u`, covering `d <= 512`).
   - Converted `rmsnorm_bwd_dw_gcn` to `[numthreads(16, 16, 1)]` (`28` WGs for `d=448`, saturating all 12 CUs instead of 7 WGs).
   - Vectorized `rope_fwd_bwd_gcn` (`p5=1u`), `relu2_glu_fwd_gcn`, `relu2_glu_bwd_gcn`, `zero_buf_gcn`, and `adamw_step_gcn` (`4` elements/thread via `Load4`/`Store4`) and batched start-of-step `DispatchZeroEx` barriers.

3. **FlashAttention-2 `tile32` & `tile64` Optimizations**:
   - Eliminated 8 of 9 redundant `exp()` evaluations per tile in `attn_fwd_tile{32,64}_gcn` by caching `s_fa_p[ly][lx]` in LDS before summing `l_blk`.
   - Gave `attn_{fwd,bwd_dq,bwd_dkv}_tile32_gcn` dedicated `~4.9 KB` LDS (`s_fa32_*`) and cached `lse`/`D` per row in LDS in `attn_bwd_dkv_tile32_gcn`.

4. **A/B Isolation Findings**:
   - An initial rewrite of `sgemm_nt_128_gcn` using `s_A8_k4`/`dot()` regressed `1024x1024 NT` (`402.23 -> 383.53 GFLOP/s`) and `Shale-25M` SGEMM (`165.5 -> 185.6 ms`); reverting only the K-loop (keeping `D_res` epilogue) and keeping `quantize_ste_t158_gcn` at `[numthreads(256,1,1)]` preserved all RMSNorm/Attn/residual-fusion wins.

5. **Inference Decode GPU Timestamp Profiler (`d3d12_profile_decode`)**:
   - Added `d3d12_profile_decode(g, token, pos)` in [`src/backends/d3d12/d3d12_engine.h`](../../../src/backends/d3d12/d3d12_engine.h), [`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp), and [`src/bench/bench.c`](../../../src/bench/bench.c) with 10-bucket per-op GPU timestamps (`Emb`, `RMS`, `Wqkv`, `RoPE`, `Attn`, `Wo`, `FFN`, `W2`, `LMH`, `Arg`) and zero overhead on normal decode.

---

## 2. Live Xbox One S Results (`192.168.4.39`, build `1.0.0.69`)

### Training (`Shale-25M` QAT, `adamw`, `ga=1`)

| Workload | Baseline (`1.0.0.67`) | Wave 26 (`1.0.0.69`) | Key GPU Prof Delta |
| :--- | :--- | :--- | :--- |
| **`Shale-25M` QAT `S=128` (`B=4`, `wikitext103_valid`)** | `2,190.9 tok/s` (`229.6 ms`) | **`2,243.9–2,271.8 tok/s`** (`224.5 ms`) | `RMS`: `13.6 -> 5.5 ms` (**`2.47x`**); `Attn`: `16.5 -> 14.6 ms` |
| **`Shale-25M` QAT `S=128` (`B=4`, `organic_valid`)** | `2,190.9 tok/s` (`val_loss=7.4747`) | **`2,259.8` peak / `2,203.1` end** (`223.9 ms`, `val_loss=7.4738`) | Exact loss parity (`7.4738` vs `7.4747`) |
| **`Shale-25M` QAT `S=256` (`B=2`, `wikitext103_valid`)** | `2,069.4 tok/s` (`240.9 ms`) | **`2,154.8 tok/s`** (`232.5 ms`) | `RMS`: `11.4 -> 6.3 ms` (`1.81x`); `Attn`: `29.5 -> 26.3 ms` |
| **`FlashAttn LDS hd32 S=256` (`train-check`)** | `2.92–3.03 ms` (`10.63x–11.11x`) | **`2.60 ms`** (**`12.14x`**) | `err=(0.000000, 0.000000, 0.000001)` |

### Inference Decode GPU Timestamp Breakdown (`[D3D12-DECODE-PROF] pos=32`)

- **`SmolLM2-360M [Q4_0]`** (`98.78 tok/s` burst, `20.13 GB/s`, `29.5%` DDR3 BW; `verify` `9/9 PASS 100% EXACT`):
  `GPU=10.52ms | Emb=0.00 | RMS=0.37 | Wqkv=1.21 | RoPE=0.13 | Attn=1.97 | Wo=0.87 | FFN=3.19 | W2=2.00 | LMH=0.66 | Arg=0.12`
- **`TinyLlama-1.1B [Q4_0]`** (`38.51 tok/s` burst, `22.42 GB/s`, `32.8%` DDR3 BW):
  `GPU=24.67ms | Emb=0.00 | RMS=0.32 | Wqkv=4.65 | RoPE=0.60 | Attn=1.00 | Wo=3.99 | FFN=8.03 | W2=4.90 | LMH=1.10 | Arg=0.08`
- **`Shale-25M [T158-TMAC]`** (`524.44 tok/s` burst, `3.17 GB/s`):
  `GPU=1.78ms | Emb=0.00 | RMS=0.14 | Wqkv=0.18 | RoPE=0.05 | Attn=0.55 | Wo=0.17 | FFN=0.30 | W2=0.33 | LMH=0.05 | Arg=0.01`
