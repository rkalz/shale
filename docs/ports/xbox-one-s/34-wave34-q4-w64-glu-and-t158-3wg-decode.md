# Wave 34: Decode FFN / `W2` Saturation (`float2` `40`-Wave `Q4_0` + Wave64 `GLU` + `3-WG/CU` `Load4` `T158`)

> **Target**: Xbox One S (`SraKmd`, GCN 1.1 `12 CU` + Jaguar `6C`, UWP `1.0.0.92`–`1.0.0.95`)  
> **Scope**: `kernels/gcn1_infer.hlsl`, `src/backends/d3d12/d3d12_engine.cpp`, `scripts/xbox_uwp/build_xbox.ps1`

---

## 1. Microarchitectural Findings & Kernel Upgrades

1. **Xbox One S `SraKmd` `32 KB`/CU Compute LDS Partition (`1.0.0.92` A/B Discovery)**:
   - Live A/B profiling on `1.0.0.92` revealed that compute shaders on Xbox One S `SraKmd` operate within a **`32 KB`/CU** usable LDS budget (`> 16 KB` drops `256`-thread WGs to `1 WG/CU = 4 waves/CU`, while `<= 10.67 KB` enables `3 WGs/CU = 12 waves/CU` and `<= 3.2 KB` enables the hardware maximum `10 WGs/CU = 40 waves/CU`).
   - Caching `96` blocks of `x` (`12.38 KB` LDS) in `Q4_0` GEMV or expanding `T158` LUTs to `128` groups (`18.0 KB` LDS) throttled wave latency hiding on `350`-cycle DDR3 misses and was immediately rejected.

2. **`40`-Wave/CU `float2` `Q4_0` Reductions + Dual Wave64 / `256T` Fused `Q4_0` GLU (`kernels/gcn1_infer.hlsl`, `src/backends/d3d12/d3d12_engine.cpp`)**:
   - Replaced `4 KB` `float4 s_q4_red4[256]` (`8 WGs/CU = 32 waves/CU`) in `gemv_q4_0_gcn` and `gemv_q4_0_glu_gcn` with **`2 KB` `float2 s_q4_red2v[256]`**, unlocking the full **`10 WGs/CU = 40 waves/CU` (`100%` SIMD occupancy)** across `W2`, `Wqkv`, `Wo`, `FFN`, and `lm_head`.
   - Added Wave64 **`gemv_q4_0_glu_w64_gcn`** (`[numthreads(64, 1, 1)]`, `4 rows/WG x 16 lanes`, `512 B` `s_q4_glu64[64]`, zero cross-wave barrier stalls) routed when `K <= 576` or power-of-2 `K in [1024, 2048]`, while keeping `256T` `gemv_q4_0_glu_gcn` for `K in {896, 960, 1536}` (`63` total pre-compiled `.cso` shaders, `g_dxbc_cache[96]`).

3. **`3-WG/CU` (`10.25 KB` LDS) `T158` GEMV & Fused GLU with Coalesced `Load4` `s_tx`**:
   - Vectorized `s_tx[320]` loading via single-instruction coalesced `xbuf.Load4` (`lid < 80`) in `load_t158_tx_lut64` and reused `s_lut3[0..511]` for post-loop `lane4` reduction in `gemv_t158_gcn`, `gemv_t158_2r_gcn`, and `gemv_t158_glu_gcn`.
   - Cut per-WG LDS from `12,544 B` (`2 WGs/CU = 8 waves/CU`) down to **`10,496 B` (`<= 10,922 B` -> `3 WGs/CU = 12 waves/CU`, `+50%` wave occupancy)** while preserving L1-friendly coalesced `x` loads on wide `W2` (`K = 5632..14336`) and padding `x/xb/xb2/hb/hb2` allocations by `+80` floats.

---

## 2. Verified Parity & Live Xbox One S Benchmarks (`1.0.0.95`, `23 cso/disk, 0 compiled` in `406.1 ms`)

- **Parity**: `self-test` (`D3D12 hd=128 KV-FP16` & `KV-INT8` `100% EXACT`), `verify` on `shale_25m_organic_v3_best_t158.sil` (`0.000002`), `smollm2_360m_q4.sil` (`0.000025`), and `tinyllama_1b_q4.sil` (`0.000021`), plus host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test` — **ALL `100% EXACT` / `0` warnings**.

| Model / Workload | Wave 32 (`1.0.0.88`) | **Wave 34 (`1.0.0.95`)** | Improvement |
|---|---:|---:|---|
| **`SmolLM2-135M [T158]`** (`2-Stream` / `Burst`) | `336.46 tok/s` | **`341.38 tok/s`** (`241.27` Burst, `FFN=0.77ms`) | **`+1.5%` (New Record)** |
| **`SmolLM2-135M [Q4_0]` Long-Ctx `ctx=1024 @512`** (`FP16` / `INT8`) | `66.57` / `90.50 tok/s` | **`143.33` / `141.46 tok/s`** | **`2.15x` / `1.56x`** |
| **`SmolLM2-135M [Q4_0]` Long-Ctx `ctx=2048 @512`** (`FP16` / `INT8`) | `142.86` / `79.53 tok/s` | **`144.97` / `141.04 tok/s`** | **New Record / `1.77x`** |
| **`SmolLM2-360M [T158]`** (`2-Stream` / `GPU Prof`) | `187.10 tok/s` | **`189.71 tok/s`** (`GPU=6.87ms`, `W2=1.76ms`) | **`+1.4%` (New Record)** |
| **`SmolLM2-360M [Q4_0]`** (`[D3D12-DECODE-PROF]`) | `9.23 ms` (`FFN=2.80, W2=1.72, LMH=0.92`) | **`8.04 ms`** (`FFN=2.57, W2=1.58, LMH=0.71`) | **`-12.9%` GPU latency** (`114.42`–`116.78` Burst) |
| **`Qwen2.5-0.5B [T158]`** (`FFN` / `W2`) | `FFN=2.68ms, W2=2.44ms` | **`FFN=2.39ms (-10.8%), W2=2.40ms`** (`152.20` `2-Stream`) | **`-10.8%` FFN** |
| **`TinyLlama-1.1B [Q4_0]`** (`16-tok` Burst / `W2`) | `49.14 tok/s` (`41.9%` BW, `W2=4.63ms`) | **`49.66 tok/s` (`28.91 GB/s`, `42.3%` BW, `W2=4.46ms`)** | **New Record (`-3.7%` `W2`)** |
| **`Qwen2.5-1.5B`** (`Q4_0 FFN` / `T158 W2`) | `Q4 FFN=12.08ms` / `T158 W2=5.25ms` | **`Q4 FFN=11.54ms (-4.5%)` / `T158 W2=4.79ms (-8.8%)`** | **`-4.5%` to `-8.8%`** |
| **`Llama-3.2-3B [T158]`** (`16-tok` Burst / `Prof`) | `26.60 tok/s` (`FFN=14.50, Wo=3.46ms`) | **`26.86 tok/s`** (`FFN=14.09ms [-2.8%], Wo=3.18ms [-8.1%]`) | **`+1.0%` (`-8.1%` `Wo`)** |
