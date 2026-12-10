# Wave 28 — Inference Decode Polish (`Q4_0` Stride-Rotation + Gated Wave64, `RMSNorm` 256T, & Multi-Token `KV-FP16` Split-K)

**Status:** Complete & Verified on Live Xbox One S (`192.168.4.39`, build `1.0.0.74`, `33` pre-compiled `.cso` shaders, `0` compiler warnings, `make PORTABLE=1 WERROR=1` + `--self-test` PASS)

---

## 1. Refinements Applied

1. **Restored `256`-Thread `rmsnorm_gcn`** ([`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl)):
   - Restored `[numthreads(256, 1, 1)]` `Load4`/`Store4` reduction (`TinyLlama-1.1B` `RMS`: `0.61 -> 0.33 ms`, `SmolLM2-360M`: `0.43 -> 0.37 ms`).
2. **Block-Rotation & Direct `v_bfe_u32` in `gemv_q4_0_gcn` + Power-of-2 Gating for `gemv_q4_0_w64_gcn`** ([`kernels/gcn1_infer.hlsl`](../../../kernels/gcn1_infer.hlsl), [`src/backends/d3d12/d3d12_engine.cpp`](../../../src/backends/d3d12/d3d12_engine.cpp)):
   - Rewrote `q4_word_dot` using direct bitfield extracts (`(wd >> k) & 0xFu`) + `dot()` and added `rot = ((n_blocks & 15u) == 0u && n_blocks >= 64u) ? ((rg & 3u) * 16u) : 0u` to `gemv_q4_0_gcn`.
   - Gated `gemv_q4_0_w64_gcn` to power-of-2 `padded_cols` in `[1024, 2048]` (`TinyLlama-1.1B` `K=2048` keeps `w64`, while `SmolLM2-360M` `K=960` uses `256`-thread `gemv_q4_0_gcn`).
3. **Multi-Token Parallel `KV-FP16` Fast Paths in `gqa_attn_splitk_gcn`**:
   - Added `4`-token/wave (`hd=64`) and `8`-token/wave (`hd=32`) `Load2` fast paths with unnormalized partial `(o_tot, m_g, l_g)` outputs to `gqa_attn_splitk_gcn`.
   - Added `pos=256` `d3d12_profile_decode` call in [`src/bench/bench.c`](../../../src/bench/bench.c).

---

## 2. Live Xbox One S Results (`192.168.4.39`, build `1.0.0.73`/`1.0.0.74`)

| Model | Wave 27 (`1.0.0.72`) | Wave 28 (`1.0.0.73`) | Cumulative vs Wave 26 |
| :--- | :--- | :--- | :--- |
| **`TinyLlama-1.1B [Q4_0]`** (`16-tok` burst) | `47.75 tok/s` (`27.80 GB/s`) | **`48.51 tok/s` (`28.25 GB/s`, `41.4%` DDR3 BW)** | **`38.51 -> 48.51 tok/s` (`+26.0%`)** |
| **`SmolLM2-360M [Q4_0]`** (`16-tok` burst) | `104.81 tok/s` (`21.35 GB/s`) | **`111.62 tok/s` (`22.74 GB/s`, `33.3%` DDR3 BW)** | **`98.78 -> 111.62 tok/s` (`+13.0%`)** |
| **`Shale-25M [T158-TMAC]`** (`16-tok` burst) | `654.30 tok/s` | **`658.31 tok/s`** (`Hybrid`: **`975.54 tok/s`**) | **`524.44 -> 658.31 tok/s` (`+25.5%`)** |

- **`[D3D12-DECODE-PROF]`**:
  - `SmolLM2-360M`: `pos=32 GPU=8.02ms` (`RMS=0.37 | Wqkv=1.19 | Attn=0.68 | Wo=0.73 | FFN=2.55 | W2=1.61 | LMH=0.72`), `pos=256 GPU=10.21ms` (`Attn=1.39ms`).
  - `TinyLlama-1.1B`: `pos=32 GPU=21.33ms` (`RMS=0.33 | Wqkv=2.90 | Attn=0.48 | Wo=2.37`), `pos=256 GPU=21.89ms` (`Attn=1.03ms`).
  - `Shale-25M`: `pos=256 GPU=1.57ms` (`Attn=0.33ms`).
- **`verify`**: `100% EXACT` across `Shale-25M`, `SmolLM2-360M`, and `TinyLlama-1.1B` (including `GCN 1.1 Split-K pos=128`).
