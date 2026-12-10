# Wave 32: `hd=128` + `KV-INT8` Multi-Token Attention (`gqa_attn_gcn` & `gqa_attn_splitk_gcn`) & Full `bench-shapes` Sweep

> **Target**: Xbox One S (`SraKmd`, GCN 1.1 `12 CU` + Jaguar `6C`, UWP `1.0.0.88`–`1.0.0.89`)  
> **Scope**: `kernels/gcn1_infer.hlsl`, `src/bench/bench.c`

---

## 1. Summary of Changes

1. **Vectorized `unpack_i8_x4`, `hd=128` (`KV-FP16`), & `KV-INT8` (`hd=32, 64, 128`) Multi-Token Fast Paths (`kernels/gcn1_infer.hlsl`)**:
   - Added `unpack_i8_x4(uint w)` bit-shift sign extension for 4 packed `int8` elements per 32-bit word.
   - Added 4 branchless uniform fast paths to both `gqa_attn_gcn` and `gqa_attn_splitk_gcn` (all `GroupMemoryBarrierWithGroupSync()` outside divergent branches):
     - `p4 == 1u && hd == 128u` (`KV-FP16`, 4 tokens/wave, `Load4` 8 elems/lane, 2-pass `s_att4` merge): eliminates scalar fallback for `Qwen2.5-1.5B`, `Llama-3.2-3B`, and `Mistral-7B`.
     - `p4 == 2u && hd == 64u` (`KV-INT8`, 4 tokens/wave, `Load` + `unpack_i8_x4` + per-head `ks`/`vs`).
     - `p4 == 2u && hd == 32u` (`KV-INT8`, 8 tokens/wave, `Load` + `unpack_i8_x4` + per-head `ks`/`vs`).
     - `p4 == 2u && hd == 128u` (`KV-INT8`, 4 tokens/wave, `Load2` + `unpack_i8_x4`, 2-pass `s_att4` merge).

2. **Expanded Parity Verification (`src/bench/bench.c`)**:
   - Extended `cmd_verify` Split-K `pos=128` check to cover **both `SIL_KV_FP16` and `SIL_KV_INT8`** (`GCN 1.1 Split-K FP16 (pos=128)` and `GCN 1.1 Split-K INT8 (pos=128)`).
   - Added `D3D12 hd=128 KV-FP16` and `D3D12 hd=128 KV-INT8` (`pos=7` & `Split-K pos=128`) checks to `cmd_self_test`.

3. **Full `62`-CSO Bundling (`1.0.0.89`)**:
   - Pulled all **62** matching `.cso` shaders (`40` train + `22` infer) and staged them into the MSIX, giving instant shader startup (`0 compiled`).

---

## 2. Verified Parity & Live Xbox One S Benchmarks

### Parity (`self-test` & `verify`, `1.0.0.88`)
- `self-test` (`hd=128` `Q4_0`):
  - `D3D12 hd=128 KV-FP16`: `err7=0.005298`, `err128=0.012826` (**`100% EXACT`**)
  - `D3D12 hd=128 KV-INT8`: `err7=0.002435`, `err128=0.006425` (**`100% EXACT`**)
  - Host `make PORTABLE=1 WERROR=1 && ./build/shale_portable --self-test`: **ALL CHECKS PASSED** (`0` warnings).
- `verify smollm2_360m_q4.sil` (`hd=64`):
  - `KV-FP32` `0.000025`, `KV-FP16` `0.008624`, `Batch Verify 4/4` `0.009022`, `Split-K FP16 (pos=128)` `0.043723`, `KV-INT8` `0.239510`, `Split-K INT8 (pos=128)` `0.301853` — all **`100% EXACT`**.
- `verify shale_25m_organic_v3_best_t158.sil` (`hd=32`):
  - `KV-FP32` `0.000002`, `KV-FP16` `0.001446`, `Batch Verify 4/4` `0.001455`, `Split-K FP16 (pos=128)` `0.002054`, `KV-INT8` `0.008654`, `Split-K INT8 (pos=128)` `0.004108` — all **`100% EXACT`**.

### Full 7-Model `bench-shapes` Sweep (`1.0.0.88`, GCN 1.1 `12 CU` + Jaguar `6C`)

| Model (`hd`) | Quant | Jaguar Peak | GCN 1.1 Compute / Burst | `2-Stream Aggr` | Peak BW (`% DDR3`) |
|---|---|---:|---:|---:|---|
| **`SmolLM2-135M`** (`hd=64`) | `T158` | `106.90 tok/s` (`4T INT8`) | `209.18` / `239.38 tok/s` | **`336.46 tok/s`** | `10.12 GB/s` (`14.8%`) |
| **`SmolLM2-135M`** (`hd=64`) | `Q4_0` | `43.09 tok/s` (`6T AVX1`) | `179.94` / `199.34 tok/s` | **`237.29 tok/s`** | `17.98 GB/s` (`26.3%`) |
| **`SmolLM2-360M`** (`hd=64`) | `T158` | `54.62 tok/s` (`4T INT8`) | `131.93` / `144.05 tok/s` | **`187.10 tok/s`** | `13.71 GB/s` (`20.1%`) |
| **`SmolLM2-360M`** (`hd=64`) | `Q4_0` | `17.50 tok/s` (`6T AVX1`) | `108.25` / **`115.53 tok/s`** | `115.53 tok/s` | `23.54 GB/s` (`34.5%`) |
| **`Qwen2.5-0.5B`** (`hd=64`) | `T158` | `42.25 tok/s` (`4T INT8`) | `115.90` / `124.08 tok/s` | **`152.83 tok/s`** | `16.13 GB/s` (`23.6%`) |
| **`Qwen2.5-0.5B`** (`hd=64`) | `Q4_0` | `12.53 tok/s` (`6T AVX1`) | `91.06` / `95.46 tok/s` | **`97.06 tok/s`** | `26.99 GB/s` (`39.5%`) |
| **`TinyLlama-1.1B`** (`hd=64`) | `T158` | `24.98 tok/s` (`4T INT8`) | `66.80` / `69.61 tok/s` | **`85.58 tok/s`** | `18.06 GB/s` (`26.4%`) |
| **`TinyLlama-1.1B`** (`hd=64`) | `Q4_0` | `4.79 tok/s` (`6T AVX1`) | `47.98` / **`49.14 tok/s`** | `39.78 tok/s` | **`28.61 GB/s` (`41.9%`)** |
| **`Qwen2.5-1.5B`** (`hd=128`) | `T158` | `16.20 tok/s` (`4T INT8`) | `53.68` / `54.25 tok/s` | **`62.62 tok/s`** | `20.06 GB/s` (`29.4%`) |
| **`Qwen2.5-1.5B`** (`hd=128`) | `Q4_0` | `3.78 tok/s` (`6T AVX1`) | `35.37` / **`35.61 tok/s`** | `28.94 tok/s` | **`30.93 GB/s` (`45.3%`)** |
| **`Llama-3.2-3B`** (`hd=128`) | `T158` | `8.74 tok/s` (`4T INT8`) | **`26.60 tok/s`** (`Attn=0.71ms`) | `11.87 tok/s` | `17.39 GB/s` (`25.5%`) |
| **`Mistral-7B`** (`hd=128`) | `T158` | `0.54 tok/s` (`6T AVX1`) | **`14.55 tok/s`** (`Attn=0.82ms`) | `3.95 tok/s` | `21.02 GB/s` (`30.8%`) |

- **Long-Context `KV-INT8` (`SmolLM2-135M Q4_0`)**:
  - `ctx=1024`: `KV-FP16 @512` `66.57 tok/s` (`15.02 ms/tok`) vs `KV-INT8 @512` **`90.50 tok/s`** (`11.05 ms/tok`, **`1.36x` faster**, `22.5 -> 12.0 MB` KV).
  - `ctx=2048`: `KV-FP16 @512` **`142.86 tok/s`** (`7.00 ms/tok`) vs `KV-INT8 @512` `79.53 tok/s` (`12.57 ms/tok`, `45.0 -> 23.9 MB` KV).
