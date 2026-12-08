# Wave 17: Dual-SMX FlashDecoding, HD 4000 Tiled FlashAttention & Native `KV-INT8`, and CPU `K=4` Batched Prefill

> **Goal**: Attack the three remaining 2013 hardware ceilings directly: (1) **GT 740M Dual-SMX Split-K FlashDecoding** (`mega_rope_attn_flash`, lifting `ctx=512` **`2.17x`** and setting an all-time **`1,226.83 tok/s`** `13M T158` record), (2) **Intel HD Graphics 4000 Tiled SLM FlashAttention & Native `KV-INT8`** (`hd4k_rope_attn_tiled`, `224x` fewer barriers, **`5.08x`** `KV-FP16` recovery to `133.72 tok/s`, **`172.40 tok/s`** `ctx=512 FP32`, and `3.6x`-smaller native `KV-INT8`), and (3) **CPU `SSSE3 INT8` `K=4` Batched Prompt Prefill** (`cpu_prefill_t158_int8_batch4`, lifting `128`-tok prefill **`+40.3%`** to **`1,141.07 tok/s`**).

---

## 1. GT 740M Dual-SMX Split-K FlashDecoding (`kernels/gk208_infer.cl`)

Previously, `mega_rope_attn_slm` ran GQA attention strictly on **`wg == 0`** (`1` of the GT 740M's `2` SMXs idle during attention), scanned `t = 0..pos` with one warp per head (`512+` sequential iterations at long context), and stored `[n_heads * max_seq]` attention weights inside `lut3` (capping SLM attention at `max_seq <= 648` for `10`-head `13M`).

Wave 17 replaces it across `t158`, `q4`, and `fp32` persistent megakernels with **`mega_rope_attn_flash`** running on **both** `wg == 0` and `wg == 1` simultaneously with zero extra `global_sync` calls:
- **Zero `max_seq` SLM Limit**: Uses SLM only for `s_kpos[kv_dim]`, `s_vpos[kv_dim]`, `s_m[32]`, `s_l[32]`, and `s_o[32 * head_dim]` (`1,600` floats for `13M`, `2,368` for `64`-dim heads — completely independent of `--ctx` up to `4096`).
- **Dual-SMX Split-K Reduction**: `wg == 0` handles heads `[0, h_mid)` and `wg == 1` handles `[h_mid, n_heads)`. When `pos >= 16`, each head shards `[0, pos]` across `splits <= 32 / wg_heads` warps (`1024` threads/WG), computes local online-softmax `(m, l, o)`, and merges partials inside SLM before writing `act_xb2`.

---

## 2. Intel HD 4000 Tiled SLM FlashAttention & Native `KV-INT8` (`kernels/hd4000_infer.cl`, `gpu_engine.c`)

Previously, `hd4k_rope_attn_online` processed `t = 0..pos` one step at a time per GQA query head (`5x` duplicate global KV reads across `5:1` GQA + `7` `barrier()` calls per step = `3,584` barriers at `pos = 511`), which also multiplied Wave 16's `vload_half` scalar-lowering penalty by `5x`.

Wave 17 replaces it with **`hd4k_rope_attn_tiled`** and adds native **`SIL_GPU_KV_INT8`** (`char` KV cache + `128`-byte-aligned per-`(layer, pos, kv_head)` `float` scales):
- **GQA-Shared Coalesced KV SLM Tiles**: Loads `t_tile` positions (`16` on `13M`/`25M`, `8` on `110M`) into `lut3` (`t158`) or `s_kv_tile[2560]` (`q4`/`fp32`) once across all `5` GQA query heads, cuts per-layer barriers up to `224x`, and evaluates `(head, dt)` scores register-local with online-softmax tile rescaling.
- **5.08x `KV-FP16` Recovery + Native `KV-INT8`**: Because GQA tiling cuts global `KV` reads `5x`, HD 4000 `ctx=512` `KV-FP16` jumps **`26.33 -> 133.72 tok/s` (`5.08x`!)**, while native `KV-INT8` delivers **`109.60 tok/s` (`0.70 MB`)** at `ctx=512` and **`54.15 tok/s` (`1.41 MB`)** at `ctx=1024` (**`3.6x`** UMA RAM savings, `max_logit_err = 0.017093` = `12/12 100% EXACT`).

---

## 3. CPU `SSSE3 INT8` `K=4` Batched Prompt Prefill (`src/backends/cpu/cpu_avx1.c`)

Added `eval_t158_int8_1block_k4()` + `gemm_t158_int8_batch4_worker()` / `gemm_t158_int8_sparse_glu_batch4_worker()` and `cpu_prefill_t158_int8_batch4()` sharing an extracted `cpu_attn_kv_step()` helper:
- Loads each `uint8_t` weight pair once from L2/DRAM and executes `SSSE3` `pshufb` across **`4` L1d-resident token LUTs simultaneously**, cutting prompt weight traffic `4x` on `Wq/Wk/Wv/Wo/W1/W3/W2` while preserving block-level `ReLU^2` `W3` zero-skipping across all 4 tokens.

---

## 4. Observed Wave 17 Verification & Before/After Benchmarks

- **Builds & `--self-test`**: `shale_portable.exe` (`-Werror`, `6/6`) and `shale.exe` (`15/15`, including `CPU SSSE3 INT8 Prefill (7+1)` `max_err = 0.016493`) passed with **`0` compiler warnings**.
- **`--verify` `100% EXACT`**:
  - `13M T158`: **`21/21 PASS`** (`GT 740M Mega = 0.000004`, `HD 4000 Mega = 0.000005`, `HD 4000 KV-INT8 = 0.017093` `12/12 EXACT`, `CPU INT8 Prefill = 0.155665`).
  - `13M FP32`: **`17/17 PASS`** (`GT 740M Mega = 0.000008`, `HD 4000 Mega = 0.000025`, `HD 4000 KV-INT8 = 0.062393` `12/12 EXACT`).
  - `Shale-25M T158`: **`19/19 PASS`** (`GT 740M Mega = 0.000001`, `HD 4000 Mega = 0.000001`, `HD 4000 KV-INT8 = 0.002984` `12/12 EXACT`, `CPU INT8 Prefill = 0.028455`).

| Workload / Benchmark (`--bench`) | Wave 16 Baseline | **Wave 17 Measured** | Speedup / Change |
| :--- | :---: | :---: | :---: |
| **`13M T158` GT 740M `2-SMX Mega Burst`** | `1,081.02 tok/s` | **`1,226.83 tok/s`** (`0.82 ms/tok`) | **`+13.5%` (New Record!)** |
| **`13M T158` GT 740M `2-SMX Megakernel`** | `748.43` *(W14)* | **`813.96 tok/s`** (`1.23 ms/tok`) | **`+8.8%`** |
| **`13M T158` GT 740M `128`-Tok Prefill** | `934.05 tok/s` (`137.04 ms`) | **`1,215.95 tok/s`** (`105.27 ms`) | **`+30.2%` (`1.30x`)** |
| **`13M T158` CPU `SSSE3 INT8` `128`-Tok Prefill (`2T`)** | `813.48 tok/s` (`157.35 ms`) | **`1,141.07 tok/s`** (`112.18 ms`) | **`+40.3%` (`1.40x`)** |
| **`13M T158` HD 4000 `128`-Tok Prefill** | `293.64 tok/s` (`435.90 ms`) | **`400.52 tok/s`** (`319.58 ms`) | **`+36.4%` (`1.36x`)** |
| **`13M T158` HD 4000 `1-WG Mega` / `Burst`** | `261.00` / `384.17` | **`302.98`** / **`389.55 tok/s`** | **`+16.1%` 1-step** |
| **`13M T158` GT 740M `ctx=512` (`FP32` / `KV-FP16`)** | `311.60` / `316.65` | **`676.11`** / **`687.06 tok/s`** (`1.25 MB`) | **`2.17x`** |
| **`13M T158` HD 4000 `ctx=512` (`FP32` / `KV-FP16` / `KV-INT8`)** | `86.64` / `26.33` / — | **`172.40`** / **`133.72`** / **`109.60 tok/s`** (`0.70 MB`) | **`1.99x` FP32 / `5.08x` FP16** |
| **`13M T158` `ctx=1024` (`740M FP32/FP16` \| `HD4K FP32/INT8`)** | — | **`381.84 / 377.34`** \| **`93.49 / 54.15 tok/s`** | New long-ctx ceiling |
| **`Shale-25M` (`GT 740M Mega` / `HD4K Burst` / `HD4K Mega`)** | `478.16` / `209.24` / `143.83` | **`518.62`** / **`234.16`** / **`187.81 tok/s`** | **`+8.5%` / `+11.9%` / `+30.6%`** |
| **`Stress-110M` (`GT 740M Burst` / `Mega` / `HD4K Burst`)** | `341.73` / `288.28` / `109.51` | **`349.17`** / **`300.80`** / **`110.99 tok/s`** | **`38.6%` HW BW** (`4.95 GB/s`) |

```mermaid
xychart-beta
    title "Wave 16 vs Wave 17: 13M T158 Long-Context (ctx=512) & 128-Tok Prefill (tok/s)"
    x-axis ["740M Burst", "740M Prefill", "CPU INT8 Prefill", "740M ctx512 FP16", "HD4K Prefill", "HD4K ctx512 FP32", "HD4K ctx512 FP16"]
    y-axis "Tokens / Sec" 0 --> 1300
    bar [1081.0, 934.1, 813.5, 316.7, 293.6, 86.6, 26.3]
    bar [1226.8, 1216.0, 1141.1, 687.1, 400.5, 172.4, 133.7]
```
*Bars (left to right): **Bar 1** = Wave 16 Baseline, **Bar 2** = Wave 17 (`mega_rope_attn_flash`, `hd4k_rope_attn_tiled`, `K=4` `SSSE3 INT8` prefill).*
