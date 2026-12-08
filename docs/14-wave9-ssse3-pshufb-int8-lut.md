# Wave-9: `SSSE3` `pshufb` In-Register 16-Way INT8 LUT (`--fast-int8`)

Wave 9 brings **`T-MAC` / `BitNet.cpp` `SSSE3` `pshufb` in-register 16-way INT8 table lookup** to the 2013 Intel Core i5-3337U (`Ivy Bridge`, no AVX2/VNNI) under `--fast-int8` — turning a dual-core 17W ultrabook CPU into **Shale's fastest `T158` inference engine** at **`1,160.60 tok/s`** (`13M-3K`) and **`409.85 tok/s`** (`Stress-110M`), beating even the GT 740M `Mega Burst` while maintaining **zero quality loss** (`ValLoss 2.7254`, `PPL 15.26`, `Cloze 23/24`):

| Benchmark (`T158`) | `CPU AVX1` (FP32 LUT) | `CPU SSSE3 INT8` (`--fast-int8`) | Speedup vs AVX1 | vs GT 740M `Mega Burst` |
| :--- | :---: | :---: | :---: | :---: |
| **`13M-3K T158` (`1T`)** | `404.83 tok/s` | **`749.32 tok/s`** (`1.33 ms/tok`) | **1.85x** | Faster than `719.60` 1-step |
| **`13M-3K T158` (`2T Physical-Pin`)** | `608.80 tok/s` | **`1,059.53 tok/s`** (`0.94 ms/tok`) | **1.74x** | Ties `1,060.42` Mega Burst |
| **`13M-3K T158` (`4T HT`)** | `705.53 tok/s` | **`1,160.60 tok/s`** (`0.86 ms/tok`) | **1.64x** | **+9.4%** over `1,060.42` |
| **`Stress-110M T158` (`1T`)** | `76.21 tok/s` | **`249.78 tok/s`** (`4.00 ms/tok`) | **3.28x** | `5.82 GB/s` peak on `4T` |
| **`Stress-110M T158` (`2T Physical-Pin`)** | `123.42 tok/s` | **`348.69 tok/s`** (`2.87 ms/tok`) | **2.83x** | Ties `352.25` Mega Burst |
| **`Stress-110M T158` (`4T HT`)** | `153.09 tok/s` | **`409.85 tok/s`** (`2.44 ms/tok`) | **2.68x** | **+16.4%** over `352.25` |

```mermaid
xychart-beta
    title "CPU AVX1 (FP32 LUT) vs CPU SSSE3 INT8 (--fast-int8) Throughput (tok/s)"
    x-axis ["13M 1T", "13M 2T", "13M 4T", "110M 1T", "110M 2T", "110M 4T"]
    y-axis "Tokens / Sec" 0 --> 1200
    bar [404.8, 608.8, 705.5, 76.2, 123.4, 153.1]
    bar [749.3, 1059.5, 1160.6, 249.8, 348.7, 409.9]
```
*Bars (left to right): **Bar 1** = `CPU AVX1` (FP32 LUT), **Bar 2** = `CPU SSSE3 INT8` (`--fast-int8`).*

---

## 1. Why `SSSE3` `pshufb` Dominates Without AVX2

On Ivy Bridge (no `AVX2` `vpshufb`, no `VNNI`), the baseline `CPU AVX1` path still pays L1d cache reads into a `256`-float (`1 KB`) LUT per 5 weights (`4096` gathers/row). Meanwhile, `pshufb` (`_mm_shuffle_epi8`) operates purely in **128-bit XMM registers** at **1 cycle latency** for 16 rows in parallel:

1. **4-Bit Pair-Packed 16-Row Weight Layout (`SilT158Int8Mat`)**:
   - Every 2 trits `(t0, t1) ∈ {-1, 0, +1}^2` encode to a `0..8` nibble index (`lo = (t0 + 1) + 3*(t1 + 1)`). Two pairs pack into 1 byte (`lo | (hi << 4)` = 4 weights/byte), interleaved across `16`-row tiles `[n_rb][n_quads][16]` so each 16-byte aligned `_mm_load_si128` feeds 16 rows simultaneously (`4` trits/row = **64 ternary weights loaded in one instruction**).
   - At runtime initialization (`cpu_state_create_ex(..., fast_int8=1)`), `.sil` `T158` weights stay unchanged on disk (`1.60 bpw`), while the optional runtime pack in `src/cpu_avx1.c` prepares `p_layers` + `p_lm_head` once per session.
2. **Per-80-Column Asymmetric Biased INT8 LUT (`build_t158_int8_lut`)**:
   - Each 80-column block computes `max_pair = max_p(|x[2p]| + |x[2p+1]|)` and quantizes all `9` pair sums `{-a-b, -b, a-b, -a, 0, +a, -a+b, +b, a+b}` into unsigned `[0..254]` centered at `127` (`scale = max_pair / 127`).
   - Because each block contains exactly `40` pairs, the bias sum is constant (`40 * 127 = 5080`).
3. **16-Row XMM Accumulation + 32-Row LUT Reuse (`eval_t158_int8_2blocks`)**:
   - Each pair of quads (`20` quads/block) runs `_mm_shuffle_epi8(lut0, lo)` + `_mm_shuffle_epi8(lut1, hi)` followed by `_mm_unpacklo/hi_epi8` and `_mm_maddubs_epi16(..., ones)` across **two 16-row blocks (`32` rows)** sharing the same `lut0/lut1` register loads.
   - Only once per `80`-column block does it subtract `bias5080`, widen `int16 -> int32 -> float`, and multiply by `act_scales[blk]`, keeping all intermediate dot products strictly in registers (`F16C` `_mm_cvtph_ps` decodes 4 row scales at once on store-out).
4. **Adaptive Hybrid with Wave-8 `W2^T` Sparse Bypass**:
   - At high FFN sparsity (`>= 60%`, e.g., `13M-3K` at `79.6%` sparse), `cpu_forward_token` continues taking Wave 8's `int8_t` column-major sparse `W2^T` kernel; below `60%` sparsity (`Stress-110M` at `50.2%`), it routes `W2` through `gemv_t158_int8_worker`, and `W3` uses block-level `ReLU^2` zero-skipping (`gemv_t158_int8_sparse_glu_worker`).

---

## 2. Numerical Accuracy & Quality Verification (`--verify` & `--eval --fast-int8`)

| Check / Model | Baseline (FP32 Reference / GPU) | Wave 9 (`--fast-int8`) | Delta |
| :--- | :---: | :---: | :---: |
| **`--verify` `13M-3K T158`** (`12` steps) | `ref` (`tokens[0..3]=116`) | **`12/12` `100% EXACT`** (`max_logit_err=0.040361`) | **0 token mismatches** |
| **`--verify` `2M SubLN T158`** (`12` steps) | `ref` (`tokens[0..3]=47`) | **`12/12` `100% EXACT`** (`max_logit_err=0.036115`) | **0 token mismatches** |
| **`--eval` `Shale-13M-3K` `ValLoss / PPL`** | `2.7256 / 15.27` | **`2.7254 / 15.26`** | **`-0.01 PPL` (lossless)** |
| **`--eval` `Top-1 / Top-5`** | `43.4% / 68.2%` | **`43.3% / 68.2%`** | `Top-5` identical |
| **`--eval` `BLiMP / StoryCloze`** | `18/24 (75.0%)` / `23/24 (95.8%)` | **`18/24 (75.0%)` / `23/24 (95.8%)`** | **Identical** |
