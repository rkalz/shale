# Wave-6: `T2+T3` Split-Byte GPU T-MAC LUT & CPU 16 KB L1d Blocking

Even with Wave 5's `79.6%` exact FFN zero-skipping on `Shale-13M-3K`, `T158` inference on the GT 740M and Intel HD 4000 remained compute- and constant-cache-stalled at only **`5.0%–8.2%` HW DRAM bandwidth** (`238–269 tok/s` on `13M`, `71–74 tok/s` on `Stress-110M`). Meanwhile, CPU AVX1's `256`-stride T-MAC LUT exceeded Ivy Bridge's `32 KB` L1d cache when scanning across rows (`d = 320` -> `64 KB` LUT; `d = 720` -> `144 KB` LUT; `d_ff = 2000` -> `400 KB` LUT).

Wave 6 broke both bottlenecks cleanly with **`100% EXACT` greedy parity** across every backend:
- **`13M-3K T158` GT 740M Megakernel**: `269.36 ->` **`707.39 tok/s`** (`1.41 ms/tok`, **2.63x** speedup — new all-time Shale inference record)
- **`Stress-110M T158` GT 740M Megakernel**: `70.85 ->` **`278.19 tok/s`** (`3.59 ms/tok`, **3.93x** speedup — `+55%` faster than `Q4_0`)
- **`13M-3K T158` CPU AVX1**: `1T` `320.85 ->` **`406.29 tok/s`** (**+26.6%**), `2T` `383.93 ->` **`527.85 tok/s`** (**+37.5%**), `4T` `553.58 ->` **`618.69 tok/s`** (**+11.8%**)
- **`13M-3K T158` Intel HD 4000**: `77.46 ->` **`101.99 tok/s`** (**+31.7%**)

---

## 1. Root Cause of the GPU `T158` Wall

Prior to Wave 6, every GPU `T158` thread per packed byte (`5` trits `u0..u4 in {0, 1, 2}`):
1. Indexed `__constant uint T158_TRITS[243]` — suffering **constant-cache serialization stalls** whenever lanes in a warp loaded different ternary bytes.
2. Extracted 5 fields (`(c >> k) & 3u`), converted `uint -> float` (`I2F` is slow on Kepler/Gen7), read `sx[xb+0..4]` (5 SLM reads), executed 5 `fma`s, and required a workgroup-wide `x_sum` reduction to undo the `+1` trit bias.
3. Inside `gemm_batch_t158_sm35` (speculative verify), executed 4 integer divisions (`b / 3`) per byte.

---

## 2. Solution A: `T2+T3` Split-Byte Zero-Multiply GPU T-MAC LUT

Each byte `b in [0, 242]` encodes 5 balanced ternary weights in base-3:
- `b = lo + 9 * hi`, where:
  - `lo = (t0 + 1) + 3 * (t1 + 1) in [0, 8]` (**2 trits -> `9` signed combinations**)
  - `hi = (t2 + 1) + 3 * (t3 + 1) + 9 * (t4 + 1) in [0, 26]` (**3 trits -> `27` signed combinations**)

Because `9 * 228 = 2052 >= 2048` and `242 * 228 = 55176 < 27 * 2048 = 55296`, unsigned multiply-shift gives **100% exact division by 9** across the entire `[0, 242]` range:

```c
uint _hi = (_b * 228u) >> 11;
uint _lo = _b - _hi * 9u;
acc += lut2[lg * 9 + _lo] + lut3[lg * 27 + _hi];
```

```mermaid
flowchart LR
    X["5 FP32 Activations x[0..4]"] --> B1["lut2[9]: signed pairs of (x0, x1)"]
    X --> B2["lut3[27]: 3 x signed pairs of (x2, x3) +/- x4"]
    BYTE["Packed T158 Byte b in 0..242"] --> SPLIT["hi = (b * 228) >> 11, lo = b - hi * 9"]
    SPLIT --> ADD["acc += lut2[lo] + lut3[hi] (0 FMAs, 0 I2F, 0 Divs, 0 Constant Stalls)"]
    B1 --> ADD
    B2 --> ADD
```

### Shared-Memory Tile Budget & Reused LUTs
- Each group of 5 weights takes **`9 + 27 = 36` floats (`144 bytes`)** in SLM (`4` cooperative parallel build jobs per group inside `build_t23_lut`).
- **GT 740M Fused & Intel HD 4000 (`TILE_U4 = 10`, `160` groups = `800` weights/tile)**: `22.5 KB` SLM (`2` WGs/SMX on Kepler, `2` WGs/subslice on HD 4000), covering `2M`, `13M` (`Q/K/V/O/W1/W3/lm_head`), and `110M` (`Q/K/V/O/W1/W3/lm_head`) in a **single tile**, with unconditional-barrier multi-tile fallback for `13M W2` (`960`) and `110M W2` (`2000`).
- **GT 740M 2-SMX Megakernel (`MEGA_TILE_U4 = 15`, `240` groups = `1,200` weights/tile)**: `33.75 KB` `s_buf[8640]` (1 persistent WG per SMX out of `48 KB` SMEM), covering **100% of `13M` including `W2`** in a single tile, and reusing `Wq`'s `T2+T3` LUT directly inside `Wk` and `Wv` (`reuse_lut = 1`) with **zero extra barriers**.
- **`gemm_batch_t158_sm35`**: Staged `T158_TRITS[243]` into `__local uint s_trits[243]` (`972 B`), eliminating all 4 divisions and constant-cache stalls during speculative verification.

---

## 3. Solution B: CPU AVX1 `16 KB` L1d Cache Blocking (`src/cpu_avx1.c`)

Ivy Bridge has a **`32 KB` L1d cache** shared by 2 Hyper-Threads per physical core. On `13M` (`64 KB`–`192 KB` LUT) and `110M` (`144 KB`–`400 KB` LUT), scanning all `ng` groups row-by-row thrashes L1d on every single weight row.

- **`gemv_t158_worker` & `gemv_t158_sparse_glu_worker`**: Blocked rows into chunks of `32` (`float acc[32]`) and groups into slices of `16` (`16 * 256 * 4 = 16 KB` LUT slice), keeping the working LUT hot inside L1d across `32` simultaneous output rows (or `32` active non-skipped `W3` rows in sparse GLU).

---

## 4. Measured Results: Wave 5 vs. Wave 6 (`--bench`)

All Wave-6 kernels verified **`100% EXACT` greedy parity** (`max_logit_err <= 0.000004`) across `13M-3K T158`, `2M SubLN T158`, and `13M Q4_0`:

| Model & Backend | Wave 5 (`tok/s`) | Wave 6 (`tok/s`) | Speedup | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`13M-3K T158` GT 740M Megakernel** | `269.36` | **`707.39`** | **2.63x** | `1.41 ms/tok` (`14.9%` HW BW, single `T2+T3` tile) |
| **`13M-3K T158` GT 740M Fused** | `238.40` | **`273.32`** | **1.15x** | `3.66 ms/tok` (`5.7%` HW BW; WDDM launch-bound) |
| **`13M-3K T158` CPU AVX1 (`4T` HT)** | `553.58` | **`618.69`** | **1.12x** | `1.62 ms/tok` (`16 KB` L1d blocking, `79.6%` sparse) |
| **`13M-3K T158` CPU AVX1 (`2T` Pinned)** | `383.93` | **`527.85`** | **1.37x** | `1.89 ms/tok` |
| **`13M-3K T158` CPU AVX1 (`1T`)** | `320.85` | **`406.29`** | **1.27x** | `2.46 ms/tok` |
| **`13M-3K T158` Intel HD 4000 SLM** | `77.46` | **`101.99`** | **1.32x** | `9.80 ms/tok` (first time `13M` breaks `100 tok/s` on HD 4000) |
| **`Stress-110M T158` GT 740M Megakernel** | `70.85` | **`278.19`** | **3.93x** | `3.59 ms/tok` (`30.8%` HW BW — `+55%` over `Q4_0`) |
| **`Stress-110M T158` GT 740M Fused** | `73.73` | **`177.56`** | **2.41x** | `5.63 ms/tok` (`19.6%` HW BW) |
| **`Stress-110M T158` CPU AVX1 (`4T` HT)** | `115.78` | **`144.85`** | **1.25x** | `6.90 ms/tok` (`50.2%` FFN sparsity) |
| **`Stress-110M T158` Intel HD 4000 SLM** | `36.48` | **`39.39`** | **1.08x** | `25.39 ms/tok` (`4.4%` HW BW) |

```mermaid
xychart-beta
    title "Wave 5 vs Wave 6 Ternary (T158) Throughput (tok/s)"
    x-axis ["13M GT740M Mega", "13M CPU 4T", "13M CPU 2T", "13M HD4000", "110M GT740M Mega", "110M GT740M Fused", "110M CPU 4T"]
    y-axis "Tokens / Sec" 0 --> 750
    bar [269.4, 553.6, 383.9, 77.5, 70.9, 73.7, 115.8]
    bar [707.4, 618.7, 527.9, 102.0, 278.2, 177.6, 144.9]
```
*Bars (left to right): **Bar 1** = Wave 5, **Bar 2** = Wave 6.*
